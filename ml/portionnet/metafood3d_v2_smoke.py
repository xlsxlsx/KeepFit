"""Run a small, object-disjoint PortionNet trial directly from the MetaFood3D v2 ZIP."""

import argparse
import hashlib
import io
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData
from torchvision.models import ResNet18_Weights, ViT_B_16_Weights

from .common import atomic_checkpoint, atomic_json, fingerprint, seed_everything, sha256
from .compare_frozen_students import load_backbones
from .compare_subset import save_csv
from .dataset import MergedBatchSampler, image_tensor
from .geometry import separate_shape_scale
from .subset_experiment import evaluate
from .subset_model import SubsetNet, objective

WORKBOOK = '_MetaFood3D_new_complete_dataset_nutrition_v2.xlsx'
RGB_ROOT = ('Processed', 'Processed', 'Blender_render_images')
CLOUD_ROOT = ('_MetaFood3D_new_Point_cloud', '_MetaFood3D_new_Point_cloud', 'Point_cloud')
# The archive's RGB, mesh and PLY directories agree on these spellings.
LABEL_ALIASES = {('carrot', 'carrrot_8'): 'carrot_8', ('edamame', 'new_edammame_4'): 'new_edamame_4'}
XLSX_NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
FROZEN_PREFIXES = ('vit.', 'resnet.')
SEED, SPLIT_SEED, BATCH_SIZE = 7, 42, 8


def read_workbook(payload):
    """Read the saved values in the release's single-sheet workbook."""
    with ZipFile(io.BytesIO(payload)) as xlsx:
        strings = [
            ''.join(node.text or '' for node in string.findall('.//m:t', XLSX_NS))
            for string in ET.fromstring(xlsx.read('xl/sharedStrings.xml'))
        ]
        sheet = ET.fromstring(xlsx.read('xl/worksheets/sheet1.xml'))
    rows = []
    for row in sheet.findall('m:sheetData/m:row', XLSX_NS):
        cells = {}
        for cell in row:
            value = cell.findtext('m:v', namespaces=XLSX_NS)
            if cell.get('t') == 's':
                value = strings[int(value)]
            if value is not None:
                cells[cell.get('r').rstrip('0123456789')] = value
        rows.append((int(row.get('r')), cells))
    columns = {value: name for name, value in rows[0][1].items()}
    fields = ('Object_name', 'Food_Type', 'Volume', 'Energy (Kcal)')
    if not set(fields) <= columns.keys():
        raise ValueError('The v2 nutrition workbook lacks required headers.')
    return [(number, *(cells.get(columns[field], '') for field in fields)) for number, cells in rows[1:]]


def index_archive(archive):
    images, clouds = defaultdict(list), {}
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        path = PurePosixPath(entry.filename)
        parts = path.parts
        if parts[:3] == RGB_ROOT and len(parts) >= 8 and parts[-2] == 'Original' and path.suffix == '.png':
            images[(parts[3].casefold(), parts[4].casefold())].append(entry.filename)
        elif parts[:4] == (*CLOUD_ROOT, '1024') and len(parts) == 7 and path.suffix == '.ply':
            key = parts[4].casefold(), parts[5].casefold()
            if key in clouds:
                raise ValueError(f'Multiple 1024-point PLYs for {key}')
            clouds[key] = entry.filename

    payload = archive.read(WORKBOOK)
    labels = read_workbook(payload)
    seen, eligible, excluded, aliases = set(), [], [], []
    for number, category, object_name, volume, energy in labels:
        source_key = category.strip().casefold(), object_name.strip().casefold()
        key = source_key[0], LABEL_ALIASES.get(source_key, source_key[1])
        object_id = f'{category}/{key[1]}'
        if not all(key) or key in seen:
            raise ValueError(f'Missing or duplicate object identity on workbook row {number}')
        seen.add(key)
        if key != source_key:
            aliases.append({'workbook_id': f'{category}/{object_name}', 'object_id': object_id})
        try:
            targets = [float(volume), float(energy)]
        except ValueError:
            targets = []
        reasons = []
        if not images.get(key):
            reasons.append('missing RGB renders')
        if key not in clouds:
            reasons.append('missing 1024-point PLY')
        if not targets or not all(map(math.isfinite, targets)) or targets[0] <= 0 or targets[1] < 0:
            reasons.append('invalid volume or energy label')
        if reasons:
            excluded.append({'object_id': object_id, 'workbook_row': number, 'reasons': reasons,
                             'volume_source': volume, 'energy_source': energy})
            continue
        eligible.append({'object_id': object_id, 'class_name': category, 'workbook_row': number,
                         'targets': targets, 'cloud_member': clouds[key], 'views': sorted(images[key])})

    audit = {'workbook_member': WORKBOOK, 'workbook_sha256': hashlib.sha256(payload).hexdigest(),
             'workbook_objects': len(labels), 'workbook_classes': len({row[1] for row in labels}),
             'rgb_images': sum(map(len, images.values())), 'rgb_objects': len(images),
             'ply1024_objects': len(clouds), 'eligible_objects': len(eligible),
             'eligible_classes': len({row['class_name'] for row in eligible}),
             'label_id_aliases': aliases, 'excluded': excluded,
             'rgb_objects_without_label': sorted('/'.join(key) for key in images.keys() - seen),
             'ply_objects_without_label': sorted('/'.join(key) for key in clouds.keys() - seen)}
    return eligible, audit


def sample_views(archive, objects):
    by_class = defaultdict(list)
    for row in objects:
        if len(row['views']) >= 3:
            by_class[row['class_name']].append(row)
    rng = random.Random(SPLIT_SEED)
    labels = sorted(rng.sample(sorted(name for name, rows in by_class.items() if len(rows) >= 6), 8))
    rows = []
    for label, category in enumerate(labels):
        candidates = sorted(by_class[category], key=lambda row: row['object_id'])
        for instance, split in zip(rng.sample(candidates, 6), ['train'] * 4 + ['val', 'test'], strict=True):
            views = instance['views']
            for index in (0, len(views) // 3, len(views) * 2 // 3):
                member = views[index]
                rows.append({**{key: value for key, value in instance.items() if key != 'views'},
                             'label': label, 'split': split, 'rgb_member': member,
                             'rgb_crc32': f'{archive.getinfo(member).CRC:08x}',
                             'ply_crc32': f"{archive.getinfo(instance['cloud_member']).CRC:08x}"})
    object_splits = defaultdict(set)
    for row in rows:
        object_splits[row['object_id']].add(row['split'])
    if any(len(splits) != 1 for splits in object_splits.values()):
        raise ValueError('A physical object crosses dataset splits.')
    data = {'labels': labels, 'rows': rows, 'split_seed': SPLIT_SEED,
            'views_per_object': 3, 'target_fields': ['Volume', 'Energy (Kcal)'],
            'objects_per_split': dict(Counter(next(iter(splits)) for splits in object_splits.values())),
            'images_per_split': dict(Counter(row['split'] for row in rows))}
    data['fingerprint'] = fingerprint(data)
    return data


def read_render(archive, member):
    with Image.open(io.BytesIO(archive.read(member))) as image:
        if 'A' in image.getbands():
            rgba = image.convert('RGBA')
            if rgba.getchannel('A').getbbox() is None:
                raise ValueError(f'Transparent RGB render: {member}')
            return Image.alpha_composite(Image.new('RGBA', rgba.size, (0, 0, 0, 255)), rgba)
        return image.copy()


def read_rgb(archive, member):
    return image_tensor(read_render(archive, member))


@torch.no_grad()
def load_trial(archive, data, model, device):
    shapes, image_objects, features, points = {}, {}, [], []
    model.eval()
    for start in range(0, len(data['rows']), BATCH_SIZE):
        tensors = []
        for row in data['rows'][start:start+BATCH_SIZE]:
            image = read_rgb(archive, row['rgb_member'])
            digest = hashlib.sha256(image.numpy().tobytes()).hexdigest()
            identity = row['object_id']
            if image_objects.setdefault(digest, identity) != identity:
                raise ValueError(f'Identical RGB inputs for different objects: {identity}')
            if identity not in shapes:
                vertices = PlyData.read(io.BytesIO(archive.read(row['cloud_member'])))['vertex']
                if vertices.count != 1024:
                    raise ValueError(f'Expected 1024 PLY vertices for {identity}')
                shape, _, _ = separate_shape_scale(np.column_stack([vertices[axis] for axis in ('x', 'y', 'z')]))
                shapes[identity] = torch.from_numpy(shape)
            tensors.append(image)
            points.append(shapes[identity])
        features.append(model.encode(torch.stack(tensors).to(device)))
    encoded = torch.cat(features)
    if not torch.isfinite(encoded).all():
        raise ValueError('Nonfinite RGB features.')
    return encoded, torch.stack(points).to(device)


def train(model, data, features, points, device, epochs, output):
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001, weight_decay=0.01)
    ids = [i for i, row in enumerate(data['rows']) if row['split'] == 'train']
    targets = torch.tensor([row['targets'] for row in data['rows']], device=device, dtype=torch.float32)
    labels = torch.tensor([row['label'] for row in data['rows']], device=device)
    normalizers = targets[ids].mean(0).tolist()
    best_score, history, gradient_checks, global_step = math.inf, [], {}, 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses, modes = [], Counter()
        for local_indices in MergedBatchSampler(len(ids), BATCH_SIZE, SEED + epoch - 1):
            batch = [ids[i] for i in local_indices]
            multimodal = global_step % 10 < 7
            global_step += 1
            modes['rgb_and_point_cloud' if multimodal else 'rgb_only'] += 1
            optimizer.zero_grad(set_to_none=True)
            outputs = model.predict_features(features[batch], points[batch] if multimodal else None, multimodal)
            loss = objective(outputs, labels[batch], targets[batch])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss.')
            loss.backward()
            if not gradient_checks:
                for name in ('rgb', 'points', 'geometry', 'adapter', 'attention', 'fusion', 'classifier', 'volume', 'energy'):
                    grads = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
                    gradient_checks[name] = bool(any(torch.count_nonzero(grad) for grad in grads))
                if not all(gradient_checks.values()):
                    raise ValueError(f'A training branch received no gradient: {gradient_checks}')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        validation, _ = evaluate(model, features, None, data, 'val', device)
        score = (validation['volume_mae_ml'] / normalizers[0] + validation['energy_mae_kcal'] / normalizers[1])
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), 'batches': dict(modes),
                        'validation_rgb_only': validation, 'selection_score': score})
        atomic_json(output / 'history.json', history)
        if score < best_score:
            best_score = score
            state = {key: value.cpu() for key, value in model.state_dict().items() if not key.startswith(FROZEN_PREFIXES)}
            atomic_checkpoint(output / 'best.pt', {'epoch': epoch, 'head_state': state, 'labels': data['labels'],
                                                   'dataset_fingerprint': data['fingerprint']})
        print(f'Epoch {epoch}/{epochs}: loss={history[-1]["loss"]:.4f}, val volume MAE='
              f'{validation["volume_mae_ml"]:.2f}, val energy MAE={validation["energy_mae_kcal"]:.2f}', flush=True)
    return history, gradient_checks


def run(args):
    started = time.perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed_everything(SEED)
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with ZipFile(args.archive) as archive:
        objects, audit = index_archive(archive)
        audit.update(archive_path=str(args.archive.resolve()), archive_bytes=args.archive.stat().st_size)
        atomic_json(output / 'archive-audit.json', audit)
        data = sample_views(archive, objects)
        atomic_json(output / 'dataset.json', data)
        print(f'ZIP index: {len(objects)} eligible objects. Trial: {data["images_per_split"]} RGB views.', flush=True)
        model = SubsetNet(len(data['labels']))
        load_backbones(model, {
            'vit': ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True),
            'resnet': ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True),
        })
        model.to(device)
        features, points = load_trial(archive, data, model, device)
        history, gradients = train(model, data, features, points, device, args.epochs, output)
        checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
        backbones = {key: value for key, value in model.state_dict().items() if key.startswith(FROZEN_PREFIXES)}
        model.load_state_dict({**backbones, **checkpoint['head_state']})
        test, predictions = evaluate(model, features, None, data, 'test', device)
        test_ids = [i for i, row in enumerate(data['rows']) if row['split'] == 'test']
        for index, prediction in zip(test_ids, predictions, strict=True):
            prediction['rgb_member'] = data['rows'][index]['rgb_member']
            prediction['predicted_class'] = data['labels'][prediction['prediction']]
        save_csv(output / 'test-predictions.csv', predictions)

        index = test_ids[0]
        member = data['rows'][index]['rgb_member']
        with torch.no_grad():
            expected_logits, expected_logs, _, _ = model.predict_features(features[index:index+1])
            logits, values = model.cpu()(read_rgb(archive, member).unsqueeze(0))
        torch.testing.assert_close(logits, expected_logits.cpu(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(values, torch.expm1(expected_logs).cpu(), rtol=1e-4, atol=1e-4)

    summary = {'status': 'passed', 'dataset_fingerprint': data['fingerprint'], 'seed': SEED,
               'epochs': args.epochs, 'batch_size': BATCH_SIZE, 'best_epoch': checkpoint['epoch'],
               'classes': data['labels'], 'objects_per_split': data['objects_per_split'],
               'images_per_split': data['images_per_split'], 'coordinate_processing': 'centered, unit-radius XYZ',
               'volume_units': 'mL per KeepFit convention; workbook header is Volume',
               'device': str(device), 'torch': torch.__version__,
               'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
               'gradient_checks': gradients,
               'validation_rgb_only': history[checkpoint['epoch']-1]['validation_rgb_only'],
               'test_rgb_only': test,
               'cpu_rgb_inference': {'rgb_member': member, 'class_name': data['labels'][int(logits.argmax(1))],
                                     'volume_ml': values[0, 0].item(), 'energy_kcal': values[0, 1].item(),
                                     'matches_cached_inference': True},
               'checkpoint_sha256': sha256(output / 'best.pt'), 'seconds': time.perf_counter() - started}
    atomic_json(output / 'summary.json', summary)
    print(f'PASS: {output / "summary.json"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('data/raw/archive.zip'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error('--epochs must be positive')
    os.environ.setdefault('TORCH_HOME', str(Path('.cache/portionnet-weights').resolve()))
    run(options)
