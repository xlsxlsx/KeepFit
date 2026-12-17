"""Compare a frozen DINOv2 RGB encoder against the matched mesh-scale RGB controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from .common import atomic_json, read_json, sha256
from .dinov2_rgb import MODEL_DIR, SIZE, acquire_encoder
from .metafood3d_v2_mesh_scale_data import ANGLES, OUTPUT as ORIGINAL_STUDY, PREPARED, RENDERED, SCALES
from .metafood3d_v2_mesh_scale_data import archive_weights, partition, verify_archive
from .metafood3d_v2_mesh_scale_evaluate import metrics, pairwise, write_ledgers
from .metafood3d_v2_mesh_scale_fit import Density, Quantity, encode_rgb, fit_density, fit_quantity
from .metafood3d_v2_mesh_scale_fit import normalize_feats, schedule, zoom_on_canvas
from .metafood3d_v2_under30 import Development, OUTPUT as OUTLINES, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30_rgb import ASSETS, native_crop


OUTPUT = Path('research/portionnet/metafood3d-v2-dinov2-v1')
MATCHED = ('original_rgb', 'image_resize')


@torch.inference_mode()
def encode_crops(encoder, crops, ids, device):
    blocks = []
    for start in range(0, len(ids), 64):
        frames = np.array(crops[ids[start:start + 64]], copy=True)
        chunks = encoder(torch.from_numpy(frames).to(device))
        blocks.append(chunks.cpu().numpy())
        if (start + len(frames)) % 2048 == 0 or start + len(frames) == len(ids):
            print(f'Encoded {start + len(frames)}/{len(ids)} original RGB crops.', flush=True)
    return np.concatenate(blocks)


def zoomed_features(encoder, sources, directory, standard, device):
    batches = []
    for offset in range(0, len(sources), 8):
        frames = []
        for item in sources[offset:offset + 8]:
            path = directory / item['file']
            if sha256(path) != item['render_sha256']:
                raise ValueError(f'An original-scale render changed: {path}')
            with np.load(path, allow_pickle=False) as saved:
                base = saved['rgb'][1]
            frames.append([[zoom_on_canvas(frame, scale) for frame in base] for scale in (SCALES[0], SCALES[2])])
        variants = np.asarray(frames)
        features, outlines = encode_rgb(variants.reshape(-1, SIZE, SIZE, 3), encoder, device)
        batches.append(normalize_feats(features, outlines, standard, device).reshape(len(frames), 2, len(ANGLES), -1))
    return torch.cat(batches, dim=0)


def held_features(encoder, index, archive_path, raw, indices, standard, device):
    members = [(member, crc) for i in indices for member, crc in
               zip(index['objects'][i]['views'], index['objects'][i]['view_crc32'], strict=True)]
    pixel_ids = (np.array([index['objects'][i]['first_view'] for i in indices])[:, None] + np.arange(VIEWS)).ravel()
    with ZipFile(archive_path) as archive, ThreadPoolExecutor(max_workers=6) as pool:
        def decode(pair):
            member, crc = pair
            if f'{archive.getinfo(member).CRC:08x}' != crc:
                raise ValueError(f'The locked holdout image changed: {member}')
            with Image.open(BytesIO(archive.read(member))) as image:
                return native_crop(image)
        crops = np.stack(list(pool.map(decode, members, buffersize=24)))
    visual, outlines = encode_rgb(raw[pixel_ids], encoder, device, crops=crops)
    return normalize_feats(visual, outlines, standard, device)


@torch.inference_mode()
def predict(features, folder, lock):
    def restore(model, name):
        path = folder / name
        if sha256(path) != lock['checkpoints'][name]:
            raise ValueError(f'Checkpoint changed before single-image evaluation: {path}')
        state = torch.load(path, map_location='cpu', weights_only=True)['state']
        network = model(state['center']).to(features.device).eval()
        network.load_state_dict(state)
        return network

    density = restore(Density, 'shared-kcal-per-gram.pt')(features).clamp(-5.3, np.log(9.5)).exp()
    result = {}
    for name in MATCHED:
        amount = restore(Quantity, f'{name}.pt')(features).clamp(-4., 8.5).exp()
        values = torch.column_stack((amount, amount[:, 1] * density))
        result[name] = values.cpu().numpy().reshape(-1, VIEWS, 3).astype(np.float64)
    return result


def compare(args, index, split, outcomes, truth):
    old = args.reference
    original = read_json(old / 'evaluation.json')
    ledger = old / 'single-rgb-predictions.csv'
    if sha256(ledger) != original['predictions_sha256'] or original['dataset_fingerprint'] != index['fingerprint']:
        raise ValueError('Original ImageNet controls have changed')
    values = {}
    with ledger.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['arm'] in MATCHED:
                key = (row['split'], row['arm'], int(row['dataset_index']), row['rgb_member'])
                if key in values:
                    raise ValueError('Repeated original control prediction')
                values[key] = tuple(float(row[field]) for field in ('volume_ml', 'weight_g', 'energy_kcal'))
    means = truth[split['train']][:, (0, 2)].mean(0)
    record = {}
    for group, (ids, prediction) in outcomes.items():
        record[group] = {}
        for arm, outputs in prediction.items():
            comparison = np.array([[values[group, arm, i, view] for view in index['objects'][i]['views']] for i in ids])
            previous, previous_error = metrics(truth[ids], comparison, means)
            new, new_error = metrics(truth[ids], outputs, means)
            interval = pairwise(previous_error, new_error, means)
            record[group][arm] = {'ImageNet_ViT_ResNet': previous, 'DINOv2_ViT_B14': new, 'paired_delta': interval}
            print(f'{group}/{arm} composite {previous["composite_error"]:.3%} -> {new["composite_error"]:.3%}; '
                  f'weight MAE {previous["weight_mae_g"]:.2f} -> {new["weight_mae_g"]:.2f} g.', flush=True)
    return record


def run(args, encoder, weights):
    torch.set_num_threads(5)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(args.prepared)
    index = read_json(args.prepared / 'dataset.json')
    split_path = args.reference / 'locked-split.json'
    manifest_path = args.reference / 'render-manifest.json'
    split = read_json(split_path)
    manifest = read_json(manifest_path)
    original = read_json(args.reference / 'locked-models.json')
    if (data.fingerprint != original['dataset_fingerprint'] or original['seed'] != SCREEN_SEED
            or original['split_sha256'] != sha256(split_path) or original['render_manifest_sha256'] != sha256(manifest_path)):
        raise ValueError('The original fit split or render provenance changed')
    archive_path = verify_archive(index)
    with ZipFile(archive_path) as archive:
        mass = archive_weights(archive, index)
    if partition(index, mass) != split:
        raise ValueError('Recorded holdout selection differs from the original study')
    if not set(original['fitted_mesh_indices']) <= set(split['train']) or original['fitted_train_indices'] != split['train']:
        raise ValueError('The original mesh sources include a non-training specimen')
    raw_shape = foreground_cache(data, OUTLINES)
    crops_path = args.assets / 'native-crops.npy'
    tag = read_json(crops_path.with_suffix('.json'))
    if tag['dataset_fingerprint'] != data.fingerprint or tag['sha256'] != sha256(crops_path):
        raise ValueError('The original RGB crops changed from their prepared snapshot')
    crops = np.load(crops_path, mmap_mode='r', allow_pickle=False)
    normalizer = args.reference / 'checkpoints' / 'rgb-normalization.pt'
    if sha256(normalizer) != original['checkpoints'][normalizer.name]:
        raise ValueError('The original-image geometry normalizer changed')
    saved = torch.load(normalizer, map_location='cpu', weights_only=True)
    standard = (saved['mean'], saved['std'])
    encoder.to(device)
    crop_ids = np.arange(len(crops), dtype=np.int64).reshape(len(data.objects), VIEWS)
    if [data.objects[i]['object_id'] for i in data.train] != [index['objects'][i]['object_id'] for i in split['train']]:
        raise ValueError('Original train crop ordering differs from the locked list')
    visual = encode_crops(encoder, crops, crop_ids[data.train].ravel(), device)
    features = normalize_feats(visual, raw_shape[data.train].reshape(len(visual), -1), standard, device)
    by_index = {item['index']: item for item in manifest['accepted']}
    sources = [by_index[i] for i in original['fitted_mesh_indices']]
    augmented = zoomed_features(encoder, sources, args.renders, standard, device)
    plan, steps, plan_hash = schedule(len(features), len(sources), original['epochs'], device)
    if plan_hash != original['training_plan_sha256'] or steps != original['steps_per_epoch']:
        raise ValueError('Training sample plan no longer matches the ImageNet controls')
    lookup = {i: position for position, i in enumerate(split['train'])}
    parents = torch.tensor([lookup[item['index']] for item in sources], device=device)
    volume, energy = np.asarray([item['targets'] for item in index['objects']], dtype=np.float32).T
    target = np.column_stack((volume, mass, energy))
    fit_truth = torch.as_tensor(target[split['train']], dtype=torch.float32, device=device)
    folder = args.output / 'checkpoints'
    folder.mkdir(exist_ok=True)
    fit_density(features, fit_truth, plan, steps, folder / 'shared-kcal-per-gram.pt')
    for arm in MATCHED:
        fit_quantity(arm, features, augmented if arm == 'image_resize' else None, fit_truth, parents,
                     plan, steps, folder / f'{arm}.pt')
    lock = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'backbone': weights,
            'training_plan_sha256': plan_hash, 'epochs': original['epochs'], 'steps_per_epoch': steps,
            'fitted_objects': len(split['train']), 'heldout_images_used_in_fitting': 0,
            'source_split_sha256': sha256(split_path), 'checkpoints': {p.name: sha256(p) for p in folder.glob('*.pt')}}
    atomic_json(args.output / 'locked-models.json', lock)
    visual = encode_crops(encoder, crops, crop_ids[data.val].ravel(), device)
    dev = normalize_feats(visual, raw_shape[data.val].reshape(len(visual), -1), standard, device)
    held = held_features(encoder, index, archive_path, data.rgb_cache(), split['large_holdout'], standard, device)
    prediction = {'development': (split['development'], predict(dev, folder, lock)),
                  'locked_large': (split['large_holdout'], predict(held, folder, lock))}
    ledger = args.output / 'single-rgb-predictions.csv'
    write_ledgers(ledger, index, prediction, target)
    result = compare(args, index, split, prediction, target)
    atomic_json(args.output / 'results.json', {'seed': SCREEN_SEED, 'images_per_prediction': 1,
                                                'prediction_sha256': sha256(ledger), 'metrics': result})


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.download_only and (args.output / 'locked-models.json').exists():
        raise FileExistsError('Use a fresh output path for another DINOv2 fit')
    encoder, weights = acquire_encoder(args.model_dir, args.weights, SCREEN_SEED)
    atomic_json(args.output / 'download.json', weights)
    if encoder is None:
        for attempt in weights['attempts']:
            print(f"{attempt['url']}: {attempt['reason']}", flush=True)
        print('DINOv2 pretrained weights unavailable; no fitting was started.', flush=True)
        return 2
    print(f"Verified DINOv2 ViT-B/14 weights: {weights['bytes']} bytes.", flush=True)
    if not args.download_only:
        run(args, encoder, weights)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--reference', type=Path, default=ORIGINAL_STUDY)
    parser.add_argument('--renders', type=Path, default=RENDERED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--download-only', action='store_true')
    raise SystemExit(main(parser.parse_args()))
