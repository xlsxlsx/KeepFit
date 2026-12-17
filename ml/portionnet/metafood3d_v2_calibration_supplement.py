"""Refit the density calibrator with usable RGB-only records from the v2 archive."""

import argparse
from dataclasses import replace
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_calibration import AUDIT, OUTPUT, REFERENCE, conditional_residual, density_context, load_inputs
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_smoke import RGB_ROOT, read_render, read_workbook
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import GATE, SCREEN_SEED, VIEWS, foreground_features, metrics, save_predictions
from .metafood3d_v2_under30_crop_tune import CropWithSpatialContext
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import CropEncoder, training_mass
from .metafood3d_v2_validation import read_ledger
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS, native_crop
from .metafood3d_v2_under30_spatial import dependencies, foreground_pool


def supplemental_records(data):
    manifest = read_json(data.root / 'dataset.json')
    extra = manifest['audit']['excluded']
    qualified = []
    images, crops = [], []
    occupied = {row['object_id'].casefold() for row in manifest['objects']}
    with ZipFile(manifest['archive']) as archive:
        workbook = archive.read(manifest['audit']['workbook_member'])
        if hashlib.sha256(workbook).hexdigest() != manifest['audit']['workbook_sha256']:
            raise ValueError('Nutrition workbook does not match the original split.')
        rows = {number: (label, name, volume, energy) for number, label, name, volume, energy in read_workbook(workbook)}
        views_by_object = {}
        for name in archive.namelist():
            path = PurePosixPath(name)
            parts = path.parts
            if parts[:3] == RGB_ROOT and len(parts) >= 8 and parts[-2] == 'Original' and path.suffix == '.png':
                key = f'{parts[3]}/{parts[4]}'.casefold()
                views_by_object.setdefault(key, []).append(name)
        for row in extra:
            key = row['object_id'].casefold()
            cls, _, volume, energy = rows[row['workbook_row']]
            views = sorted(views_by_object.get(key, []))
            if key in occupied or len(views) != VIEWS or cls not in data.labels:
                continue
            try:
                source_volume, energy = float(volume), float(energy)
            except ValueError:
                continue
            if not np.isfinite(energy) or energy <= 0:
                continue
            member_records = []
            for view in views:
                render = ImageOps.exif_transpose(read_render(archive, view)).convert('RGB')
                image = np.array(ImageOps.pad(render, (224, 224), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))
                with Image.open(BytesIO(archive.read(view))) as raw:
                    crops.append(native_crop(raw).copy())
                images.append(image)
                member_records.append({'member': view, 'processed_rgb_sha256': hashlib.sha256(image).hexdigest()})
            qualified.append({**row, 'class_name': cls, 'energy_kcal': energy, 'original_volume_ml': source_volume,
                              'views': member_records})
    if not qualified:
        raise ValueError('The archive contains no additional compatible labelled RGB objects.')
    subset = replace(data, objects=qualified, train=np.arange(len(qualified)))
    mass = training_mass(subset)
    digest_owner = {}
    for row, grams in zip(qualified, mass, strict=True):
        row['mass_g'] = float(grams)
        row['density_kcal_per_g'] = float(row['energy_kcal'] / grams)
        for view in row['views']:
            digest = view['processed_rgb_sha256']
            owner = digest_owner.setdefault(digest, row['object_id'])
            if owner != row['object_id']:
                raise ValueError('Supplemental objects share an identical processed RGB view.')
    prior_images = data.rgb_cache()
    for view in data.view_indices.flatten():
        if hashlib.sha256(prior_images[view]).hexdigest() in digest_owner:
            raise ValueError('Supplemental RGB conflicts with an original development object.')
    return qualified, np.stack(images), np.stack(crops)


@torch.inference_mode()
def replay_rgb(i, images, crops):
    device = i.device
    source = REFERENCE / 'runs/spatial_crop_full_tune/best.pt'
    state = torch.load(source, map_location='cpu', weights_only=True)
    basis = torch.load(REFERENCE / 'spatial-projection.pt', map_location=device, weights_only=True)
    weight_files = {k: WEIGHTS / Path(w.url).name for k, w in BACKBONES.items()}
    initial = CropEncoder(weight_files).to(device).eval()
    _, predictor = dependencies()
    sam = predictor.model.image_encoder.eval()
    image, cut = [torch.from_numpy(p).to(device) for p in (images, crops)]
    reference, full, spatial = [], [], []
    for selected in torch.arange(len(images), device=device).split(48):
        rgb = cut[selected].permute(0, 3, 1, 2)
        support = rgb.amax(1, keepdim=True) > 2
        normalized = (rgb.float() / 255 - initial.mean) / initial.spread
        scaled = F.interpolate(normalized, size=(256, 256), mode='bilinear', align_corners=False)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            maps = sam(scaled)['backbone_fpn']
        first, second, final = [foreground_pool(layer, support) for layer in maps]
        feature = torch.cat([first[0], second[0], *final], -1)
        spatial.append(((feature - basis['mean']) / basis['std']) @ basis['basis'])
        reference.append(initial(cut[selected])[:, 768:])
        full.append(initial(image[selected]))
    encoder = CropWithSpatialContext(weight_files, cut, torch.cat(spatial), torch.cat(reference)).to(device).eval()
    encoder.load_state_dict(state['encoder'])
    h = state['head']
    expert = PortionExperts(h['shape_mean'], h['shape_std'], h['prior'], 0.).to(device).eval()
    expert.load_state_dict(h)
    outline = torch.as_tensor(np.stack([foreground_features(frame) for frame in images]), device=device)
    full = torch.cat(full)
    amounts, classes = [], []
    for selected in torch.arange(len(images), device=device).split(48):
        logits, logs = expert(unit_chunks(torch.cat((encoder(selected), full[selected]), -1)), outline[selected])
        amounts.append(logs.exp())
        classes.append(logits)
    return (torch.cat(amounts).reshape(-1, VIEWS, 4),
            torch.cat(classes).reshape(-1, VIEWS, len(i.data.labels)))


def read_predictions(path, data):
    with path.open(encoding='utf-8', newline='') as stream:
        return read_ledger(stream, data)


def evaluate_groups(i, prediction, supplemental):
    data = i.data
    audit = read_json(AUDIT)
    masses = {row['object']: row['mass_g'] for row in audit['object_rows']}
    validation_mass = np.array([masses[data.objects[j]['object_id']] for j in data.val])
    training_mass_values = training_mass(data)[data.train]
    quartile = float(np.quantile(training_mass_values, .75))
    tail = validation_mass >= quartile
    maxima = {k: float(training_mass_values[data.classes[data.train] == k].max()) for k in np.unique(data.classes[data.train])}
    outside = np.array([val > maxima[cls] for val, cls in zip(validation_mass, data.classes[data.val], strict=True)])
    absolute = abs(prediction[..., 1] - data.targets[data.val, None, 1]).mean(1)
    total = absolute.sum()
    report = {}
    for name, mask in (('at_or_above_training_mass_q75', tail), ('above_same_class_training_mass_max', outside)):
        report[name] = {'objects': int(mask.sum()), 'energy_mae_kcal': float(absolute[mask].mean()) if mask.any() else None,
                        'other_objects': int((~mask).sum()),
                        'other_energy_mae_kcal': float(absolute[~mask].mean()) if (~mask).any() else None,
                        'energy_error_share': float(absolute[mask].sum() / total)}
    return {'training_mass_q75_g': quartile, 'groups': report,
            'supplemental_objects_over_mass_q75': sum(row['mass_g'] >= quartile for row in supplemental),
            'supplemental_objects_over_own_class_mass_max': sum(row['mass_g'] > maxima.get(data.labels.index(row['class_name']), float('inf'))
                                                                 for row in supplemental),
            'top_error_objects': [{'object_id': data.objects[data.val[j]]['object_id'], 'mass_g': float(validation_mass[j]),
                                   'energy_mae_kcal': float(absolute[j])} for j in np.argsort(-absolute)[:5]],
            'project_collection_objects': read_json(Path('research/portionnet/data-readiness-20261117/collection/validation.json'))['objects']}


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    i = load_inputs(args)
    data = i.data
    selected = read_json(args.output / 'gate.json')
    prior_results = read_json(args.output / 'density-results.json')
    recipe = prior_results['selected_recipe']
    if selected['seed'] != SCREEN_SEED or not recipe.startswith('density_residual-'):
        raise ValueError('Expected the locked seed-7 residual calibration recipe.')
    penalty = float(recipe.removeprefix('density_residual-'))
    new, photos, crops = supplemental_records(data)
    if read_json(args.output / 'protocol.json')['fit_objects'] != len(data.train):
        raise ValueError('The original training object count changed.')
    print(f'Verified {len(new)} unique RGB-only objects and {len(photos)} images. Refitting {recipe}.', flush=True)
    baseline_path = args.output / 'selected-validation.csv'
    if sha256(baseline_path) != selected['selected_predictions_sha256']:
        raise ValueError('Previous-stage validation ledger changed.')
    baseline = read_predictions(baseline_path, data)
    extra_x, extra_logits = replay_rgb(i, photos, crops)
    observed = torch.as_tensor([[row['energy_kcal'], row['mass_g']] for row in new], device=i.device).log()
    base = torch.cat((i.density, extra_x[..., 1] / extra_x[..., 2]), 0)
    logits = torch.cat((i.logits, extra_logits), 0)
    expected = torch.cat((i.log_labels[:, 1] - i.log_labels[:, 2], observed[:, 0] - observed[:, 1]), 0)
    mass = torch.cat((i.log_labels[:, 2], observed[:, 1]), 0).exp()
    classes = np.concatenate((data.classes, [data.labels.index(row['class_name']) for row in new]))
    train = np.concatenate((data.train, np.arange(len(data.objects), len(data.objects) + len(new))))
    design, _, _, medians, present = density_context(base, logits, expected, classes, train)
    refined, state = conditional_residual(design, base.log(), expected, mass, train, data.val, penalty)
    chosen_mass = i.mass[data.val].cpu().numpy()
    if selected['selected_recipe']['mass'] != 'incumbent':
        mass_only = read_predictions(args.output / 'mass-validation.csv', data)
        chosen_mass = mass_only[..., 1] / i.density[data.val].cpu().numpy()
    prediction = np.stack((baseline[..., 0], chosen_mass * refined.cpu().numpy()), -1)
    candidate = metrics(data, prediction, data.val)
    accepted = candidate['selection_score'] < selected['score'] - 1e-9
    path = args.output / 'supplemental-calibrator.pt'
    atomic_checkpoint(path, {'recipe': recipe, 'penalty': penalty, 'seed': SCREEN_SEED, 'parameters': state,
                             'median_log_density': medians.cpu(), 'present': present.cpu(), 'supplemental': new})
    candidate_path = args.output / 'supplemental-validation.csv'
    save_predictions(candidate_path, data, prediction, data.val)
    result = {'seed': SCREEN_SEED, 'recipe': recipe, 'validation': candidate, 'validation_control': selected['validation'],
              'accepted': accepted, 'checkpoint_sha256': sha256(path), 'prediction_sha256': sha256(candidate_path),
              'original_train_objects': len(data.train), 'new_train_objects': len(train),
              'records': new, 'existing_development_rgb_duplicate_count': 0,
              'training_labels': ['mass_g', 'energy_kcal'], 'source_sha256': sha256(Path(__file__))}
    atomic_json(args.output / 'supplemental-results.json', result)
    chosen = prediction if accepted else baseline
    atomic_json(args.output / 'coverage.json', evaluate_groups(i, chosen, new))
    save_predictions(args.output / 'final-validation.csv', data, chosen, data.val)
    final_metrics = metrics(data, chosen, data.val)
    gate = {'seed': SCREEN_SEED, 'threshold': GATE, 'score': final_metrics['selection_score'],
            'passed': final_metrics['selection_score'] <= GATE,
            'selected_recipe': {**selected['selected_recipe'], 'supplemental': accepted},
            'original_validation': selected['original_validation'], 'validation': final_metrics,
            'historical_test_inference_runs': 0, 'started_other_seeds': [],
            'selected_predictions_sha256': sha256(args.output / 'final-validation.csv')}
    atomic_json(args.output / 'final-gate.json', gate)
    print(f"Supplemental score {candidate['selection_score']:.8f}; final seed-7 score {gate['score']:.8f}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
