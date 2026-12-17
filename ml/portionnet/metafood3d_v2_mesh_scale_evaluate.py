"""Evaluate the already frozen arms on unmodified single images of held-out food."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_focused_cafsd import OUTPUT as INCUMBENT
from .metafood3d_v2_mesh_scale_data import OUTPUT, PREPARED, archive_weights, partition, verify_archive
from .metafood3d_v2_mesh_scale_fit import ARMS, Density, Quantity, appearance_encoder, encode_rgb, model_weights
from .metafood3d_v2_mesh_scale_fit import normalize_feats
from .metafood3d_v2_under30 import Development, OUTPUT as RGB_STUDY, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_validation import read_ledger
from .metafood3d_v2_under30_rgb import ASSETS, native_crop


NAMES = ('volume', 'weight', 'energy')
PREVIOUS = 'previous_reference'
TRANSFER = 'previous_plus_mesh_delta'
TRANSFER_STRENGTH = .35
BOOTSTRAP_DRAWS = 10000


def checkpoints(data, folder):
    lock = read_json(folder / 'locked-models.json')
    if (lock['dataset_fingerprint'] != data.fingerprint or lock['seed'] != SCREEN_SEED
            or lock['holdout_images_used_to_fit'] != 0 or lock['evaluation_source_sha256'] != sha256(Path(__file__))
            or lock['backbones'] != {name: sha256(path) for name, path in model_weights().items()}
            or lock['split_sha256'] != sha256(folder / 'locked-split.json')
            or lock['render_manifest_sha256'] != sha256(folder / 'render-manifest.json')
            or lock['review_sha256'] != sha256(folder / 'mesh-review.json')):
        raise ValueError('Holdout evaluation cannot replay the fit lock')
    paths = {name: folder / 'checkpoints' / name for name in lock['checkpoints']}
    for name, path in paths.items():
        if lock['checkpoints'][name] != sha256(path):
            raise ValueError(f'Checkpoint changed after lock: {name}')
    return lock, {name: torch.load(path, weights_only=True, map_location='cpu') for name, path in paths.items()}


def holdout_inputs(index, query, archive, raw, stage, device):
    original_views = [(view, crc) for i in query
                      for view, crc in zip(index['objects'][i]['views'], index['objects'][i]['view_crc32'], strict=True)]
    pixel_ids = (np.array([index['objects'][i]['first_view'] for i in query])[:, None] + np.arange(VIEWS)).ravel()
    images = raw[pixel_ids]

    def decode(item):
        name, crc = item
        if f'{archive.getinfo(name).CRC:08x}' != crc:
            raise ValueError(f'Original holdout image changed: {name}')
        with Image.open(BytesIO(archive.read(name))) as image:
            return native_crop(image)

    with ThreadPoolExecutor(max_workers=6) as pool:
        crop = np.stack(list(pool.map(decode, original_views, buffersize=24)))
    encoder = appearance_encoder(device)
    packed = encode_rgb(images, encoder, device, crops=crop)
    print(f'Encoded {len(images)} locked original holdout RGB images.', flush=True)
    return normalize_feats(*packed, stage, device)


@torch.inference_mode()
def frozen_predictions(features, states):
    saved = states['shared-kcal-per-gram.pt']['state']
    density = Density(saved['center']).to(features.device).eval()
    density.load_state_dict(saved)
    kcal_per_gram = density(features).clamp(-5.3, math.log(9.5)).exp()
    predictions = {}
    for name in ARMS:
        saved = states[f'{name}.pt']['state']
        quantity = Quantity(saved['center']).to(features.device).eval()
        quantity.load_state_dict(saved)
        amount = quantity(features).clamp(-4., 8.5).exp()
        energy = amount[:, 1] * kcal_per_gram
        predictions[name] = torch.column_stack((amount, energy)).cpu().numpy().reshape(-1, VIEWS, 3).astype(np.float64)
    return predictions


def read_reference(data, root):
    verified = read_json(root / 'verified-gate.json')
    arm = verified['best_arm']
    record = verified['best_candidates_including_same_split_exploration'][arm]
    folder = root / 'quantity-gated' / 'evaluation' / arm
    rgb = folder / 'validation-rgb-predictions.csv'
    weight = folder / 'validation-weight-predictions.csv'
    if sha256(rgb) != record['prediction_sha256'] or sha256(weight) != record['weight_predictions_sha256']:
        raise ValueError('Original single-RGB incumbent ledger hash differs from verification')
    with rgb.open(encoding='utf-8', newline='') as stream:
        values = read_ledger(stream, data)
    with weight.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    identities = [(data.objects[i]['object_id'], view) for i in data.val for view in data.objects[i]['views']]
    if [(row['object_id'], row['rgb_member']) for row in rows] != identities:
        raise ValueError('Existing weight ledger does not match validation views')
    grams = np.array([float(row['predicted_weight_g']) for row in rows]).reshape(-1, VIEWS)
    return np.stack((values[..., 0], grams, values[..., 1]), axis=-1), float(verified['score'])


def metrics(truth, predicted, scale):
    if predicted.shape != (len(truth), VIEWS, 3) or not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError('Invalid single-image prediction dimensions or values')
    signed = predicted - truth[:, None]
    error = np.abs(signed).mean(1)
    mean = error.mean(0)
    return {**dict(zip(('volume_mae_ml', 'weight_mae_g', 'energy_mae_kcal'), mean.tolist(), strict=True)),
            'composite_error': float((mean[[0, 2]] / scale).mean()), 'weight_bias_g': float(signed[..., 1].mean()),
            'volume_bias_ml': float(signed[..., 0].mean()), 'objects': len(truth), 'images': len(truth) * VIEWS}, error


def pairwise(control, candidate, scale):
    difference = candidate - control
    columns = np.column_stack((difference, 100 * (difference[:, [0, 2]] / scale).mean(1)))
    sampled = np.random.default_rng(SCREEN_SEED).integers(len(columns), size=(BOOTSTRAP_DRAWS, len(columns)))
    limits = np.quantile(columns[sampled].mean(1), [.025, .975], axis=0).T
    return {name: {'delta': float(mean), 'interval_95': bound.tolist()}
            for name, mean, bound in zip((*NAMES, 'score_percentage_points'), columns.mean(0), limits, strict=True)}


def make_groups(split, truth, scaled_classes, index):
    dev = np.array(split['development'])
    held = np.array(split['large_holdout'])
    covered = np.array([i for i in held if index['objects'][i]['class_name'] in scaled_classes], dtype=int)
    return {'development': dev, 'development_large': dev[truth[dev, 1] >= split['threshold_g']],
            'locked_large': held, 'locked_large_above_class_max': np.array(split['above_class_training_max']),
            'locked_large_rendered_categories': covered}


def write_ledgers(path, index, all_outputs, truth):
    rows = []
    for split_name, (ids, predictions) in all_outputs.items():
        for arm, prediction in predictions.items():
            for i, values in zip(ids, prediction, strict=True):
                source = index['objects'][i]
                v, w, e = truth[i].tolist()
                for member, (pv, pw, pe) in zip(source['views'], values.tolist(), strict=True):
                    rows.append({'split': split_name, 'arm': arm, 'dataset_index': int(i), 'object_id': source['object_id'],
                                 'class_name': source['class_name'], 'rgb_member': member, 'true_volume_ml': v,
                                 'true_weight_g': w, 'true_energy_kcal': e, 'volume_ml': pv, 'weight_g': pw,
                                 'energy_kcal': pe, 'kcal_per_g': pe / pw})
    save_csv(path, rows)


def run(args):
    torch.set_num_threads(5)
    directory = args.output
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(args.prepared)
    index = read_json(args.prepared / 'dataset.json')
    lock, states = checkpoints(data, directory)
    split = read_json(directory / 'locked-split.json')
    dev = split['development']
    held = split['large_holdout']
    if [index['objects'][i]['object_id'] for i in dev] != [data.objects[i]['object_id'] for i in data.val]:
        raise ValueError('Validation identity order changed')
    if set(lock['fitted_train_indices']).intersection(held) or set(lock['fitted_mesh_indices']).intersection(held):
        raise ValueError('An evaluation specimen appeared in the fitting record')
    shape = states['rgb-normalization.pt']
    standard = (shape['mean'], shape['std'])
    outline = foreground_cache(data, RGB_STUDY)[data.val]
    appearance = np.load(args.assets / 'imagenet-crop.npy', mmap_mode='r', allow_pickle=False)[data.val]
    dev_features = normalize_feats(appearance, outline, standard, device).flatten(0, 1)
    test = index['objects']
    with ZipFile(verify_archive(index)) as archive:
        weight = archive_weights(archive, index)
        if partition(index, weight) != split:
            raise ValueError('Recomputed specimen groups differ before inference')
        held_features = holdout_inputs(index, held, archive, data.rgb_cache(), standard, device)
    volume, energy = np.asarray([row['targets'] for row in test], dtype=np.float32).astype(np.float64).T
    truth = np.column_stack((volume, weight, energy))
    means = truth[split['train']][:, [0, 2]].mean(0)
    dev_predictions = frozen_predictions(dev_features, states)
    held_predictions = frozen_predictions(held_features, states)
    previous, score = read_reference(data, args.incumbent)
    replay, _ = metrics(truth[dev], previous, means)
    if abs(replay['composite_error'] - score) > 1e-8:
        raise ValueError('The previous development score failed replay')
    scale = (dev_predictions['mesh_3d_scale'][..., :2] / dev_predictions['mesh_1x'][..., :2]) ** TRANSFER_STRENGTH
    dev_predictions[PREVIOUS] = previous
    dev_predictions[TRANSFER] = previous * np.stack((scale[..., 0], scale[..., 1], scale[..., 1]), axis=-1)
    all_outputs = {'development': (dev, dev_predictions), 'locked_large': (held, held_predictions)}
    ledger = directory / 'single-rgb-predictions.csv'
    write_ledgers(ledger, index, all_outputs, truth)
    scaled_classes = {test[i]['class_name'] for i in lock['fitted_mesh_indices']}
    groups = make_groups(split, truth, scaled_classes, index)
    records, comparisons = {}, {}
    object_rows = []
    for group, query in groups.items():
        if len(query) == 0:
            continue
        full, predictions = all_outputs['development' if group.startswith('development') else 'locked_large']
        slots = np.searchsorted(full, query)
        metrics_by_arm, errors = {}, {}
        for arm, estimate in predictions.items():
            subset = estimate[slots]
            metrics_by_arm[arm], errors[arm] = metrics(truth[query], subset, means)
            for i, error, bias in zip(query, errors[arm], (subset - truth[query, None]).mean(1), strict=True):
                object_rows.append({'group': group, 'arm': arm, 'object_id': index['objects'][i]['object_id'],
                                    'true_weight_g': truth[i, 1], 'volume_mae_ml': error[0], 'weight_mae_g': error[1],
                                    'energy_mae_kcal': error[2], 'mean_weight_error_g': bias[1]})
        records[group] = metrics_by_arm
        controls = [(control, 'mesh_3d_scale') for control in ARMS[:3]]
        if group.startswith('development'):
            controls.append((PREVIOUS, TRANSFER))
        comparisons[group] = {f'{candidate}_vs_{control}': pairwise(errors[control], errors[candidate], means)
                              for control, candidate in controls}
        for arm, record in metrics_by_arm.items():
            print(f"{group}/{arm}: {record['composite_error']:.6f}, "
                  f"{record['volume_mae_ml']:.2f} mL, {record['weight_mae_g']:.2f} g, "
                  f"{record['energy_mae_kcal']:.2f} kcal.", flush=True)
    save_csv(directory / 'per-object-errors.csv', object_rows)
    best = min(records['development'], key=lambda key: records['development'][key]['composite_error'])
    best_new = min((*ARMS, TRANSFER), key=lambda key: records['development'][key]['composite_error'])
    atomic_json(directory / 'evaluation.json',
                {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'other_training_seeds': [],
                 'images_per_prediction': 1, 'holdout_original_images': len(held) * VIEWS,
                 'holdout_input_depth_or_mesh_count': 0, 'holdout_used_before_lock': False,
                 'locked_model_record_sha256': sha256(directory / 'locked-models.json'),
                 'truth_and_normalization_scope': 'Dataset labels; original training means for volume and energy',
                 'train_mean_volume_ml_and_energy_kcal': means.tolist(), 'predictions_sha256': sha256(ledger),
                 'object_ledger_sha256': sha256(directory / 'per-object-errors.csv'), 'groups': records,
                 'group_dataset_indices': {name: query.tolist() for name, query in groups.items()},
                 'paired_differences': comparisons, 'bootstrap_draws': BOOTSTRAP_DRAWS,
                 'dev_only_reference_transfer': {'strength': TRANSFER_STRENGTH, 'delta': 'mesh_3d_scale minus mesh_1x'},
                 'best_development_arm': best, 'best_new_arm': best_new,
                 'best_development_score': records['development'][best]['composite_error'],
                 'gate': split['gate_development_score'],
                 'gate_passed': records['development'][best]['composite_error'] <= split['gate_development_score']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--incumbent', type=Path, default=INCUMBENT)
    run(parser.parse_args())
