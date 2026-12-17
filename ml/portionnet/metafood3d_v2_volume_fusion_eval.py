"""Evaluate locked volume candidates with the original full-fine-tune energy."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under25 import SCREEN_SEED
from .metafood3d_v2_volume_fusion import CALIBRATORS, HEAD_ARMS, SHRINK, adjusted, design
from .metafood3d_v2_volume_fusion_data import ASSETS, CACHE, EXPERTS, OUTPUT, PREPARED, VIEWS, Development
from .metafood3d_v2_volume_fusion_data import development_data, head_state, holdout_data, inference_pair, read_split, sources


BASELINE = 'equal_average'
DRAWS = 10000


def load_lock(folder):
    recipe_path = folder / 'protocol.json'
    split_path = folder / 'locked-split.json'
    lock = read_json(folder / 'locked-models.json')
    if (lock['protocol_sha256'] != sha256(recipe_path) or lock['split_sha256'] != sha256(split_path)
            or any(digest != sha256(folder / name) for name, digest in lock['checkpoints'].items())):
        raise ValueError('A trained volume model or split changed before evaluation')
    protocol = read_json(recipe_path)
    if any(protocol[field] != 0 for field in ('development_labels_in_fit', 'holdout_image_inputs_in_fit', 'energy_regression_updates')):
        raise ValueError('Expected fixed energy and training-only volume refits')
    return protocol, lock


def extract(path, positions):
    frame_ids = (np.asarray(positions)[:, None] * VIEWS + np.arange(VIEWS)).ravel()
    with np.load(path, allow_pickle=False) as volumes:
        return {key: volumes[key][positions if key in ('volume', 'entropy', 'energy') else frame_ids]
                for key in volumes.files}


@torch.no_grad()
def estimates(directory, data, device):
    shape = data['volume'].shape[:2]
    originals = data['volume'].astype(np.float64)
    base = originals.reshape(-1, 2)
    original_means = originals.mean(-1)
    pred = {'texture_only': originals[..., 0], 'scale_only': originals[..., 1], BASELINE: original_means,
            'geometric_mean': np.sqrt(np.prod(originals, axis=-1))}
    weights = {'texture_only': 1., 'scale_only': 0., BASELINE: .5}
    components = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in data.items() if k != 'energy'}
    features = design(components)
    calibrators = torch.load(directory / 'calibrators.pt', map_location=device, weights_only=True)
    for mode in CALIBRATORS:
        answer, blend = adjusted(mode, components['volume'].reshape(-1, 2), features, calibrators[mode])
        pred[mode] = answer.cpu().numpy().astype(np.float64).reshape(*shape)
        if mode.endswith('weight'):
            weights[mode] = blend.cpu().numpy().reshape(*shape)
    for arm in HEAD_ARMS:
        saved = torch.load(directory / arm / 'final.pt', map_location='cpu', weights_only=True)
        pieces = [inference_pair(components[key], components['outline'], saved['heads'][key], device)[0].cpu().numpy()
                  for key in ('texture', 'scale')]
        both = np.stack(pieces, -1).astype(np.float64)
        pred[arm] = both.mean(-1).reshape(*shape)
        pred[f'{arm}_35'] = (base * (both / base) ** SHRINK).mean(-1).reshape(*shape)
        weights[arm], weights[f'{arm}_35'] = .5, .5
    return pred, {key: np.broadcast_to(value, shape) for key, value in weights.items()}


def score(volume, energy, truth, normalization):
    error = abs(volume - truth[:, 0, None]).mean(1)
    energy_loss = abs(energy - truth[:, 1, None]).mean(1)
    error_v, error_e = float(error.mean()), float(energy_loss.mean())
    return {'volume_mae_ml': error_v, 'energy_mae_kcal': error_e,
            'composite_error': float(.5 * (error_v / normalization[0] + error_e / normalization[1])),
            'within_specimen_view_std_ml': float(volume.std(axis=1).mean()),
            'mean_volume_bias_ml': float((volume - truth[:, 0, None]).mean()),
            'objects': len(truth), 'images': volume.size}, error


def bounds(data, truth, normalization, threshold):
    ends = data['volume']
    energy = data['energy'].astype(np.float64)
    lower, upper = np.min(ends, axis=-1), np.max(ends, axis=-1)
    ideal = np.clip(truth[:, 0, None], lower, upper)
    oracle, _ = score(ideal, energy, truth, normalization)
    goal_mae = float(normalization[0] * (2. * threshold - oracle['energy_mae_kcal'] / normalization[1]))
    return {'ideal_convex_mix_volume_mae_ml': oracle['volume_mae_ml'],
            'ideal_convex_mix_composite': oracle['composite_error'],
            'volume_mae_required_at_fixed_energy_ml': goal_mae,
            'diagnostic_uses_labels': True}


def comparison(absolute, baseline, normalization):
    change = absolute - baseline
    indices = np.random.default_rng(SCREEN_SEED).integers(len(change), size=(DRAWS, len(change)))
    low, high = np.percentile(change[indices].mean(1), [2.5, 97.5])
    ppm = 50 / normalization[0]
    return {'volume_mae_delta_ml': float(change.mean()), 'volume_interval_95_ml': [float(low), float(high)],
            'composite_delta_pp': float(change.mean() * ppm), 'composite_interval_95_pp': [float(low * ppm), float(high * ppm)]}


def report_group(index, ids, truth, measurements, amounts, normalization, weights, positions, group):
    energy = measurements['energy'].astype(np.float64)[positions]
    labels = truth[positions]
    rows, entries, contrasts = [], {}, {}
    baseline = abs(amounts[BASELINE][positions] - labels[:, 0, None]).mean(1)
    for name, predictions in amounts.items():
        model = predictions[positions]
        if not np.isfinite(model).all() or np.any(model <= 0):
            raise ValueError(f'Invalid physical quantity in {name}')
        record, error = score(model, energy, labels, normalization)
        if name in weights:
            record['mean_texture_weight'] = float(weights[name][positions].mean())
        contrasts[name] = comparison(error, baseline, normalization)
        entries[name] = record
        for j, err, est in zip(positions, error, model, strict=True):
            record = index['objects'][ids[j]]
            rows.append({'group': group, 'arm': name, 'object_id': record['object_id'],
                         'volume_mae_ml': float(err), 'volume_bias_ml': float(est.mean() - truth[j, 0]),
                         'mean_prediction_ml': float(est.mean())})
        print(f"{group}/{name}: {entries[name]['composite_error']:.4%}, "
              f"V MAE {entries[name]['volume_mae_ml']:.3f} mL, E MAE {entries[name]['energy_mae_kcal']:.3f} kcal.", flush=True)
    return entries, contrasts, rows


def write_rows(index, scope, ids, truth, inputs, amounts, weights):
    for j, item in enumerate(ids):
        row = index['objects'][item]
        for k, member in enumerate(row['views']):
            for arm in amounts:
                yield {'scope': scope, 'arm': arm, 'object_index': item, 'object_id': row['object_id'],
                       'rgb_member': member, 'actual_volume_ml': float(truth[j, 0]), 'actual_energy_kcal': float(truth[j, 1]),
                       'original_texture_ml': float(inputs['volume'][j, k, 0]),
                       'original_scale_ml': float(inputs['volume'][j, k, 1]),
                       'prediction_volume_ml': float(amounts[arm][j, k]), 'fixed_energy_kcal': float(inputs['energy'][j, k]),
                       'texture_weight': float(weights[arm][j, k]) if arm in weights else ''}


def run(args):
    torch.set_num_threads(6)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    protocol, lock = load_lock(args.output)
    data = Development.load(args.prepared)
    index, archive, split, masses = read_split(data)
    components, evidence = development_data(data, args.assets, args.cache, device)
    if evidence != protocol['input_replay'] or split != read_json(args.output / 'locked-split.json'):
        raise ValueError('Original expert predictions or split differ from the locked fitting data')
    dev = extract(components, data.val)
    sample = np.array([0, len(data.val) // 2, len(data.val) - 1])
    raw = holdout_data(data, index, archive, np.asarray(split['development'])[sample], device)
    sample_error = {}
    for key in ('volume', 'energy'):
        input_error = abs(raw[key] - dev[key][sample])
        if not np.allclose(raw[key], dev[key][sample], atol=.55, rtol=.028):
            raise ValueError(f'Raw single-image pipeline failed replay for {key}, max difference {input_error.max()}')
        sample_error[key] = float(input_error.max())
    held = holdout_data(data, index, archive, split['large_holdout'], device)
    normalized = data.targets[data.train].astype(np.float64).mean(0)
    truth = np.asarray([row['targets'] for row in index['objects']], dtype=np.float32).astype(np.float64)
    ledgers, by_object, tables, diffs, limits = [], [], {}, {}, {}
    for scope, received, ids in (('development', dev, split['development']), ('locked_large', held, split['large_holdout'])):
        estimates_for, weights = estimates(args.output, received, device)
        labels = truth[ids]
        ledgers.extend(write_rows(index, scope, ids, labels, received, estimates_for, weights))
        limits[scope] = bounds(received, labels, normalized, protocol['gate'])
        ids_array = np.asarray(ids)
        query = np.arange(len(ids_array))
        secondary = (query[masses[ids_array] >= split['threshold_g']] if scope == 'development'
                     else query[np.isin(ids_array, split['above_class_training_max'])])
        by_group = {scope: query, 'development_large' if scope == 'development' else 'locked_large_above_class_max': secondary}
        for group, positions in by_group.items():
            tables[group], diffs[group], rows = report_group(index, ids, labels, received, estimates_for,
                                                            normalized, weights, positions, group)
            by_object.extend(rows)
    result = args.output
    paths = result / 'single-rgb-predictions.csv', result / 'per-object-errors.csv'
    for path, rows in zip(paths, (ledgers, by_object), strict=True):
        save_csv(path, rows)
    ranking = sorted(tables['development'], key=lambda k: tables['development'][k]['composite_error'])
    atomic_json(result / 'evaluation.json',
                {'seed': SCREEN_SEED, 'dataset_sha': data.fingerprint, 'scores': tables, 'paired_vs_equal': diffs,
                 'convex_mix_limit': limits, 'train_means_ml_kcal': normalized.tolist(), 'development_order': ranking,
                 'gate': protocol['gate'], 'gate_passed': tables['development'][ranking[0]]['composite_error'] <= protocol['gate'],
                 'draw_count': DRAWS, 'original_single_rgb_per_prediction': 1, 'raw_replay_check_dev_frames': len(sample) * VIEWS,
                 'raw_replay_max_abs': sample_error, 'same_historical_holdout_as_mesh_study': True,
                 'energy_source': EXPERTS[2], 'source_energy_checkpoint_sha256': evidence['evidence']['checkpoints']['heads'][EXPERTS[2]],
                 'model_lock_sha256': sha256(result / 'locked-models.json'),
                 'ledger_sha256': {p.name: sha256(p) for p in paths}})
    print(f"Best development candidate: {ranking[0]}, {tables['development'][ranking[0]]['composite_error']:.4%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
