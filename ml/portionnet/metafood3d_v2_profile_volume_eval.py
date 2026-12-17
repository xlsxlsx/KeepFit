"""Compare independent geometry with fixed-energy legacy volume predictions."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_profile_volume import ARMS, BLEND, VolumeEstimator, predict
from .metafood3d_v2_profile_volume_data import ASSETS, CACHE, OUTPUT, PREPARED, REFERENCE, VIEWS
from .metafood3d_v2_profile_volume_data import arrays, heldout_inputs, inputs_from_args
from .metafood3d_v2_under25 import SCREEN_SEED
from .metafood3d_v2_volume_fusion_eval import BASELINE, comparison, score


POLICIES = ('standalone', 'blend', 'outside_upper', 'lower_bound_upper')


def checked_lock(output):
    lock = read_json(output / 'locked-models.json')
    for key, file in (('protocol_sha256', 'protocol.json'), ('split_sha256', 'locked-split.json'),
                      ('oof_sha256', 'training-oof.json')):
        if lock[key] != sha256(output / file):
            raise ValueError(f'Locked model input changed: {file}')
    for path, digest in lock['weights'].items():
        if digest != sha256(output / path):
            raise ValueError('Locked trained checkpoint changed')
    protocol = read_json(output / 'protocol.json')
    for name, digest in protocol['recipe_sources'].items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Fit source changed after the model was locked')
    if protocol['holdout_rgb_in_fit'] or protocol['development_labels_in_fit']:
        raise ValueError('Expected original training-only fitting')
    return protocol, lock


def legacy(inputs):
    directory = REFERENCE
    record = read_json(directory / 'evaluation.json')
    ledger = directory / 'single-rgb-predictions.csv'
    evidence = read_json(directory / 'verified-evidence.json')
    if (not evidence['fixed_energy_verified'] or record['dataset_sha'] != inputs.data.fingerprint
            or record['ledger_sha256'][ledger.name] != sha256(ledger)
            or read_json(directory / 'locked-split.json') != inputs.split):
        raise ValueError('The equal-volume baseline or original energy ledger changed')
    from_ledger = {}
    with ledger.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['arm'] != BASELINE:
                continue
            key = (row['scope'], int(row['object_index']), row['rgb_member'])
            if key in from_ledger:
                raise ValueError('Duplicate original RGB reference')
            from_ledger[key] = row
    groups = {}
    for scope, group in (('development', 'development'), ('locked_large', 'large_holdout')):
        ids = inputs.split[group]
        reference = []
        for i in ids:
            obj = inputs.index['objects'][i]
            for member in obj['views']:
                row = from_ledger.pop((scope, i, member))
                fields = ('original_texture_ml', 'original_scale_ml', 'prediction_volume_ml', 'fixed_energy_kcal')
                a, b, mean, energy = (float(row[key]) for key in fields)
                if mean != (a + b) / 2. or row['object_id'] != obj['object_id']:
                    raise ValueError('Historic reference does not implement the fixed mean recipe')
                reference.append((a, b, mean, energy))
        groups[scope] = np.asarray(reference, dtype=np.float64).reshape(len(ids), VIEWS, 4)
    if from_ledger:
        raise ValueError('An original evaluation ledger has a changed object or scope')
    return groups, record


def candidates(directory, tensors, reference, device, calibration):
    base = reference[:, :, 2]
    upper = np.max(reference[:, :, :2], axis=2)
    estimates, measures = {BASELINE: base}, {}
    for arm, (uses_profile, _, _) in ARMS.items():
        state = torch.load(directory / 'complete-train' / f'{arm}.pt', weights_only=True, map_location='cpu')
        model = VolumeEstimator(uses_profile, state['setup']).to(device)
        model.load_state_dict(state['model'])
        model.eval()
        v, sides, fill = predict(model, tensors)
        pred = v.astype(np.float64)
        bound = calibration[arm]
        limits = np.asarray(bound['lower_multiplier'])[np.searchsorted(bound['edges_ml'], pred)]
        low = pred * limits
        raw_updates = (pred, (1 - BLEND) * base + BLEND * pred,
                       base + BLEND * np.maximum(0., pred - upper),
                       base + BLEND * np.maximum(0., low - upper))
        for mode, result in zip(POLICIES, raw_updates, strict=True):
            estimates[f'{arm}_{mode}'] = result
        measures[arm] = {'volume': v, 'log_sides': sides, 'log_fill': fill, 'oof_lower_bound': low}
    return estimates, measures


def directional_stats(pred, old, endpoints, labels):
    actual = np.broadcast_to(labels[:, :1], old.shape)
    common_low = actual > endpoints.max(axis=-1)
    update = pred - old
    trigger = update > 1e-8
    absolute_delta = abs(pred - actual) - abs(old - actual)
    return {'share_views_underestimated_by_both': float(common_low.mean()),
            'positive_update_views': int(trigger.sum()),
            'both_low_share_among_positive': float(common_low[trigger].mean()) if trigger.any() else None,
            'mae_delta_on_both_low_ml': float(absolute_delta[common_low].mean()) if common_low.any() else None,
            'mae_delta_other_views_ml': float(absolute_delta[~common_low].mean()) if (~common_low).any() else None}


def evaluate(scope, choices, ref, truth, means, sample):
    energy = ref[sample, :, 3]
    labels = truth[sample]
    anchor, errors = score(choices[BASELINE][sample], energy, labels, means)
    stats, deltas = {}, {}
    for mode, values in choices.items():
        pred = values[sample]
        if not np.isfinite(pred).all() or pred.min() <= 0:
            raise ValueError(f'Invalid volume prediction in {mode}')
        entry, paired = score(pred, energy, labels, means)
        stats[mode] = {**entry, **directional_stats(pred, ref[sample, :, 2], ref[sample, :, :2], labels)}
        deltas[mode] = comparison(paired, errors, means)
    best = min(stats, key=lambda key: stats[key]['volume_mae_ml'])
    print(f"{scope}: equal {anchor['volume_mae_ml']:.3f}, lowest {best} "
          f"{stats[best]['volume_mae_ml']:.3f} mL, E {anchor['energy_mae_kcal']:.3f} kcal.", flush=True)
    stats[BASELINE]['energy_unchanged'] = True
    return stats, deltas


def rows(scope, inputs, ids, targets, ref, choices):
    for j, i in enumerate(ids):
        obj = inputs.index['objects'][i]
        actual_v, actual_e = map(float, targets[j])
        for k, member in enumerate(obj['views']):
            a, b, _, energy = ref[j, k]
            for arm, values in choices.items():
                yield {'scope': scope, 'arm': arm, 'object_index': i, 'object_id': obj['object_id'], 'rgb_member': member,
                       'actual_volume_ml': actual_v, 'actual_energy_kcal': actual_e, 'original_texture_ml': float(a),
                       'original_scale_ml': float(b), 'fixed_energy_kcal': float(energy), 'prediction_volume_ml': float(values[j, k])}


def run(args):
    torch.set_num_threads(5)
    out = args.output
    protocol, lock = checked_lock(out)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    inputs = inputs_from_args(args)
    if inputs.data.fingerprint != protocol['dataset_sha'] or inputs.split != read_json(out / 'locked-split.json'):
        raise ValueError('Locked training or evaluation identities changed')
    features, notes = arrays(inputs, args.assets, args.cache, device)
    if protocol['inputs'] != notes:
        raise ValueError('ImageNet or silhouette feature source changed')
    baselines, old = legacy(inputs)
    query = {'development': (inputs.split['development'], tuple(value[inputs.data.val] for value in features)),
             'locked_large': (inputs.split['large_holdout'], heldout_inputs(inputs, device))}
    oof = read_json(out / 'training-oof.json')
    calibrators = oof['lower_bound_calibration']
    means = inputs.data.targets[inputs.data.train].astype(np.float64).mean(0)
    output_rows, stats, contrasts, geometry, bounds = [], {}, {}, {}, {}
    for scope, (ids, tensors) in query.items():
        truth = np.asarray([inputs.index['objects'][i]['targets'] for i in ids], dtype=np.float32).astype(np.float64)
        reference = baselines[scope]
        methods, inferred = candidates(out, tensors, reference, device, calibrators)
        output_rows.extend(rows(scope, inputs, ids, truth, reference, methods))
        for arm, evidence in inferred.items():
            geometry.update({f'{scope}/{arm}/{name}': value for name, value in evidence.items()})
        target = truth[:, :1]
        old_endpoints = reference[..., :2]
        all_endpoints = np.dstack((old_endpoints, *(info['volume'] for info in inferred.values())))
        bounds[scope] = {
            'old_interval_ideal_volume_mae_ml': float(abs(np.clip(target, old_endpoints.min(2), old_endpoints.max(2)) - target).mean()),
            'all_estimators_interval_ideal_volume_mae_ml':
                float(abs(np.clip(target, all_endpoints.min(2), all_endpoints.max(2)) - target).mean())}
        members = np.asarray(ids)
        mask = (inputs.weights[members] >= inputs.split['threshold_g'] if scope == 'development'
                else np.isin(members, inputs.split['above_class_training_max']))
        for group, sample in ((scope, np.arange(len(ids))), (scope + '_tail', np.flatnonzero(mask))):
            stats[group], contrasts[group] = evaluate(group, methods, reference, truth, means, sample)
        if abs(stats[scope][BASELINE]['composite_error'] - old['scores'][scope][BASELINE]['composite_error']) > 1e-10:
            raise ValueError('Equal mean baseline or fixed energy failed replay')
    ledger = out / 'single-rgb-predictions.csv'
    save_csv(ledger, output_rows)
    geom = out / 'predicted-volume-geometry.npz'
    np.savez_compressed(geom, **geometry)
    order = sorted(stats['development'], key=lambda method: stats['development'][method]['composite_error'])
    atomic_json(out / 'evaluation.json',
                {'seed': SCREEN_SEED, 'dataset_sha': inputs.data.fingerprint, 'scores': stats,
                 'paired_comparisons': contrasts, 'interval_diagnostic_only': bounds, 'development_rank': order,
                 'geometry_selected_from_training_oof': oof['preferred_branch_by_oof_mae'],
                 'image_inputs_per_prediction': 1, 'test_point_cloud_or_depth_inputs': 0,
                 'earlier_holdout_reused': True, 'volume_energy_train_means': means.tolist(),
                 'validation_gate': protocol['validation_gate'],
                 'gate_passed': stats['development'][order[0]]['composite_error'] <= protocol['validation_gate'],
                 'weights_sha256': sha256(out / 'locked-models.json'), 'ledger_sha256': sha256(ledger),
                 'inferred_geometry_sha256': sha256(geom), 'legacy_source_sha256': old['ledger_sha256']['single-rgb-predictions.csv'],
                 'fixed_energy_checkpoint_sha256': old['source_energy_checkpoint_sha256']})
    print(f"Development lowest is {order[0]}, {stats['development'][order[0]]['composite_error']:.4%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
