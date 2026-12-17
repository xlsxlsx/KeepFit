"""Audit matched teacher ledgers and quantify new-object, large-portion and ranking effects."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from .common import atomic_json, fingerprint, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_paper_teacher import OUTPUT
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


PARENT = OUTPUT.parent / 'metafood3d-v2-phase6-tail-portion-gate-v1' / 'volume-only-predictions.csv'


def relative(errors, truth):
    result = []
    for i in range(truth.shape[-1]):
        positive = truth[:, i] > 0.
        numerator = errors[..., i][:, positive]
        denominator = truth[positive, i][None, :, None]
        result.append(float(100 * (numerator / denominator).mean()))
    return result


def masks(data):
    targets = data.targets[data.val, 0]
    classes = data.classes[data.val]
    upper = np.zeros(len(data.val), dtype=bool)
    within = upper.copy()
    for category in np.unique(classes):
        support = data.targets[data.train[data.classes[data.train] == category], 0]
        selected = classes == category
        if len(support) >= 2:
            upper[selected] = targets[selected] > support.max()
            within[selected] = (targets[selected] >= support.min()) & (targets[selected] <= support.max())
    train_quartiles = np.quantile(data.targets[data.train].astype(np.float64), .75, axis=0)
    large = data.targets[data.val] >= train_quartiles
    return {'all': np.ones(len(data.val), dtype=bool), 'above_same_class_max': upper,
            'within_same_class_range': within, 'largest_volume_quartile': large[:, 0],
            'largest_energy_quartile': large[:, 1]}


def pairs(data):
    volume = data.targets[data.val, 0].astype(np.float64)
    groups = data.classes[data.val]
    results = []
    for group in np.unique(groups):
        sorted_member = np.flatnonzero(groups == group)
        sorted_member = sorted_member[volume[sorted_member].argsort()]
        results.extend((small, large) for small, large in itertools.combinations(sorted_member, 2)
                       if volume[large] >= 1.25 * volume[small])
    return np.asarray(results, dtype=int).reshape(-1, 2)


def describe(forecasts, expected, selection, portions, normalizers):
    errors = forecasts - expected[None, :, None]
    record = {}
    for name, mask in selection.items():
        mean = np.abs(errors[:, mask]).mean((1, 2))
        row = {'objects': int(mask.sum()), 'views': int(mask.sum() * VIEWS),
               'mae': mean.mean(0).tolist(), 'seed_mae': mean.tolist(),
               'signed_error': errors[:, mask].mean((0, 1, 2)).tolist(),
               'normalized_pct': float(100 * (mean / normalizers).mean()),
               'mape_pct': relative(np.abs(errors[:, mask]), expected[mask])}
        record[name] = row
    if len(portions):
        small, large = portions.T
        by_volume = forecasts[..., 0]
        pair_difference = by_volume[:, large] - by_volume[:, small]
        correct = (pair_difference > 0).astype(float) + .5 * (pair_difference == 0)
        truth_difference = expected[large, 0] - expected[small, 0]
        record['same_class_portion_order'] = {'pairs': len(small), 'paired_views': len(small) * VIEWS,
            'correct_pct': float(100 * correct.mean()),
            'difference_mae_ml': float(np.abs(pair_difference - truth_difference[None, :, None]).mean())}
    return record


def compare(candidate, reference, truth, groups, normalizers, object_ids):
    delta = np.abs(candidate - truth[None, :, None]) - np.abs(reference - truth[None, :, None])
    change = delta.mean(2)
    records = {}
    rng = np.random.default_rng(7)
    for label, mask in groups.items():
        per_seed = change[:, mask]
        if not mask.any():
            continue
        averaged = per_seed.mean(0)
        x = np.column_stack((averaged, 100 * (averaged / normalizers).mean(1)))
        draw = rng.integers(0, len(x), size=(10000, len(x)))
        units = ('volume_ml', 'energy_kcal', 'normalized_pp')
        intervals = np.quantile(x[draw].mean(1), [.025, .975], axis=0)
        outcomes = {}
        for i, name in enumerate(units):
            values = x[:, i]
            extreme = int(np.abs(values).argmax())
            outcomes[name] = {'delta': float(values.mean()), 'ci95': intervals[:, i].tolist(),
                              'improved_objects': int((values < 0.).sum()),
                              'largest_absolute_effect_object': object_ids[mask][extreme],
                              'delta_without_largest_effect': float(np.delete(values, extreme).mean()) if len(values) > 1 else None}
        records[label] = outcomes
        records[label]['seeds_with_lower_mae'] = (per_seed.mean(1) < 0).sum(0).tolist()
    return records


def load(data, directory, protocol, partial):
    result, true_pointcloud = {}, {}
    for arm in protocol['arm_order']:
        result[arm], true_pointcloud[arm] = {}, {}
        for seed in protocol['seeds']:
            folder = directory / f'{arm}-seed{seed}'
            path = folder / 'summary.json'
            if partial and not path.exists():
                continue
            record = read_json(path)
            stamp = fingerprint({**protocol, 'arm': arm, 'seed': seed})
            if (stamp != record['protocol_fingerprint'] or record['historical_test_evaluations'] != 0
                    or record['epoch'] != protocol['epochs_fixed_before_development']
                    or sha256(folder / 'predictions.csv') != record['ledger_sha256']
                    or sha256(folder / 'model.pt') != record['model_sha256']):
                raise ValueError(f'Experiment evidence failed verification for {folder}.')
            for filename, field, store in [('predictions.csv', 'rgb', result),
                                          ('pointcloud-control.csv', 'pointcloud_inference_control', true_pointcloud)]:
                if record[field] is None:
                    continue
                numbers = open_ledger(folder / filename, data)
                expected = data.targets[data.val].astype(np.float64)
                errors = np.abs(numbers - expected[:, None])
                mae = errors.mean((0, 1))
                mape = relative(errors[None], expected)
                if not (np.allclose(mae, record[field]['mae'], rtol=0., atol=1e-8)
                        and np.allclose(mape, record[field]['mape_pct'], rtol=0., atol=1e-8)):
                    raise ValueError(f'Published errors failed independent recomputation in {folder}.')
                store[arm][seed] = numbers
    return result, true_pointcloud


def run(directory, partial):
    data = Development.load(PREPARED)
    protocol = read_json(directory / 'protocol.json')
    if protocol['dataset'] != data.fingerprint:
        raise ValueError('Experiment and scoring datasets differ.')
    original, pointcloud = load(data, directory, protocol, partial)
    truth = data.targets[data.val].astype(np.float64)
    object_ids = np.array([data.objects[i]['object_id'] for i in data.val])
    normalizers = data.targets[data.train].astype(np.float64).mean(0)
    selection, portions = masks(data), pairs(data)
    phase6 = open_ledger(PARENT, data)
    record = {'dataset': data.fingerprint, 'phase6_ledger_sha256': sha256(PARENT),
              'historical_test_evaluations': 0, 'scored_locked_final_epoch': protocol['epochs_fixed_before_development'],
              'donors': {k: v for k, v in read_json(directory / 'wrong-donors.json').items() if k != 'pairs'},
              'phase6': describe(phase6[None], truth, selection, portions, normalizers), 'rgb': {}, 'pointcloud_inference_control': {},
              'contrasts': {}, 'partial': partial}
    for source, key in [(original, 'rgb'), (pointcloud, 'pointcloud_inference_control')]:
        for arm, by_seed in source.items():
            if not by_seed:
                continue
            p = np.stack(list(by_seed.values()))
            row = describe(p, truth, selection, portions, normalizers)
            row['seeds'] = list(by_seed)
            metric_key = 'rgb' if key == 'rgb' else 'pointcloud_inference_control'
            accuracy = [read_json(directory / f'{arm}-seed{seed}' / 'summary.json')[metric_key]['accuracy_pct']
                        for seed in by_seed]
            row['accuracy_pct'] = float(np.mean(accuracy))
            row['seed_accuracy_pct'] = accuracy
            if key == 'rgb':
                row['vs_phase6'] = compare(p, phase6[None], truth, selection, normalizers, object_ids)
            record[key][arm] = row
    for first, second in [('dual-correct', 'dual-no-distill'), ('dual-correct', 'dual-wrong'),
                          ('dual-wrong', 'dual-no-distill'), ('dual-correct', 'rgb-only'),
                          ('dual-correct-rgb-every-batch', 'dual-correct'),
                          ('dual-correct-rgb-every-batch', 'rgb-only')]:
        common = sorted(set(original.get(first, {})) & set(original.get(second, {})))
        if not common:
            continue
        a = np.stack([original[first][seed] for seed in common])
        b = np.stack([original[second][seed] for seed in common])
        record['contrasts'][f'{first} minus {second}'] = compare(a, b, truth, selection, normalizers, object_ids)
    atomic_json(directory / ('partial-results.json' if partial else 'results.json'), record)
    for arm, row in record['rgb'].items():
        print(arm, row['seeds'], row['all']['mae'], row['all']['normalized_pct'],
              row['above_same_class_max']['mae'], row['within_same_class_range']['mae'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=OUTPUT)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    run(args.directory, args.partial)
