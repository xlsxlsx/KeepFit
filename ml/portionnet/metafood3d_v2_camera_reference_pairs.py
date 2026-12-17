"""Compare size ordering on distinct, jointly held ECUSTFD foods with opposing zooms."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_camera_reference import METHODS, OUTPUT, ZOOMS, evaluated_rows, measure, original


def load_inputs():
    rows, _, identity = original.read_manifest()
    protocol, experiment, ledger = [OUTPUT / name for name in ('protocol.json', 'results.json', 'predictions.csv')]
    results = read_json(experiment)
    metadata = read_json(protocol)
    if (results['ledger_sha256'] != sha256(ledger) or results['protocol_sha256'] != sha256(protocol)
            or any(metadata[name] != value for name, value in identity.items())):
        raise ValueError('The signed reference experiment no longer matches its inputs.')
    with ledger.open('r', encoding='utf-8', newline='') as stream:
        table = {(row['specimen_id'], float(row['zoom'])): row for row in csv.DictReader(stream)}
    views = [[table[row['specimen_id'], zoom] for zoom in ZOOMS] for row in rows]
    if len(table) != len(rows) * len(ZOOMS) or any(len({r['fold'] for r in g}) != 1 for g in views):
        raise ValueError('Each specimen and its transformed photos must share one held fold.')
    folds = np.array([int(group[0]['fold']) for group in views])
    np.testing.assert_array_equal(folds, original.splits(rows))
    target = np.array([float(row['volume_ml']) for row in rows])
    np.testing.assert_array_equal([[float(v['truth_ml']) for v in group] for group in views],
                                  np.broadcast_to(target[:, None], (len(rows), len(ZOOMS))))
    available = {key: np.array([[v[key] == 'True' for v in group] for group in views])
                 for key in ('food_visible', 'coin_visible', 'ellipse_detected')}
    predicted = {name: np.array([[float(v[f'{name}_ml']) for v in group] for group in views])
                 for name in ('class-median', *METHODS)}
    return rows, folds, target, available, predicted, ledger


def statistics(guess_low, guess_high, y_low, y_high):
    difference = guess_high - guess_low
    return {'ordering_pct': float(100. * ((difference > 0).mean() + .5 * (difference == 0).mean())),
            'median_predicted_big_to_small_ratio': float(np.median(guess_high / guess_low.clip(1.e-12))),
            'median_true_big_to_small_ratio': float(np.median(y_high / y_low)),
            'mae_of_estimated_quantity_difference_ml': float(np.abs(difference - (y_high - y_low)).mean())}


def compare(raw, visible, prediction, truth, category):
    i, j = raw.T
    original_slot = ZOOMS.index(1.)
    conditions = {'original_only': (1., 1.), 'small_zoom_in_big_zoom_out': (1.30, .70),
                  'small_zoom_out_big_zoom_in': (.70, 1.30), 'both_zoom_in': (1.30, 1.30)}
    comparison = {}
    for case, (first, second) in conditions.items():
        a, b = ZOOMS.index(first), ZOOMS.index(second)
        food = visible['food_visible'][i, a] & visible['food_visible'][j, b]
        coin = visible['coin_visible'][i, a] & visible['coin_visible'][j, b] & food
        cases = {}
        for label, group in (('food_inside', food), ('food_and_marker_inside', coin)):
            if not group.any():
                continue
            small, big = i[group], j[group]
            cases[label] = {'pairs': len(small), 'distinct_specimens': len(set(small) | set(big)),
                            'present_classes': sorted(set(category[small])), 'results': {
                key: {'same_pair_on_original': statistics(values[group, 0, original_slot], values[group, 1, original_slot], truth[small], truth[big]),
                      'perturbed': statistics(values[group, 0, a], values[group, 1, b], truth[small], truth[big])}
                for key, values in prediction.items()}}
        comparison[case] = {'zoom_for_small_and_large': (first, second), **cases}
    return comparison


def leave_pair_out(rows, raw, visible, category):
    _, ids = np.unique(category, return_inverse=True)
    classes = np.column_stack((np.eye(ids.max() + 1)[ids], [row['view'] == 'top' for row in rows]))
    expected = np.asarray([[float(row['volume_ml']), float(row['mass_g'])] for row in rows])
    x = np.stack([measure(row)[0] for row in rows])
    estimates = {}
    for held in raw:
        fit = np.setdiff1d(np.arange(len(rows)), held)
        if set(category[held]) - set(category[fit]):
            raise ValueError('A measured category pair requires another specimen as fit reference.')
        forecasts = evaluated_rows(fit, held, x, expected, category, classes, visible['coin_visible'], visible['ellipse_detected'])
        for key, values in forecasts.items():
            estimates.setdefault(key, []).append(values[..., 0])
    return {key: np.stack(values) for key, values in estimates.items()}


def run():
    rows, folds, truth, visible, prediction, ledger = load_inputs()
    category = np.array([row['food_class'] for row in rows])
    orientation = np.array([row['view'] for row in rows])
    both = np.array([(small, large) if truth[small] <= truth[large] else (large, small)
                     for small, large in combinations(range(len(rows)), 2)
                     if category[small] == category[large] and orientation[small] == orientation[large]
                     and max(truth[small], truth[large]) >= 1.25 * min(truth[small], truth[large])])
    raw = both[folds[both[:, 0]] == folds[both[:, 1]]]
    comparison = compare(raw, visible, {key: value[raw] for key, value in prediction.items()}, truth, category)
    additional = compare(both, visible, leave_pair_out(rows, both, visible, category), truth, category)
    atomic_json(OUTPUT / 'different-portions.json', {'prediction_ledger_sha256': sha256(ledger),
                'source_sha256': sha256(Path(__file__)), 'history_test_evaluations': 0,
                'pair_control': 'same food class, author capture view and held fold; true size ratio at least 1.25×',
                'pairs': [[rows[a]['specimen_id'], rows[b]['specimen_id']] for a, b in raw], 'comparisons': comparison,
                'leave_pair_out': {'design': 'Exploratory after the shared-fold check had only eight pairs. Both specimens are '
                                 'excluded from each fit, arms share all evaluation pairs, no newly tuned model settings.',
                                 'pairs': [[rows[a]['specimen_id'], rows[b]['specimen_id']] for a, b in both], 'comparisons': additional}})
    for design, results in [('common_fold', comparison), ('leave_pair_out', additional)]:
        for label, scores in results.items():
            print(design, label, {k: (v['pairs'], {m: round(s['perturbed']['ordering_pct'], 1) for m, s in v['results'].items()})
                  for k, v in scores.items() if isinstance(v, dict)}, flush=True)


if __name__ == '__main__':
    run()
