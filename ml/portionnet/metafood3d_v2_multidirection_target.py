"""Lock multi-view directions and fusion on training specimens, then replay development."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from . import metafood3d_v2_paper_scale_transfer as phase6
from . import metafood3d_v2_phase11_multiview as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_selective_view_next import ranges
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-multidirection-target-v1')
CONTROLS = {
    'adjacent-two': (0, 1), 'opposite-two': (0, 10),
    'adjacent-three': (0, 1, 2), 'phase11-three': (0, 7, 13),
    'adjacent-four': (0, 1, 2, 3), 'quarter-circle-four': (0, 5, 10, 15),
    'regular-five': (0, 4, 8, 12, 16), 'all-twenty': tuple(range(VIEWS)),
}
FUSIONS = ('arithmetic', 'geometric', 'soft-low', 'soft-high', 'reliability')
TARGET_PCT = 25.


def arranged(panel, offsets):
    indices = (np.arange(VIEWS)[:, None] + offsets) % VIEWS
    return panel[:, indices]


def fuse(panel, offsets, method, risk):
    offsets = tuple(dict.fromkeys(offset % VIEWS for offset in offsets))
    values = arranged(panel, offsets)
    center = values.mean(axis=2)
    if method == 'arithmetic' or len(offsets) == 1:
        return center
    if method == 'geometric':
        return np.expm1(np.log1p(values).mean(axis=2))
    if method == 'soft-low':
        return .75 * center + .25 * values.min(axis=2)
    if method == 'soft-high':
        return .75 * center + .25 * values.max(axis=2)
    reliability = arranged(risk, offsets)
    weights = np.exp((reliability.mean(axis=2, keepdims=True) - reliability).clip(-.5, .5))
    return (weights * values).sum(axis=2) / weights.sum(axis=2)


def shifts(offsets, magnitude):
    for sign in (-1, 1):
        yield f'all-{sign * magnitude:+}', (0, *(x + sign * magnitude for x in offsets[1:]))
        for i in range(1, len(offsets)):
            shifted = list(offsets)
            shifted[i] += sign * magnitude
            yield f'view-{i + 1}-{sign * magnitude:+}', tuple(shifted)


def directions(count):
    gap = 2 if count == 2 else 3
    for rest in combinations(range(gap, VIEWS - gap + 1), count - 1):
        offsets = (0, *rest)
        if min(np.diff(offsets)) >= gap:
            yield offsets


def references(data):
    prior.verify_order(data)
    panel, slots, reference_hash = prior.train_reference(data)
    exact_volume, exact_slots = phase6.base_oof(data)
    np.testing.assert_array_equal(slots, exact_slots)
    panel[np.arange(len(slots))[:, None], slots, 0] = exact_volume
    outline, shape_hash = prior.clean_features(data)
    x = prior.design(panel, outline[data.train])
    y = data.targets[data.train].astype(np.float64)
    train_risk = np.full_like(panel, np.nan)
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    for fit, held in data.folds(7):
        fit, held = np.searchsorted(data.train, fit), np.searchsorted(data.train, held)
        train_risk[held] = prior.risk_scores(x[held], prior.risk_model(x[fit], panel[fit], y[fit]))
    if not np.isfinite(train_risk).all():
        raise ValueError('The grouped risk predictions are incomplete.')
    signed = {
        'dataset_fingerprint': data.fingerprint, 'source_sha256': sha256(__file__),
        'reference_ledger_sha256': sha256(phase6.REFERENCE), 'reference_oof_sha256': reference_hash,
        'foreground_sha256': shape_hash, 'train_objects': len(y), 'exact_training_views': int(slots.size),
        'supplemental_training_views_are_phase6_proxies': True, 'historical_test_evaluations': 0,
    }
    return panel, slots, outline, x, y, train_risk, folds, signed


def screen(panel, slots, truth, risk, folds):
    scale = truth.mean(axis=0)
    index = np.arange(len(slots))[:, None], slots
    start = (np.abs(panel[index] - truth[:, None]) / scale).mean(axis=-1) * 100.
    trials = []
    for count in (2, 3, 4, 5):
        for offsets in directions(count):
            for method in FUSIONS:
                error = (np.abs(fuse(panel, offsets, method, risk)[index] - truth[:, None]) / scale).mean(-1) * 100.
                delta = error - start
                trials.append({
                    'offsets': offsets, 'fusion': method, 'clean_score_pct': float(error.mean()),
                    'clean_fold_changes_pp': [float(delta[fold].mean()) for fold in folds],
                })
    selection = {}
    # Stress-test the best clean candidates of every fusion family on the exact first-view slots.
    for count in (2, 3, 4, 5):
        family = [row for row in trials if len(row['offsets']) == count]
        shortlist = [row for method in FUSIONS for row in sorted(
            (entry for entry in family if entry['fusion'] == method), key=lambda entry: entry['clean_score_pct'])[:10]]
        for row in shortlist:
            offset, method = row['offsets'], row['fusion']
            stress = [
                float((np.abs(fuse(panel, moved, method, risk)[index] - truth[:, None]) / scale).mean() * 100.)
                for _, moved in shifts(offset, 2)
            ]
            row.update({'stress_max_pct': max(stress), 'stress_mean_pct': float(np.mean(stress)),
                        'selection_pct': (row['clean_score_pct'] + max(stress)) / 2.})
        selection[str(count)] = {
            'clean': min(shortlist, key=lambda row: row['clean_score_pct']),
            'pose_robust': min(shortlist, key=lambda row: row['selection_pct']),
        }
    return selection, trials


def breakdown(data, prediction, single, previous_three):
    y = data.targets[data.val].astype(np.float64)
    scale = data.targets[data.train].astype(np.float64).mean(axis=0)
    error = np.abs(prediction - y[:, None])
    single_error = np.abs(single - y[:, None])
    scores = (error / scale).mean(axis=-1) * 100.
    start_scores = (single_error / scale).mean(axis=-1) * 100.
    above, inside = ranges(data, data.train, data.val)
    delta = scores.mean(axis=1) - start_scores.mean(axis=1)
    dev_angle = scores.mean(axis=0)
    draw = np.random.default_rng(7).integers(0, len(y), size=(10000, len(y)))
    interval = np.quantile(scores.mean(axis=1)[draw].mean(axis=1), [.025, .975])
    report = metrics(data, prediction, data.val)
    report.update({
        'composite_pct': float(scores.mean()), 'absolute_object_bootstrap_ci95_pct': interval.tolist(),
        'paired_vs_single': paired(data, single, prediction), 'paired_vs_previous_three': paired(data, previous_three, prediction),
        'changed_objects': {'better': int((delta < -1.e-9).sum()), 'worse': int((delta > 1.e-9).sum())},
        'starting_slot_pct': dev_angle.tolist(), 'starting_slots_below_25': int(np.sum(dev_angle < TARGET_PCT)),
        'object_error_p90_pct': float(np.quantile(scores.mean(axis=1), .9)),
        'above_train_class_max': [{'count': int(above[:, i].sum()), 'mae': float(error[above[:, i], :, i].mean()),
                                   'single_mae': float(single_error[above[:, i], :, i].mean())} for i in range(2)],
        'within_class_train_range': [{'count': int(inside[:, i].sum()), 'mae': float(error[inside[:, i], :, i].mean()),
                                      'single_mae': float(single_error[inside[:, i], :, i].mean())} for i in range(2)],
    })
    return report


def stress_details(data, base, risk, offsets, method):
    y = data.targets[data.val, None].astype(np.float64)
    scale = data.targets[data.train].astype(np.float64).mean(axis=0)
    def errors(estimate):
        return (np.abs(estimate - y) / scale).mean(-1) * 100.

    movement, missing, movement_cohorts = {}, {}, {}
    for radius in (1, 2, 3):
        scenarios = {label: errors(fuse(base, moved, method, risk)) for label, moved in shifts(offsets, radius)}
        movement[str(radius)] = {label: float(values.mean()) for label, values in scenarios.items()}
        movement_cohorts[str(radius)] = {label: float(values.mean(0).max()) for label, values in scenarios.items()}
    for i in range(1, len(offsets)):
        remaining = offsets[:i] + offsets[i + 1:]
        missing[str(i + 1)] = float(errors(fuse(base, remaining, method, risk)).mean())
    joint_scores = [
        float(errors(fuse(base, moved[:i] + moved[i + 1:], method, risk)).mean())
        for _, moved in shifts(offsets, 2) for i in range(1, len(offsets))
    ]
    return {'shifted_view_scores_pct': movement, 'worst_starting_slot_by_shift_pct': movement_cohorts,
            'one_missing_additional_view_pct': missing, 'worst_two_slot_shift_and_one_missing_pct': max(joint_scores)}


def record_capture_plan(path, data, cases):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('replay', 'object_id', 'first_rgb', 'second_rgb', 'third_rgb', 'fourth_rgb', 'fifth_rgb'))
        for name, offsets in cases.items():
            for i in data.val:
                item = data.objects[i]
                for first in range(VIEWS):
                    views = [item['views'][(first + offset) % VIEWS] for offset in offsets]
                    if len(set(views)) != len(offsets):
                        raise ValueError('A capture plan reuses a photograph.')
                    writer.writerow((name, item['object_id'], *views, *([''] * (5 - len(views)))))


def run(stage):
    data = Development.load(PREPARED)
    panel, slots, outline, x, truth, risk, folds, signing = references(data)
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        selections, trials = screen(panel, slots, truth, risk, folds)
        atomic_json(lock_path, {**signing, 'selected': selections, 'trials': trials, 'development_evaluations': 0})
        print({count: {kind: (row['offsets'], row['fusion'], round(row['selection_pct'], 4))
                        for kind, row in choices.items()} for count, choices in selections.items()}, flush=True)
        return

    signed = read_json(lock_path)
    if any(signed[key] != value for key, value in signing.items()):
        raise ValueError('The locked experiment inputs changed.')
    base = open_ledger(phase6.REFERENCE, data)
    dev_risk = prior.risk_scores(prior.design(base, outline[data.val]), prior.risk_model(x, panel, truth))
    previous_three = fuse(base, CONTROLS['phase11-three'], 'arithmetic', dev_risk)
    controls = {'phase6-single': breakdown(data, base, base, previous_three)}
    for name, offsets in CONTROLS.items():
        pred = fuse(base, offsets, 'arithmetic', dev_risk)
        controls[name] = breakdown(data, pred, base, previous_three)
    locked = {}
    capture_cases = {}
    for count, cases in signed['selected'].items():
        for kind, row in cases.items():
            label = f'{count}-{kind}'
            offsets, method = tuple(row['offsets']), row['fusion']
            pred = fuse(base, offsets, method, dev_risk)
            path = OUTPUT / f'predictions-{label}.csv'
            save_predictions(path, data, pred, data.val)
            np.testing.assert_array_equal(open_ledger(path, data), pred)
            locked[label] = {'offsets': offsets, 'fusion': method, **breakdown(data, pred, base, previous_three),
                             **stress_details(data, base, dev_risk, offsets, method), 'ledger_sha256': sha256(path)}
            capture_cases[label] = offsets
    record_capture_plan(OUTPUT / 'capture-plan.csv', data, capture_cases)
    results = {'dataset_fingerprint': data.fingerprint, 'target_pct': TARGET_PCT, 'training_lock_sha256': sha256(lock_path),
               'development_evaluations': 1, 'historical_test_evaluations': 0, 'controls': controls, 'locked': locked}
    atomic_json(OUTPUT / 'results.json', results)
    print({key: round(row['composite_pct'], 4) for key, row in {**controls, **locked}.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
