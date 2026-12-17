"""Test whether distilled native dimensions yield a safe Phase 6 correction."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_paper_scale as trial
from . import metafood3d_v2_paper_scale_ratios as ratios
from . import metafood3d_v2_phase6_tail as phase6
from . import metafood3d_v2_phase6_tail_guard as guard
from . import metafood3d_v2_phase6_tail_portion_gate as volume_gate
from . import metafood3d_v2_phase7_gate as groups
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-deep-scale-transfer-v1')
RATIO_OUTPUT = Path('research/portionnet/portionnet-deep-scale-ratio-transfer-v1')
REFERENCE = volume_gate.OUTPUT / 'volume-only-predictions.csv'
FRACTIONS = (.0625, .125, .25, .5)
GATES = (None, .65, .8)
REFERENCES = ('rgb-only', 'shape-only', 'shape-shuffled-scale')


def base_oof(data):
    anchor, slots, _ = phase6.incumbent.updated_reference(data)
    rows = np.arange(len(data.train))[:, None]
    anchor = anchor[rows, slots].copy()
    phase6_lock = read_json(volume_gate.OUTPUT / 'training-lock.json')
    package_path = phase6.OUTPUT / 'training-oof.npz'
    written = read_json(volume_gate.OUTPUT / 'results.json')
    if (phase6_lock['upstream_oof_sha256'] != sha256(package_path)
            or written['variants']['volume-only']['ledger_sha256'] != sha256(REFERENCE)):
        raise ValueError('The Phase 6 scored incumbent does not match its locked training result.')
    choice = phase6_lock['volume_choice']
    with np.load(package_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        np.testing.assert_array_equal(archive['slots'], slots)
        residual = guard.shifts(anchor, archive[choice['model']])[choice['arm']][..., 0]
    return phase6.apply(anchor[..., 0], residual, choice['strength']), slots


def proposal(reference, improved, direction, active):
    residual = (np.log1p(improved) - np.log1p(reference)).clip(-.45, .45)
    if direction == 'upward':
        residual = residual.clip(0.)
    return residual * active


def run(study):
    data = Development.load(PREPARED)
    baseline, slots = base_oof(data)
    record_path = trial.OUTPUT / 'training-lock.json'
    results_path = trial.OUTPUT / 'results.json'
    oof_path = trial.OUTPUT / 'training-oof.npz'
    dev_path = trial.OUTPUT / 'fixed-development.npz'
    signed, scored = read_json(record_path), read_json(results_path)
    if (signed['oof_sha256'] != sha256(oof_path) or signed['dataset'] != data.fingerprint
            or scored['training_lock_sha256'] != sha256(record_path)
            or scored['prediction_archive_sha256'] != sha256(dev_path)):
        raise ValueError('The paired scale experiment prediction archives changed.')
    pick = np.arange(len(data.train))[:, None], slots, 0
    with np.load(oof_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['fit_dataset_ids'], data.train)
        estimates = {arm: archive[f'original-{arm}'][pick] for arm in ('shape-native', *REFERENCES)}
    relations = [('shape-native', name) for name in REFERENCES]
    receipts = {'inputs_oof_sha256': sha256(oof_path)}
    output = OUTPUT
    if study == 'ratio':
        ratio_lock = ratios.OUTPUT / 'training-lock.json'
        ratio_archive = ratios.OUTPUT / 'training-oof.npz'
        ratio_receipt = read_json(ratio_lock)
        ratio_results = read_json(ratios.OUTPUT / 'results.json')
        if (ratio_receipt['prior_lock_sha256'] != sha256(record_path) or ratio_receipt['oof_sha256'] != sha256(ratio_archive)
                or ratio_results['lock_sha256'] != sha256(ratio_lock)):
            raise ValueError('The ratio study must share the locked training scale baseline.')
        with np.load(ratio_archive, allow_pickle=False) as archive:
            for arm in ratios.ARMS:
                estimates[arm] = archive[f'{arm}-original'][pick]
        relations = [(arm, 'shape-native') for arm in ratios.ARMS]
        receipts['ratio_oof_sha256'] = sha256(ratio_archive)
        output = RATIO_OUTPUT
    folds = data.folds(trial.SEEDS[0])
    within = np.zeros(len(data.train), dtype=bool)
    tail = np.zeros(len(data.train), dtype=bool)
    fold_indices = []
    gates = {q: np.ones_like(baseline, dtype=bool) for q in GATES}
    for fit, held in folds:
        h = np.searchsorted(data.train, held)
        fold_indices.append(h)
        tail[h], within[h] = groups.split_masks(data, fit, held)
        for q in (x for x in GATES if x is not None):
            gates[q][h] = baseline[h] >= np.quantile(data.targets[fit, 0], q)
    rows = []
    physical = data.targets[data.train, 0, None]
    for candidate, arm in relations:
        for direction in ('both', 'upward'):
            for q, gate in gates.items():
                delta = proposal(estimates[arm], estimates[candidate], direction, gate)
                for strength in FRACTIONS:
                    predicted = phase6.apply(baseline, delta, strength)
                    stats = groups.trial_metrics(predicted, baseline, physical, tail, within, fold_indices)
                    eligible = (stats['fold_wins'] >= 4 and stats['mae_change_ml'] < 0.
                                and stats['upper_mae_change_ml'] < 0. and stats['within_mae_change_ml'] <= 0.
                                and stats['mape_change_pp'] <= 0.)
                    rows.append({'scale_design': candidate, 'scale_control': arm, 'direction': direction, 'gate_quantile': q,
                                 'strength': strength, 'eligible': eligible, **stats})
    ranked = sorted(rows, key=lambda row: (row['mae_change_ml'], row['upper_mae_change_ml']))
    choice = next((row for row in ranked if row['eligible']), None)
    technical = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'baseline_sha256': sha256(REFERENCE),
                 **receipts, 'train_images': int(baseline.size), 'fit_tail_objects': int(tail.sum()),
                 'fit_within_range_objects': int(within.sum()), 'candidate_count': len(rows), 'training_choice': choice,
                 'candidates': ranked, 'test_evaluations': 0}
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'training-lock.json'
    atomic_json(lock, technical)
    reference = open_ledger(REFERENCE, data)
    result = reference.copy()
    if choice:
        q = choice['gate_quantile']
        anchor = reference[..., 0]
        active = np.ones_like(anchor, dtype=bool) if q is None else anchor >= np.quantile(data.targets[data.train, 0], q)
        with np.load(dev_path, allow_pickle=False) as dev:
            np.testing.assert_array_equal(dev['development_ids'], data.val)
            start = dev[choice['scale_control']][:, 0, ..., 0].mean(0)
            if study == 'native':
                scaled = dev['shape-native'][:, 0, ..., 0].mean(0)
        if study == 'ratio':
            artifact = ratios.OUTPUT / f"{choice['scale_design']}.csv"
            if ratio_results['variants'][choice['scale_design']]['ledger_sha256'] != sha256(artifact):
                raise ValueError('The ratio candidate development predictions changed.')
            scaled = open_ledger(artifact, data)[..., 0]
        delta = proposal(start, scaled, choice['direction'], active)
        result[..., 0] = phase6.apply(anchor, delta, choice['strength'])
    ledger = output / 'predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    atomic_json(output / 'results.json', {'training_lock_sha256': sha256(lock), 'prediction_sha256': sha256(ledger),
                                        'choice': choice, 'observed_development': metrics(data, result, data.val),
                                        'paired_vs_phase6': paired(data, reference, result),
                                        'changed_images': int((result[..., 0] != reference[..., 0]).sum()),
                                        'new_test_evaluations': 0})
    print('Training selected:', choice, 'Development:', metrics(data, result, data.val), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=('native', 'ratio'), default='native')
    run(parser.parse_args().study)
