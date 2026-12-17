"""Independently verify Phase 9 matched occlusion ledgers and compare the two loss terms."""

import argparse
import csv

import numpy as np

from . import metafood3d_v2_phase9_occlusion_consistency as experiment
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development, VIEWS


def run_verify(data):
    lock_path = experiment.OUTPUT / 'training-lock.json'
    saved = read_json(experiment.OUTPUT / 'results.json')
    lock = read_json(lock_path)
    ledger = experiment.OUTPUT / 'paired-predictions.csv'
    if (saved['ledger_sha256'] != sha256(ledger) or saved['locked_training_sha256'] != sha256(lock_path)
            or lock['training_oof_sha256'] != sha256(experiment.OUTPUT / 'training-oof.npz')
            or lock['source_sha256'] != sha256(experiment.__file__) or lock['dataset'] != data.fingerprint
            or lock['development_evaluations'] != 0 or saved['test_evaluations'] != 0):
        raise ValueError('The original experiment or its locked training data changed.')
    expected = {(data.objects[obj]['object_id'], name): (i, j)
                for i, obj in enumerate(data.val) for j, name in enumerate(data.objects[obj]['views'])}
    if (len(data.train), len(data.val), len(expected)) != (456, 51, 1020):
        raise ValueError('The original cohort changed.')
    modes = experiment.aug.CONDITIONS
    truth = data.targets[data.val, None].astype(np.float64)
    outputs = {label: np.full((len(modes), len(data.val), VIEWS, 2), np.nan) for label in saved['tested_methods']}
    with ledger.open(encoding='utf-8', newline='') as stream:
        for item in csv.DictReader(stream):
            key = item['object_id'], item['rgb_member']
            i, j = expected[key]
            row = outputs[item['method']][modes.index(item['condition']), i, j]
            if np.isfinite(row).any():
                raise ValueError(f'Duplicate original RGB row: {key}.')
            np.testing.assert_array_equal([float(item['truth_ml']), float(item['truth_kcal'])], truth[i, 0])
            row[:] = [float(item['volume_ml']), float(item['energy_kcal'])]
    if not all(np.isfinite(values).all() and (values >= 0.).all() for values in outputs.values()):
        raise ValueError('Some paired rows are missing or contain invalid model outputs.')
    cohort_scale = data.targets[data.train].astype(np.float64).mean(0)
    verified = {}
    for name, values in outputs.items():
        mae = np.abs(values - truth[None]).mean((1, 2))
        score = (mae / cohort_scale).mean(1) * 100
        np.testing.assert_allclose(mae, saved['tested_methods'][name]['mae_ml_kcal'], rtol=0., atol=1e-8)
        np.testing.assert_allclose(score, saved['tested_methods'][name]['score_pct'], rtol=0., atol=1e-8)
        verified[name] = {'ml_kcal': mae.tolist(), 'score_pct': score.tolist()}
    reference = outputs[experiment.model_name(experiment.BASE)]
    prior = experiment.aug.OUTPUT / 'paired-predictions.csv'
    if read_json(experiment.aug.OUTPUT / 'results.json')['ledger_sha256'] != sha256(prior):
        raise ValueError('The Phase 8 augmentation ledger changed.')
    count_match = 0
    with prior.open(encoding='utf-8', newline='') as stream:
        for item in csv.DictReader(stream):
            if item['regression'] != 'half-aug-fit':
                continue
            i, j = expected[item['object_id'], item['rgb_member']]
            pos = modes.index(item['condition'])
            np.testing.assert_allclose(reference[pos, i, j], [float(item['volume_ml']), float(item['energy_kcal'])], rtol=0., atol=1e-8)
            count_match += 1
    if count_match != len(modes) * len(expected):
        raise ValueError('Phase 8 and Phase 9 baseline comparison is missing original RGB recordings.')
    atomic_json(experiment.OUTPUT / 'verification.json', {'dataset': data.fingerprint, 'verified_rows': count_match * len(outputs),
                'phase8_control_matches': count_match, 'verified_scores': verified, 'test_evaluations': 0})
    print(f'{count_match * len(outputs)} predictions verified, including {count_match} predictions from the Phase 8 augmentation control.', flush=True)


def run_ablation(data):
    predecessor = read_json(experiment.OUTPUT / 'results.json')
    path = experiment.OUTPUT / 'training-lock.json'
    lock = read_json(path)
    full_train, full_dev, frames, sources = experiment.aug.cut.full_banks(data)
    halves, _, train_stamp = experiment.aug.cut.read_transformed(data, 'training', frames, experiment.aug.cut.FORMS[:2])
    transformed, _, dev_stamp = experiment.aug.cut.read_transformed(data, 'development', data.view_indices[data.val], experiment.aug.cut.FORMS)
    if (predecessor['locked_training_sha256'] != sha256(path) or lock['train_cut_features_sha256'] != train_stamp['archive_sha256']
            or predecessor['cut_features_dev_sha256'] != dev_stamp['archive_sha256'] or lock['original_features'] != sources
            or lock['source_sha256'] != sha256(experiment.__file__)):
        raise ValueError('The feature sources do not match the locked same-picture loss experiment.')
    gamma, power, ridge = lock['selected']['configuration']
    configs = (experiment.BASE, (gamma, 0., ridge), (0., power, ridge), (gamma, power, ridge))
    labels, truth = (data.targets[split].astype(np.float64) for split in (data.train, data.val))
    arms = {'intact-and-cut': [full_dev, *transformed[:2]],
            'reframed-only': [transformed[4], transformed[2], transformed[3]]}
    variants = ('baseline', 'pair-loss', 'amount-weight', 'joint')
    result, ledger = {}, []
    for condition, banks in arms.items():
        predictions = experiment.fit_forecast([full_train, *halves], banks, labels, configs)
        base = predictions[experiment.model_name(experiment.BASE)]
        result[condition] = {}
        for arm, config in zip(variants, configs, strict=True):
            estimates = predictions[experiment.model_name(config)]
            stats = experiment.errors(estimates, truth, labels.mean(0))
            result[condition][arm] = {'configuration': list(config), **stats,
                                      'paired_difference_vs_phase8': experiment.aug.paired_change(estimates, base, truth, labels.mean(0))}
            if condition == 'intact-and-cut' and arm in ('baseline', 'joint'):
                prior = predecessor['tested_methods'][experiment.model_name(config)]
                np.testing.assert_allclose(prior['mae_ml_kcal'], stats['mae_ml_kcal'], rtol=0, atol=1e-8)
            for i, obj in enumerate(data.val):
                for j, image in enumerate(data.objects[obj]['views']):
                    for form, (volume, energy) in zip(experiment.aug.CONDITIONS, estimates[:, i, j], strict=True):
                        ledger.append({'arm': arm, 'input_crop': condition, 'input_case': form,
                                       'object_id': data.objects[obj]['object_id'], 'rgb_member': image,
                                       'volume_ml': float(volume), 'energy_kcal': float(energy)})
    filename = experiment.OUTPUT / 'ablation-predictions.csv'
    save_csv(filename, ledger)
    atomic_json(experiment.OUTPUT / 'ablation.json', {'training_lock_sha256': sha256(path), 'dataset': data.fingerprint,
                'ledger_sha256': sha256(filename), 'condition_order': list(experiment.aug.CONDITIONS),
                'predictions_per_condition_per_arm': len(data.val) * VIEWS, 'weights_ablated_from_training_choice': True,
                'results': result, 'test_evaluations': 0})
    print({k: {name: row['score_pct'] for name, row in arms.items()} for k, arms in result.items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('verify', 'ablation'))
    data = Development.load(experiment.aug.cut.uni.common.PREPARED)
    (run_verify if cli.parse_args().stage == 'verify' else run_ablation)(data)
