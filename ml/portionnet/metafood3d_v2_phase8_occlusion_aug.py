"""Teach equal-pixel halves their original object amounts and test held single-photo robustness."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase8_occlusion as cut
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-occlusion-augmentation-v1')
WEIGHTS = (.05, .125, .25, .5, 1.)
CONDITIONS = ('full', *cut.FORMS[:2])


def combine(banks, axis):
    return {key: np.concatenate([bank[key] for bank in banks], axis=axis) for key in banks[0]}


def select_rows(bank, rows):
    return {key: matrix[rows] for key, matrix in bank.items()}


def fit_comparison(known, unknown, truth, strengths):
    objects = len(truth)
    # Repeat object-level labels for the two visible halves, with each half assigning
    # the entire object quantity. Each instance prototype pools that state only.
    training = combine(known, axis=0)
    held = combine(unknown, axis=0)
    left, right = cut.surface.visual_kernel([training['rgb']] * 3, [held['rgb']] * 3)
    for key, weight in (('outline', .4), ('depth', .3)):
        a, b = cut.kernels.numeric_kernel(training[key], held[key])
        left = left + weight * a
        right = right + weight * b
    train_log = np.log1p(np.tile(truth.astype(np.float64), (3, 1)))
    center = train_log.mean(0)
    predictions = {'baseline': np.stack([cut.fit_predict(known[0], eval_bank, truth, .3) for eval_bank in unknown])}
    for strength in strengths:
        gram = left.astype(np.float64, copy=True)
        gram.flat[::len(gram) + 1] += cut.uni.common.PENALTY * np.repeat([1., 1. / strength, 1. / strength], objects)
        coefficient = np.linalg.solve(gram, train_log - center)
        estimate = np.expm1((right @ coefficient + center).clip(0., 9.3))
        predictions[str(strength)] = estimate.reshape(3, *unknown[0]['rgb'].shape[:2], 2)
    return predictions


def group_errors(predictions, truth, scale):
    error = np.abs(predictions - truth[None, :, None])
    return (error / scale).mean((2, 3)), error.mean((1, 2))


def lock_choices(data, training, features_hash, controls):
    train_truth = data.targets[data.train].astype(np.float64)
    known_predictions = {key: np.full((3, *training[0]['rgb'].shape[:2], 2), np.nan)
                         for key in ('baseline', *map(str, WEIGHTS))}
    held_idx = []
    for i, (fit, held) in enumerate(data.folds(7), 1):
        if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all() or not np.isin(held, data.train).all():
            raise ValueError('Every held RGB must come from an unseen object.')
        fi, hi = (np.searchsorted(data.train, x) for x in (fit, held))
        held_idx.append(hi)
        banks = ([select_rows(x, idx) for x in training] for idx in (fi, hi))
        estimates = fit_comparison(*banks, train_truth[fi], WEIGHTS)
        for key, prediction in estimates.items():
            known_predictions[key][:, hi] = prediction
        print(f'Augmented half-mask object fold {i}/5.', flush=True)
    if not all(np.isfinite(v).all() for v in known_predictions.values()):
        raise ValueError('Original train-fold predictions are incomplete.')
    scales = train_truth.mean(0)
    metrics = {key: group_errors(guess, train_truth, scales) for key, guess in known_predictions.items()}
    ref = metrics['baseline'][0]
    options = []
    for w in WEIGHTS:
        per_object, endpoint_mae = metrics[str(w)]
        difference = (per_object - ref) * 100
        clean = float(difference[0].mean())
        half = float(difference[1:].mean())
        fold_change = [float(difference[1:, rows].mean()) for rows in held_idx]
        options.append({'weight': w, 'clean_delta_pp': clean, 'half_delta_pp': half, 'half_fold_delta_pp': fold_change,
                        'mae_by_condition_ml_kcal': endpoint_mae.tolist(),
                        'passes': clean <= 0. and sum(x < 0. for x in fold_change) >= 4 and half < 0.})
    best = min(options, key=lambda x: x['half_delta_pp'])
    selected = min((x for x in options if x['passes']), key=lambda x: x['half_delta_pp'], default=None)
    archive = OUTPUT / 'training-oof.npz'
    np.savez_compressed(archive, train=data.train, **known_predictions)
    atomic_json(OUTPUT / 'training-lock.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                'training_oof_sha256': sha256(archive), 'train_cut_features_sha256': features_hash,
                'controls': controls, 'fold_held_indices': [x.tolist() for x in held_idx],
                'grouped_training_original_mae_ml_kcal': metrics['baseline'][1].tolist(),
                'chosen': selected, 'best_half_only': best, 'options': options, 'development_evaluations': 0,
                'criterion': '4+ improved half-image folds and pooled clean-image MAE not worse', 'test_evaluations': 0})
    print(f'Chosen by grouped training: {selected}. Best half-only: {best}.', flush=True)


def paired_change(after, before, truth, scale):
    errors = np.abs(after - truth[None, :, None]) - np.abs(before - truth[None, :, None])
    deltas = errors.mean(2).transpose(1, 0, 2)
    tail = np.column_stack([(deltas[:, k] / scale).mean(-1) * 100 for k in range(3)])
    draw = np.random.default_rng(7).integers(len(truth), size=(4000, len(truth)))
    return {'condition': list(CONDITIONS), 'delta_ml_kcal': deltas.mean(0).tolist(), 'delta_pp': tail.mean(0).tolist(),
            'delta_pp_ci95': np.quantile(tail[draw].mean(1), (.025, .975), axis=0).T.tolist()}


def evaluate(data, train_bank, full_dev, frames_hash, controls):
    file = OUTPUT / 'training-lock.json'
    lock = read_json(file)
    if (lock['train_cut_features_sha256'] != frames_hash or lock['source_sha256'] != sha256(__file__)
            or lock['training_oof_sha256'] != sha256(OUTPUT / 'training-oof.npz') or lock['controls'] != controls
            or lock['dataset'] != data.fingerprint or lock['development_evaluations'] != 0):
        raise ValueError('The original training lock changed.')
    probe, _, stamp = cut.read_transformed(data, 'development', data.view_indices[data.val], cut.FORMS)
    chosen = lock['chosen'] or lock['best_half_only']
    train_truth, test_truth = (data.targets[split].astype(np.float64) for split in (data.train, data.val))
    prediction = fit_comparison(train_bank, [full_dev, *probe[:2]], train_truth, [chosen['weight']])
    new = prediction[str(chosen['weight'])]
    ref = prediction['baseline']
    scale = train_truth.mean(0)
    baseline_scores, baseline_mae = group_errors(ref, test_truth, scale)
    new_scores, new_mae = group_errors(new, test_truth, scale)
    ledger = []
    for case, series in (('original-fit', ref), ('half-aug-fit', new)):
        for no, form in enumerate(CONDITIONS):
            for i, obj in enumerate(data.val):
                for j, view in enumerate(data.objects[obj]['views']):
                    volume, energy = series[no, i, j]
                    ledger.append({'regression': case, 'condition': form, 'object_id': data.objects[obj]['object_id'],
                                   'rgb_member': view, 'volume_ml': float(volume), 'energy_kcal': float(energy),
                                   'truth_ml': float(test_truth[i, 0]), 'truth_kcal': float(test_truth[i, 1])})
    path = OUTPUT / 'paired-predictions.csv'
    save_csv(path, ledger)
    baseline_consistency = np.abs(ref[1:] - ref[0]).mean((1, 2))
    new_consistency = np.abs(new[1:] - new[0]).mean((1, 2))
    result = {'dataset': data.fingerprint, 'chosen': chosen, 'uses_fallback_best_half_only': lock['chosen'] is None,
              'original_fit': {'condition': list(CONDITIONS), 'mae_ml_kcal': baseline_mae.tolist(),
                               'composite_pct': (baseline_scores.mean(1) * 100).tolist(),
                               'absolute_half_to_full_drift_ml_kcal': baseline_consistency.tolist()},
              'augmented_fit': {'condition': list(CONDITIONS), 'mae_ml_kcal': new_mae.tolist(),
                                'composite_pct': (new_scores.mean(1) * 100).tolist(),
                                'absolute_half_to_full_drift_ml_kcal': new_consistency.tolist()},
              'paired_augmented_minus_original_fit': paired_change(new, ref, test_truth, scale),
              'train_lock_sha256': sha256(file), 'development_cut_features_sha256': stamp['archive_sha256'],
              'predictions_per_condition': len(data.val) * VIEWS, 'development_evaluations': 1, 'test_evaluations': 0,
              'images_per_prediction': 1, 'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', result)
    print(result['original_fit'], result['augmented_fit'], flush=True)


def run(stage):
    data = Development.load(cut.uni.common.PREPARED)
    train, dev, frames, controls = cut.full_banks(data)
    halves, _, sign = cut.read_transformed(data, 'training', frames, cut.FORMS[:2])
    banks = [train, *halves]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if stage == 'train':
        if (OUTPUT / 'training-lock.json').exists():
            raise FileExistsError(OUTPUT / 'training-lock.json')
        lock_choices(data, banks, sign['archive_sha256'], controls)
    else:
        if (OUTPUT / 'results.json').exists():
            raise FileExistsError(OUTPUT / 'results.json')
        evaluate(data, banks, dev, sign['archive_sha256'], controls)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train', 'evaluate'))
    run(cli.parse_args().stage)
