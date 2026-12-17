"""Calibrate single-RGB prediction intervals and a manual-review rule from grouped OOF errors."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_seed7_prediction_consistency import ANCHOR, strongest
from .metafood3d_v2_seed7_strong_geometry_gate import matched_rgb
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-phase3-uncertainty-v1')
OUTLINE = Path('research/portionnet/metafood3d-v2-under30-v1/foreground.npz')
SEED = 7
INTERVAL_LEVEL = .90
REVIEW_BUDGETS = (.10, .20, .35, .50)
PRIMARY_REVIEW_BUDGET = .20
PENALTY = .1
FEATURES = ['log_volume_prediction', 'log_energy_prediction', 'crop_full_log_volume_gap',
            'crop_full_log_energy_gap', 'log_foreground_area', 'log_foreground_height',
            'log_foreground_width', 'log_foreground_fill']


def feature_rows(ids, slots, forecast, rgb, outline):
    crop, full = (arm[ids[:, None], slots] for arm in rgb)
    gap = np.abs(np.log1p(crop) - np.log1p(full))
    rows = np.concatenate((np.log1p(forecast), gap, outline[ids[:, None], slots, :4]), axis=-1)
    if rows.shape != (*slots.shape, len(FEATURES)) or not np.isfinite(rows).all():
        raise ValueError('Invalid single-RGB uncertainty features.')
    return rows


def sources(data):
    cropped, full, rgb_proof = matched_rgb(data)
    with np.load(OUTLINE, allow_pickle=False) as cache:
        if cache['fingerprint'].item() != data.fingerprint:
            raise ValueError('Foreground features do not match the frozen dataset.')
        outline = cache['features']
    if outline.shape[:2] != (len(data.objects), VIEWS):
        raise ValueError('Foreground feature identities do not cover the original views.')
    return (cropped, full), outline, {**rgb_proof, 'outline_sha256': sha256(OUTLINE)}


def split_training(data):
    held = [np.sort(fold) for _, fold in data.folds(SEED)]
    fit, calibration = (np.sort(np.concatenate(folds)) for folds in (held[:3], held[3:]))
    if np.intersect1d(fit, calibration).size or not np.array_equal(np.sort(np.r_[fit, calibration]), data.train):
        raise ValueError('Risk fitting and interval calibration must use disjoint training objects.')
    return np.searchsorted(data.train, fit), np.searchsorted(data.train, calibration), held


def fit_risk(rows, errors):
    rows = rows.reshape(-1, rows.shape[-1])
    response = np.log1p(errors.reshape(-1, 2))
    center = rows.mean(axis=0)
    scale = rows.std(axis=0).clip(.04)
    normalized = ((rows - center) / scale).clip(-5, 5)
    bias = response.mean(axis=0)
    normal = normalized.T @ normalized + PENALTY * len(rows) * np.eye(rows.shape[-1])
    weights = np.linalg.solve(normal, normalized.T @ (response - bias))
    return {'center': center.tolist(), 'scale': scale.tolist(), 'bias': bias.tolist(), 'weights': weights.tolist()}


def predict_scale(rows, model):
    normalized = ((rows - model['center']) / model['scale']).clip(-5, 5)
    return np.expm1(model['bias'] + normalized @ model['weights']).clip(1.)


def group_multiplier(errors, radii):
    # Each object's worst score covers both endpoints across three calibration images.
    scores = np.sort((errors / radii).max(axis=(1, 2)))
    rank = math.ceil((len(scores) + 1) * INTERVAL_LEVEL)
    return float(scores[rank - 1]), rank


def make_lock(data):
    slots, prediction, strong_proof = strongest(data)
    rgb, outline, proof = sources(data)
    fit, calibration, held = split_training(data)
    rows = feature_rows(data.train, slots, prediction, rgb, outline)
    means = data.targets[data.train].astype(np.float64).mean(axis=0)
    error = np.abs(prediction - data.targets[data.train, None, :])
    model = fit_risk(rows[fit], error[fit])
    scale = predict_scale(rows[calibration], model)
    constant = np.median(error[fit], axis=(0, 1)).clip(1.)
    multiplier, rank = group_multiplier(error[calibration], scale)
    uniform_multiplier, uniform_rank = group_multiplier(error[calibration], constant)
    if rank != uniform_rank:
        raise ValueError('Group-calibration ranks do not agree.')
    risk = (scale / means).mean(axis=-1)
    thresholds = {str(budget): float(np.quantile(risk, 1 - budget, method='higher')) for budget in REVIEW_BUDGETS}
    return {'dataset': data.fingerprint, 'seed': SEED, 'source_sha256': sha256(Path(__file__)),
            'images_per_prediction': 1, 'test_evaluations': 0, 'development_evaluations': 0,
            'source_inputs': {**strong_proof, **proof}, 'normalized_error_denominators': means.tolist(),
            'feature_order': FEATURES, 'risk_fit_penalty': PENALTY, 'model': model,
            'primary_review_budget': str(PRIMARY_REVIEW_BUDGET), 'review_thresholds': thresholds,
            'review_condition': 'mean endpoint risk normalized by original training means exceeds threshold',
            'nominal_group_coverage': INTERVAL_LEVEL, 'group_quantile_rank': rank,
            'group_score': 'maximum normalized absolute residual over both endpoints and three views in the object',
            'risk_multiplier': multiplier, 'constant_radius': constant.tolist(), 'constant_multiplier': uniform_multiplier,
            'fitting_object_ids': data.train[fit].tolist(), 'calibration_object_ids': data.train[calibration].tolist(),
            'fold_held_ids': [fold.tolist() for fold in held], 'training_view_slots': slots.tolist(),
            'limitation': 'The held predictions are correlated across source folds and approximate the development anchor. '
                          'The interval calibration rank provides no formal coverage guarantee in this experiment.'}


def ratio_summary(numerator, count, draw):
    if count.sum() == 0:
        return {'value': None, 'object_bootstrap_ci95': [None, None]}
    denominator = count[draw].sum(axis=1)
    valid = denominator > 0
    resampled = numerator[draw[valid]].sum(axis=1) / denominator[valid]
    return {'value': float(numerator.sum() / count.sum()),
            'object_bootstrap_ci95': np.quantile(resampled, [.025, .975]).tolist()}


def interval_summary(lower, upper, truth, sampled, draw):
    covered = (truth >= lower) & (truth <= upper)
    joint = covered.all(axis=-1)
    per_object = np.full(len(truth), joint.shape[1])
    unit = np.ones(len(truth), dtype=int)
    return {'volume_view_coverage': ratio_summary(covered[..., 0].sum(axis=1), per_object, draw),
            'energy_view_coverage': ratio_summary(covered[..., 1].sum(axis=1), per_object, draw),
            'simultaneous_view_coverage': ratio_summary(joint.sum(axis=1), per_object, draw),
            'simultaneous_three_view_object_coverage': ratio_summary(np.take_along_axis(joint, sampled, axis=1).all(axis=1), unit, draw),
            'simultaneous_all_view_object_coverage': ratio_summary(joint.all(axis=1), unit, draw),
            'mean_width_ml_kcal': (upper - lower).mean(axis=(0, 1)).tolist()}


def error_summary(mask, abs_error, means, draw):
    counts = mask.sum(axis=1)
    numerator = np.where(mask[..., None], abs_error, 0).sum(axis=1)
    return {'rows': int(counts.sum()), 'objects': int(np.count_nonzero(counts)),
            'composite': ratio_summary((numerator / means).mean(axis=1), counts, draw),
            'volume_mae_ml': ratio_summary(numerator[:, 0], counts, draw),
            'energy_mae_kcal': ratio_summary(numerator[:, 1], counts, draw)}


def review_results(risk, thresholds, abs_error, means, draw):
    count = np.full(len(risk), risk.shape[1])
    rows = {}
    for budget, threshold in thresholds.items():
        review = risk > threshold
        rows[budget] = {'threshold': threshold, 'review_rate': ratio_summary(review.sum(axis=1), count, draw),
                        'retained': error_summary(~review, abs_error, means, draw),
                        'reviewed': error_summary(review, abs_error, means, draw)}
    return rows


def write_ledger(path, data, forecast, lower, upper, risk, review):
    fields = ['object_id', 'rgb_member', 'volume_ml', 'energy_kcal', 'lower_volume_ml', 'lower_energy_kcal',
              'upper_volume_ml', 'upper_energy_kcal', 'risk', 'manual_review']
    with path.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        for i, identity in enumerate(data.val):
            row = data.objects[identity]
            for j, member in enumerate(row['views']):
                writer.writerow([row['object_id'], member, *forecast[i, j], *lower[i, j], *upper[i, j],
                                 risk[i, j], int(review[i, j])])


def evaluate(data, lock):
    rgb, outline, _ = sources(data)
    slots = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    forecast = open_ledger(ANCHOR, data)
    truth = data.targets[data.val, None, :]
    error = np.abs(forecast - truth)
    means = np.asarray(lock['normalized_error_denominators'])
    rows = feature_rows(data.val, slots, forecast, rgb, outline)
    scale = predict_scale(rows, lock['model'])
    risk = (scale / means).mean(axis=-1)
    radius = scale * lock['risk_multiplier']
    baseline = np.asarray(lock['constant_radius']) * lock['constant_multiplier']
    lower, upper = (forecast - radius).clip(0.), forecast + radius
    rng = np.random.default_rng(SEED)
    sampled = np.stack([np.sort(rng.choice(VIEWS, 3, replace=False)) for _ in data.val])
    draw = rng.integers(len(data.val), size=(5000, len(data.val)))
    primary = lock['primary_review_budget']
    review = risk > lock['review_thresholds'][primary]
    ledger = OUTPUT / 'development-intervals.csv'
    write_ledger(ledger, data, forecast, lower, upper, risk, review)
    all_images = error_summary(np.ones_like(risk, dtype=bool), error, means, draw)
    return {'dataset': data.fingerprint, 'seed': SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'development_evaluations': 1, 'training_lock_sha256': sha256(OUTPUT / 'training-lock.json'),
            'source_prediction_sha256': sha256(ANCHOR), 'interval_ledger_sha256': sha256(ledger),
            'development_sampled_three_view_slots': sampled.tolist(), 'bootstrap_draws': len(draw),
            'all_images': all_images, 'primary_review_budget': primary,
            'risk_intervals': interval_summary(lower, upper, truth, sampled, draw),
            'constant_intervals': interval_summary((forecast - baseline).clip(0.), forecast + baseline, truth, sampled, draw),
            'manual_confirmation': review_results(risk, lock['review_thresholds'], error, means, draw),
            'limitation': 'The 51 development objects have already informed earlier model choices. This run measures '
                          'retrospective coverage and manual-confirmation behavior for a training-locked rule.'}


def run(stage):
    lock_path = OUTPUT / 'training-lock.json'
    result_path = OUTPUT / 'results.json'
    artifact = lock_path if stage == 'lock' else result_path
    if artifact.exists():
        raise FileExistsError(f'Immutable experiment artifact already exists: {artifact}')
    data = Development.load(PREPARED)
    expected = make_lock(data)
    if stage == 'lock':
        atomic_json(lock_path, expected)
        print(f'Locked intervals using {len(expected["calibration_object_ids"])} calibration objects.')
        return
    lock = read_json(lock_path)
    if lock != expected:
        raise ValueError('Training-only lock did not replay before development evaluation.')
    result = evaluate(data, lock)
    atomic_json(result_path, result)
    print(f'Evaluated {result["all_images"]["rows"]} original development images.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('lock', 'evaluate'))
    run(parser.parse_args().stage)
