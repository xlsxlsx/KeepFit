"""Validation metrics, calibration and prediction readers shared by MetaFood3D experiments."""
import csv

import numpy as np

from .common import sha256
from .metafood3d_v2_under30 import SCREEN_SEED, VIEWS


def read_ledger(stream, data):
    expected = {(data.objects[i]['object_id'], view): data.targets[i]
                for i in data.val for view in data.objects[i]['views']}
    observed = {}
    for row in csv.DictReader(stream):
        key = row['object_id'], row['rgb_member']
        if key in observed or key not in expected:
            raise ValueError(f'Prediction has a duplicate or unexpected RGB view {key}.')
        truth = np.array([float(row['true_volume_ml']), float(row['true_energy_kcal'])])
        if not np.allclose(truth, expected[key], atol=1e-4, rtol=1e-6):
            raise ValueError(f'Prediction ledger labels changed for {key}.')
        observed[key] = [float(row['volume_ml']), float(row['energy_kcal'])]
    if set(observed) != expected.keys():
        raise ValueError('Prediction ledger does not contain every validation view.')
    raw = np.asarray([observed[key] for key in expected]).reshape(len(data.val), -1, 2)
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError('Prediction amount is invalid.')
    return raw


def independent_metrics(data, prediction):
    actual = data.targets[data.val].astype(np.float64)
    difference = np.abs(prediction - actual[:, None])
    mae = difference.mean((0, 1))
    scales = data.targets[data.train].astype(np.float64).mean(0)
    mape = [100 * (difference[actual[:, j] > 0, :, j] / actual[actual[:, j] > 0, j][:, None]).mean()
            for j in range(2)]
    return {'selection_score': float((mae / scales).mean()), 'volume_mae_ml': float(mae[0]),
            'energy_mae_kcal': float(mae[1]), 'volume_mape_pct': float(mape[0]), 'energy_mape_pct': float(mape[1])}, difference


def bootstrap(data, baseline, candidate):
    scale = data.targets[data.train].astype(np.float64).mean(0)
    base = (baseline.mean(1) / scale).mean(-1)
    best = (candidate.mean(1) / scale).mean(-1)
    # Fixed audit resampling seed, independent of all model initialization.
    rng = np.random.default_rng(SCREEN_SEED)
    idx = rng.integers(0, len(base), size=(10000, len(base)))
    return {'score_interval_95': np.quantile(best[idx].mean(1), [.025, .975]).tolist(),
            'change_interval_95': np.quantile((best - base)[idx].mean(1), [.025, .975]).tolist(),
            'top5_share': float(np.sort(best)[-5:].sum() / best.sum()),
            'change': float((best - base).mean()), 'objects': len(base), 'draws': len(idx)}


def residual(base, design, state):
    standardized = np.clip((design - state['mean'].numpy()) / state['scale'].numpy(), -4, 4)
    weights = state['parameters']['weight'].numpy()
    bias = state['parameters']['bias'].numpy()
    return base * np.exp(.55 * np.tanh((standardized @ weights.T + bias)[..., 0]))


def density_design(base, probabilities, state):
    medians = state['median_log_density'].numpy()
    present = state['present'].numpy()
    classes = probabilities.argmax(-1)
    anchor = np.where(present[classes], medians[classes], np.log(base))
    prior = probabilities * present[None, None]
    soft = (prior @ medians) / np.maximum(prior.sum(-1), 1e-7)
    spread = (prior * (medians - soft[..., None]) ** 2).sum(-1) ** .5
    return np.stack((np.log(base), anchor, soft, spread, probabilities.max(-1)), -1)


def read_amounts(folder, data, mass, record):
    prediction = folder / 'validation-rgb-predictions.csv'
    weights = folder / 'validation-weight-predictions.csv'
    if sha256(prediction) != record['prediction_sha256'] or sha256(weights) != record['weight_predictions_sha256']:
        raise ValueError(f'Validation files changed in {folder}.')
    with prediction.open(encoding='utf-8', newline='') as stream:
        amount = read_ledger(stream, data)
    index = {(data.objects[obj]['object_id'], member): mass[obj]
             for obj in data.val for member in data.objects[obj]['views']}
    seen = {}
    with weights.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['object_id'], row['rgb_member']
            if key not in index or key in seen or float(row['actual_weight_g']) != index[key]:
                raise ValueError(f'Unexpected weight row {key}.')
            seen[key] = float(row['predicted_weight_g'])
    if set(seen) != set(index):
        raise ValueError(f'Weight ledger is missing images in {folder}.')
    grams = np.asarray([seen[k] for k in index]).reshape(len(data.val), VIEWS)
    if not np.isfinite(grams).all() or (grams <= 0).any():
        raise ValueError(f'Nonpositive output weight in {folder}.')
    replay, error = independent_metrics(data, amount)
    if any(abs(replay[k] - record[k]) > 1e-8 for k in replay):
        raise ValueError(f'Computed volume and energy metrics differ in {folder}.')
    weight_error = np.abs(grams - mass[data.val, None])
    if abs(weight_error.mean() - record['weight_mae_g']) > 1e-8:
        raise ValueError(f'Computed weight metrics differ in {folder}.')
    return amount, grams, error
