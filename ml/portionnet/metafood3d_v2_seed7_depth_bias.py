"""Distill training-only depth corrections for volume bias across views."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, sha256
from .metafood3d_v2_break25_crossfit import MOGE
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_density_gate import INCUMBENT, SEED, inputs
from .metafood3d_v2_under25 import SCRATCH
from .metafood3d_v2_under30 import Development, OUTPUT as UNDER30, VIEWS, foreground_cache, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-depth-bias-v1')
DEPTH = SCRATCH / 'train-depth-maps.npz'
MODES = ('rgb_geometry', 'depth_teacher', 'rgb_and_depth_teacher')


def center_view(array):
    return array - np.median(array, axis=1, keepdims=True)


def true_depth_summaries(data):
    with np.load(DEPTH, allow_pickle=False) as source:
        if source['fingerprint'].item() != data.fingerprint:
            raise ValueError('The rendered depth cache has another data split.')
        depth = source['depth'].astype(np.float32)
        support = source['support'] > 32
    if depth.shape != support.shape or depth.shape[0] != len(data.train) * VIEWS:
        raise ValueError('The rendered depth cache is not restricted to the training views.')
    masked = np.where(support, depth, np.nan)
    q05, q25, q50, q75, q95 = np.nanquantile(masked.reshape(len(masked), -1), [.05, .25, .5, .75, .95], axis=1)
    features = np.stack((q50, np.log((q95 - q05).clip(.008)), np.log((q75 - q25).clip(.008)),
                         np.log((q95 - q50).clip(.008)), np.log((q50 - q05).clip(.008))), -1)
    features = features.reshape(len(data.train), VIEWS, -1)
    if not np.isfinite(features).all():
        raise ValueError('Missing supported depth in train-only depth summary.')
    return center_view(features)


def rgb_geometry(data):
    outline = foreground_cache(data, UNDER30)
    geom = np.load(MOGE, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
    invariant = np.stack((outline[..., 1] - outline[..., 2], geom[..., 7] - geom[..., 5],
                          geom[..., 16] - geom[..., 15], geom[..., 17] - geom[..., 16],
                          geom[..., 20] - geom[..., 18], geom[..., 9] - geom[..., 6]), -1)
    return np.concatenate((outline, geom, invariant), -1)


def design(features, location, spread):
    x = ((features - location) / spread).clip(-5, 5)
    return np.concatenate((np.ones((*x.shape[:2], 1)), x, .3 * x ** 2), -1)


def solve(matrix, target, weight, penalty):
    x = matrix.reshape(-1, matrix.shape[-1])
    y = target.reshape(len(x), -1)
    per_view = np.repeat(weight, VIEWS)[:, None]
    regularizer = np.eye(x.shape[-1]) * penalty
    regularizer[0, 0] = 1.e-5
    return np.linalg.solve(x.T @ (x * per_view) + regularizer, x.T @ (y * per_view))


def fit(data, observed, depth, quantity_bias, train, query):
    positions = np.searchsorted(data.train, train)
    observed_train = observed[train]
    location, spread = observed_train.mean((0, 1)), observed_train.std((0, 1)).clip(.01)
    matrix, held = (design(x, location, spread) for x in (observed_train, observed[query]))
    weights = np.sqrt(data.targets[train, 0] / np.median(data.targets[train, 0])).clip(.25, 3.)
    teacher = depth[positions]
    y = quantity_bias[positions]
    signals = {}
    for penalty in (15., 60., 240.):
        depth_fit = solve(matrix, teacher, weights, penalty)
        teacher_design = np.concatenate((np.ones((*teacher.shape[:2], 1)), teacher), -1)
        teacher_bias = solve(teacher_design, y, weights, .50)
        expected_depth = held @ depth_fit
        proxy = np.concatenate((np.ones((*expected_depth.shape[:2], 1)), expected_depth), -1) @ teacher_bias
        direct = held @ solve(matrix, y, weights, penalty)
        for name, output in zip(MODES, (direct, proxy, .5 * (direct + proxy)), strict=True):
            signals[name, penalty] = output[..., 0]
    return signals


def correct(base, log_bias, strength):
    volume = base[..., 0] * np.exp(-strength * log_bias.clip(-np.log(1.6), np.log(1.6)))
    return np.stack((volume, base[..., 1]), -1)


def run(output):
    data = Development.load(PREPARED)
    _, _, base = inputs(data)
    observed = rgb_geometry(data)
    depth = true_depth_summaries(data)
    # Differencing compares predictions for the same known specimen, avoiding learning its size from other views.
    quantity_bias = center_view(np.log(base[..., :1].clip(.01)))
    signals = {(mode, penalty): np.full(base.shape[:2], np.nan) for mode in MODES for penalty in (15., 60., 240.)}
    output.mkdir(parents=True, exist_ok=True)
    for fold, (train, held) in enumerate(data.folds(SEED), 1):
        predictions = fit(data, observed, depth, quantity_bias, train, held)
        for key, value in predictions.items():
            signals[key][np.searchsorted(data.train, held)] = value
        print(f'Seed 7: trained depth-bias fold {fold}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in signals.values()):
        raise ValueError('Incomplete held-object signal predictions.')
    baseline = metrics(data, base, data.train)
    records = []
    for (name, penalty), signal in signals.items():
        for strength in (.125, .25, .5, .75, 1.):
            score = metrics(data, correct(base, signal, strength), data.train)
            records.append({'mode': name, 'penalty': penalty, 'strength': strength, 'oof': score})
    locked = min(records, key=lambda v: v['oof']['selection_score'])
    adopt = locked['oof']['selection_score'] < baseline['selection_score']
    per_mode = {mode: min((x for x in records if x['mode'] == mode), key=lambda v: v['oof']['selection_score'])
                for mode in MODES}
    atomic_json(output / 'training-lock.json', {'seed': SEED, 'dataset': data.fingerprint,
                'source_sha256': sha256(Path(__file__)), 'depth_sha256': sha256(DEPTH),
                'development_used_for_selection': False, 'baseline_oof': baseline, 'candidate_settings': records,
                'per_mode_oof': per_mode, 'locked': locked, 'apply_nonzero': bool(adopt)})
    print(f'Locked {locked["mode"]}: {baseline["selection_score"]:.4%} -> {locked["oof"]["selection_score"]:.4%}.', flush=True)
    inference = fit(data, observed, depth, quantity_bias, data.train, data.val)
    incumbent = open_ledger(INCUMBENT, data)
    calls = {'incumbent': incumbent}
    for mode, value in per_mode.items():
        calls[f'{mode}_oof_selected'] = correct(incumbent, inference[mode, value['penalty']], value['strength'])
    calls['locked_policy'] = calls[f'{locked["mode"]}_oof_selected'] if adopt else incumbent
    scores = {}
    for key, estimate in calls.items():
        path = output / f'{key}.csv'
        save_predictions(path, data, estimate, data.val)
        value = metrics(data, estimate, data.val)
        scores[key] = {'metrics': value, 'ledger_sha256': sha256(path), 'paired': paired(data, incumbent, estimate)}
        print(f'{key}: {value["selection_score"]:.6%}, {value["volume_mae_ml"]:.3f} mL.', flush=True)
    atomic_json(output / 'results.json', {'seed': SEED, 'dataset': data.fingerprint, 'test_evaluations': 0,
                'inference_images': 1, 'measured_depth_inputs_at_inference': 0, 'scores': scores,
                'locked': locked, 'reference_sha256': sha256(INCUMBENT), 'lock_sha256': sha256(output / 'training-lock.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
