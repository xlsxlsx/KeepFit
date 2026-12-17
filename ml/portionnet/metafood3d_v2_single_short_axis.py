"""Learn a full object's short axis with training-only clouds and single-photo inference."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_seed7_moge_capacity as bank
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_target_joint as baseline
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_selective_view_next import ranges
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-single-short-axis-v1')
DESIGNS = ('same-input-control', 'short-axis-rgb', 'short-axis-depth', 'short-axis-shuffled')
METHODS = ('rgb', 'rgb-depth', 'rgb-depth-shuffled')
PENALTIES = (.15, .60)
STRENGTHS = (.125, .25, .5, 1.)


def native_dimensions(data, ids):
    path = data.root / 'geometry.npz'
    digest = sha256(path)
    if read_json(data.root / 'dataset.json')['cache_sha256'][path.name] != digest:
        raise ValueError('The source point-cloud cache changed.')
    index = data.view_indices[ids, 0] // VIEWS
    with np.load(path, allow_pickle=False) as package:
        normalized = package['points'][index].astype(np.float64)
        extents = package['extents'][index]
    radius = np.median(extents / np.ptp(normalized, axis=1), axis=1)
    centered = normalized - normalized.mean(1, keepdims=True)
    _, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    widths = np.sort(np.ptp(centered @ axes, axis=1) * radius[:, None], axis=1)
    if (widths <= 0).any():
        raise ValueError('Expected a non-flat labelled training cloud.')
    return np.log(widths), digest


def rgb_kernel(original, fit, query):
    gram, bridge = 0., 0.
    for value, weight in zip(original, (.5, .25, .25), strict=True):
        known = bank.unit(bank.unit(value[fit]).mean(1))
        unknown = bank.unit(value[query].reshape(-1, value.shape[-1]))
        matched, cross = known @ known.T, unknown @ known.T
        gram = gram + weight * (matched + np.exp(4. * (matched - 1.)))
        bridge = bridge + weight * (cross + np.exp(4. * (cross - 1.)))
    return gram, bridge


def numeric_kernel(values, fit, query):
    fit_x = values[fit]
    w = fit_x.reshape(-1, fit_x.shape[-1])
    lower, center, upper = np.quantile(w, [.05, .50, .95], axis=0)
    spread = ((upper - lower) / 3.29).clip(.04)
    a = ((fit_x - center) / spread).clip(-4., 4.).mean(1)
    b = ((values[query] - center) / spread).clip(-4., 4.).reshape(-1, len(center))

    def inner(x, y):
        scale = x.shape[1]
        dot = x @ y.T / scale
        gap = (np.square(x).mean(1, keepdims=True) + np.square(y).mean(1) - 2 * dot).clip(0.)
        return .25 * dot + np.exp(-.7 * gap)

    return inner(a, a), inner(b, a)


def shuffled(truth, classes):
    alternative = truth.copy()
    rng = np.random.default_rng(708)
    for label in np.unique(classes):
        order = rng.permutation(np.flatnonzero(classes == label))
        alternative[order] = truth[np.roll(order, 1)]
    return alternative


def axes_forecast(appearance, outline, depth, known, query, labels, log_axes, views, prebuilt=None):
    if np.intersect1d(known, query).size:
        raise ValueError('A held item entered the fitted short-axis model.')
    if prebuilt is None:
        rgb_fit, rgb_cross = rgb_kernel(appearance, known, query)
    else:
        full, cross = prebuilt
        rgb_fit = full[np.ix_(known, known)]
        rgb_cross = cross[query][..., known].reshape(-1, len(known))
    side_fit, side_cross = numeric_kernel(outline, known, query)
    geo_fit, geo_cross = numeric_kernel(depth, known, query)
    a, b = rgb_fit + .4 * side_fit, rgb_cross + .4 * side_cross
    truth = log_axes[known]
    rgb, _ = bank.readout(a, b, truth)
    a, b = a + .35 * geo_fit, b + .35 * geo_cross
    permuted = shuffled(truth, labels[known])
    depth, _ = bank.readout(a, b, np.column_stack((truth, permuted)))
    predicted = {'rgb': rgb, 'rgb-depth': depth[:, :3], 'rgb-depth-shuffled': depth[:, 3:]}
    return {name: value.reshape(len(query), views, 3) for name, value in predicted.items()}


def train_axis_cache(rgb, outline, depth, labels, log_axes, folds):
    indexes = np.arange(len(labels))
    gram, cross = rgb_kernel(rgb, indexes, indexes)
    cached = gram, cross.reshape(len(labels), outline.shape[1], len(labels))
    held = {name: np.empty((*outline.shape[:2], 3)) for name in METHODS}
    nested = []
    for fit, query in folds:
        estimate = axes_forecast(rgb, outline, depth, fit, query, labels, log_axes, outline.shape[1], cached)
        for name in METHODS:
            held[name][query] = estimate[name]
        inside = {name: np.full_like(matrix, np.nan) for name, matrix in held.items()}
        for _, other in folds:
            keep = np.intersect1d(fit, other, assume_unique=True)
            if len(keep):
                geometry = axes_forecast(rgb, outline, depth, np.setdiff1d(fit, keep), keep,
                                         labels, log_axes, outline.shape[1], cached)
                for name in METHODS:
                    inside[name][keep] = geometry[name]
        nested.append(inside)
    return held, nested


def descriptors(anchor, outline, depth, axes):
    volume, energy = np.moveaxis(np.log1p(anchor), -1, 0)
    core = np.concatenate((np.stack((volume, energy, volume ** 2, energy - volume), axis=-1), outline, depth), axis=-1)
    result = {'same-input-control': core}
    for name, predicted in zip(DESIGNS[1:], (axes[key] for key in METHODS), strict=True):
        short = predicted[..., :1]
        details = (short, short - predicted[..., 1:].mean(-1, keepdims=True), short - depth[..., 5:6])
        result[name] = np.concatenate((core, *details), axis=-1)
    return result


def fit_correction(a, b, anchor, truth, penalty, target):
    x = a.reshape(-1, a.shape[-1])
    center, spread = np.median(x, axis=0), x.std(0).clip(.025)
    x = ((x - center) / spread).clip(-4., 4.)
    q = ((b - center) / spread).clip(-4., 4.)
    if target == 'physical':
        residual = (truth[:, None] - anchor).clip(-300., 300.)
    else:
        residual = (np.log1p(truth[:, None]) - np.log1p(anchor)).clip(-1.25, 1.25)
    y = residual.ravel()
    response = x.T @ (y - y.mean())
    coefficient = np.linalg.solve(x.T @ x + penalty * len(x) * np.eye(x.shape[-1]), response)
    return y.mean() + q @ coefficient


def apply_rule(anchor, residual, target, strength, gate, limit):
    change = residual if target == 'physical' else (anchor + 1.) * np.expm1(residual.clip(-.35, .35))
    if gate == 'large-up':
        change = np.where(anchor >= limit, change.clip(0.), 0.)
    return (anchor + strength * change.clip(-150., 150.)).clip(0.)


def screen(data, truth, folds, base, nested_base, outline, depth, axes, nested_axes):
    configs = tuple(product(DESIGNS, PENALTIES, ('physical', 'log'), STRENGTHS, ('all', 'large-up')))
    table = np.empty((len(configs), *base.shape[:2]))
    tail, inside = np.zeros((2, len(truth)), dtype=bool)
    for (fit, held), refined_base, refined_axes in zip(folds, nested_base, nested_axes, strict=True):
        f, h = data.train[fit], data.train[held]
        groups = ranges(data, f, h)
        tail[held], inside[held] = (g[:, 0] for g in groups)
        a, b = (descriptors(est, outline[ix], depth[ix], {name: arr[ix] for name, arr in info.items()})
                for est, ix, info in ((refined_base[fit], fit, refined_axes), (base[held], held, axes)))
        anchor = refined_base[fit, :, 0]
        limit = np.quantile(anchor, .7)
        corrections = {(design, p, target): fit_correction(a[design], b[design], anchor, truth[fit], p, target)
                       for design, p, target in product(DESIGNS, PENALTIES, ('physical', 'log'))}
        for j, (design, p, target, strength, gate) in enumerate(configs):
            table[j, held] = apply_rule(base[held, :, 0], corrections[design, p, target], target, strength, gate, limit)
    error = abs(table - truth[None, :, None])
    change = error - abs(base[..., 0] - truth[:, None])
    trials = []
    for i, config in enumerate(configs):
        fold_delta = [float(change[i, h].mean()) for _, h in folds]
        overall, high, usual = (float(x.mean()) for x in (change[i], change[i, tail], change[i, inside]))
        mape = float((change[i] / truth[:, None].clip(.01)).mean() * 100.)
        trials.append({'config': config, 'delta_ml': overall, 'tail_delta_ml': high, 'inside_delta_ml': usual,
                       'mape_delta_pp': mape, 'fold_delta_ml': fold_delta,
                       'qualified': overall < -.05 and high < 0. and usual <= .05 and mape <= .05 and sum(v < 0. for v in fold_delta) >= 4})
    choices = {}
    for design in DESIGNS:
        members = [row for row in trials if row['config'][0] == design]
        qualified = [row for row in members if row['qualified']]
        choices[design] = {'qualified': min(qualified, key=lambda row: row['delta_ml']) if qualified else None,
                           'best_unrestricted': min(members, key=lambda row: row['delta_ml'])}
    return choices, trials


def axis_metrics(actual, predicted):
    expected = actual[:, None, 0]
    obs = predicted[..., 0]
    error = abs(np.expm1(obs - expected)) * 100.
    return {'median_relative_error_pct': float(np.median(error)), 'mean_relative_error_pct': float(error.mean()),
            'log_mae': float(abs(obs - expected).mean())}


def run():
    torch.set_num_threads(3)
    data = Development.load(PREPARED)
    initial, slots, old, _, parent, veto, certificate = baseline.sources(data)
    truth = data.targets[data.train].astype(np.float64)
    folds, anchor, nested_base = baseline.nested_bases(data, initial, old, truth, parent, veto)
    visual, outline, dino_hash = bank.rgb_inputs(data)
    geo, stamp = bank.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    outline = outline[..., (0, 1, 2, 3, 5, 7, 9, 11, 12, 13)]
    geo = geo[..., (9, 10, 12, 13, 14, 17, 15, 16, 18, 19, 20, 22)]
    held_entries = data.train[:, None], slots
    rgb, contours, depths = [x[held_entries] for x in visual], outline[held_entries], geo[held_entries]
    log_axes, point_hash = native_dimensions(data, data.train)
    labels = data.classes[data.train]
    train_axis, nested = train_axis_cache(rgb, contours, depths, labels, log_axes, folds)
    selection, trials = screen(data, truth[:, 0], folds, anchor, nested_base, contours, depths, train_axis, nested)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'source_ledgers': certificate, 'dino_sha256': dino_hash,
                       'moge_sha256': stamp['features_sha256'], 'cloud_sha256': point_hash, 'choice': selection, 'trials': trials,
                       'axis_oof': {name: axis_metrics(log_axes, value) for name, value in train_axis.items()},
                       'development_evaluations': 0, 'historical_test_evaluations': 0, 'images_per_prediction': 1})
    print('Training short axis', {key: [value['qualified'] is not None, round(value['best_unrestricted']['delta_ml'], 3)]
                                  for key, value in selection.items()}, flush=True)
    dev_base = open_ledger(baseline.tail.OUTPUT / 'locked-predictions.csv', data)
    # Match the prototype averages in training and replay. The extra query row is discarded.
    mixed = [np.concatenate((np.tile(x[held_entries], (1, 7, 1)), x[data.val][:, np.arange(21) % VIEWS]))
             for x in (*visual, outline, geo)]
    mixed_rgb, mixed_outline, mixed_depth = mixed[:3], mixed[3], mixed[4]
    fit = np.arange(len(data.train))
    held = np.arange(len(data.train), len(data.train) + len(data.val))
    estimate = axes_forecast(mixed_rgb, mixed_outline, mixed_depth, fit, held, labels, log_axes, 21)
    dev_axis = {name: arr[:, :VIEWS] for name, arr in estimate.items()}
    rgb_prior = np.array([np.median(log_axes[labels == label], axis=0) if label in labels else np.median(log_axes, axis=0)
                          for label in data.classes[data.val]])
    actual, _ = native_dimensions(data, data.val)
    geometry = {name: axis_metrics(actual, value) for name, value in dev_axis.items()}
    typical = np.repeat(rgb_prior[:, None], VIEWS, axis=1)
    geometry['confirmed-class-typical'] = axis_metrics(actual, typical)
    short_ledger = OUTPUT / 'short-axis-predictions.csv'
    with short_ledger.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('object_id', 'rgb_member', 'native_short_axis', *METHODS, 'confirmed-class-typical'))
        for i, owner in enumerate(data.val):
            item = data.objects[owner]
            for j, image in enumerate(item['views']):
                writer.writerow((item['object_id'], image, np.exp(actual[i, 0]),
                                 *(np.exp(dev_axis[key][i, j, 0]) for key in METHODS), np.exp(typical[i, j, 0])))
    training = descriptors(anchor, contours, depths, train_axis)
    development = descriptors(dev_base, outline[data.val], geo[data.val], dev_axis)
    outcomes = {}
    for name, choice in selection.items():
        current = choice['qualified'] or choice['best_unrestricted']
        design, p, target, strength, gate = current['config']
        raw = fit_correction(training[design], development[design], anchor[..., 0], truth[:, 0], p, target)
        predicted = dev_base.copy()
        predicted[..., 0] = apply_rule(dev_base[..., 0], raw, target, strength, gate, np.quantile(anchor[..., 0], .70))
        ledger = OUTPUT / f'{name}-predictions.csv'
        save_predictions(ledger, data, predicted, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), predicted)
        outcomes[name] = {'metrics': metrics(data, predicted, data.val), 'pairing': paired(data, dev_base, predicted),
                          'trained_choice': current, 'phase_qualified': choice['qualified'] is not None, 'ledger_sha256': sha256(ledger)}
    results = {'training_lock_sha256': sha256(lock), 'development_evaluations': 1, 'historical_test_evaluations': 0,
               'images_per_prediction': 1, 'axis_ledger_sha256': sha256(short_ledger),
               'base': metrics(data, dev_base, data.val), 'axis': geometry, 'corrections': outcomes}
    atomic_json(OUTPUT / 'results.json', results)
    print('Development', geometry, {name: value['metrics']['selection_score'] * 100. for name, value in outcomes.items()}, flush=True)


if __name__ == '__main__':
    run()
