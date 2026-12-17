"""Fit rank-preserving physical-unit calibration, with shared or contextual curves."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from . import metafood3d_v2_selective_heat_guard as upstream
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-target-monotone-v1')
TARGET = .25
STRUCTURES = ('global', 'agreement', 'energy-density', 'relative-image-scale')
KNOTS = {'affine': (.50,), 'piecewise': (.18, .38, .60, .79, .92)}
WEIGHTS = (0., .35)
REGULAR = (.035, .15)
STEPS = (.25, .5, .75, 1.)


def basis(x, knots):
    cut = np.r_[0., knots]
    length = np.r_[np.diff(cut), np.inf]
    return np.minimum(np.maximum(x[..., None] - cut, 0.), length)


def fit_absolute(x, truth, weights, knots, regular, parent):
    design = basis(x.ravel(), knots)
    weights = np.broadcast_to(weights, x.shape).ravel().copy()
    weights /= weights.sum()
    y = truth.ravel()
    center = parent if parent is not None else np.ones(design.shape[-1])
    stiffness = regular * (.6 * design.mean(axis=0) + .4)

    def gradient(slopes):
        error = design @ slopes - y
        norm = np.hypot(error, .055)
        diff = slopes - center
        value = float(weights @ norm + .5 * (stiffness @ (diff * diff)))
        deriv = design.T @ (weights * error / norm) + stiffness * diff
        return value, deriv

    state = minimize(gradient, center, jac=True, method='L-BFGS-B', bounds=[(.45, 2.1)] * len(center),
                     options={'gtol': 1.e-8, 'ftol': 1.e-13, 'maxiter': 220})
    if not state.success and np.linalg.norm(state.jac) > 1.e-3:
        raise RuntimeError(f'Cannot fit a monotone calibration curve: {state.message}')
    return state.x


def visual_context(base, aux, silhouettes, endpoint):
    logs = np.log1p(base)
    typical = np.median(np.log1p(aux[..., endpoint, :]) - logs[..., endpoint, None], axis=-1)
    log_energy_density = logs[..., 1] - logs[..., 0]
    log_apparent_per_amount = silhouettes[..., 0] - (2. / 3.) * logs[..., 0]
    return {'agreement': typical, 'energy-density': log_energy_density, 'relative-image-scale': log_apparent_per_amount}


def fit_predict(x, y, condition, query, test_condition, name, endpoint, penalty, weight, scale):
    structure, curve = name
    n = x.shape[1]
    normal = x[..., endpoint] / scale
    gold = np.broadcast_to((y[:, endpoint] / scale)[:, None], normal.shape)
    label_importance = (gold.clip(.03, 10.) ** (-weight))
    knots = np.unique(np.quantile(normal, KNOTS[curve]))
    knots = knots[knots > .0001]
    straightforward = fit_absolute(normal, gold, label_importance, knots, penalty, None)
    target = query[..., endpoint] / scale
    held = basis(target, knots)
    prediction = held @ straightforward
    if structure == 'global':
        return prediction * scale
    signal = condition[structure]
    cutoffs = np.quantile(signal, (.33, .67))
    trained = np.searchsorted(cutoffs, signal)
    test = np.searchsorted(cutoffs, test_condition[structure])
    for k in range(3):
        group = trained == k
        examined = test == k
        if group.sum() < max(n * 15, 24) or not examined.any():
            continue
        slopes = fit_absolute(normal[group, None], gold[group, None], label_importance[group, None],
                              knots, penalty * 2.5, straightforward)
        prediction[examined] = held[examined] @ slopes
    return prediction * scale


def load(data):
    base, source, weights, pre, rear, slots, receipt = upstream.load(data)
    contour, geometry = upstream.shape(data, data.train, slots)
    y = data.targets[data.train].astype(np.float64)
    parent = np.full_like(base, np.nan)
    by_fold = []
    strata = [{label: np.zeros(len(y), bool) for label in ('largest', 'smallest', 'above_class_max', 'within_class_range')} for _ in (0, 1)]
    for fit, held in data.folds(7):
        a, b = np.searchsorted(data.train, fit), np.searchsorted(data.train, held)
        parent[b], _ = upstream.parent_predictions(base[a], source[a], y[a], base[b], source[b], pre, rear, (0, 1))
        by_fold.append((a, b))
        for endpoint in (0, 1):
            for label, mask in upstream.rgb.bins(data, fit, held, endpoint).items():
                strata[endpoint][label][b] = mask
    if not np.isfinite(parent).all():
        raise ValueError('Every original training image requires a held protected prediction.')
    return parent, base, source, weights, pre, rear, contour, y, by_fold, strata, {**receipt, 'silhouette_sha256': geometry}


def entries(data, protected, phase6, source, contour, y, folds, masks):
    plans = tuple(product(STRUCTURES, KNOTS, REGULAR, WEIGHTS))
    norm = y.mean(0)
    result = []
    for endpoint in (0, 1):
        prior = protected[..., endpoint]
        context = visual_context(phase6, source, contour, endpoint)
        local = []
        targets = y[:, endpoint, None]
        for structure, curve, shrinkage, weight in plans:
            p = np.full_like(prior, np.nan)
            for fit, held in folds:
                p[held] = fit_predict(protected[fit], y[fit], {a: b[fit] for a, b in context.items()}, protected[held],
                                      {a: b[held] for a, b in context.items()}, (structure, curve), endpoint, shrinkage, weight, norm[endpoint])
            if not np.isfinite(p).all():
                raise ValueError('Group-isolated calibration must have complete predictions.')
            for step in STEPS:
                corrected = prior + step * (p - prior)
                measured = upstream.rgb.quantify(corrected, prior, targets, masks[endpoint])
                change = np.abs(corrected - targets) - np.abs(prior - targets)
                fold_delta = [float(change[h].mean()) for _, h in folds]
                common = all(v <= 0 for v in (measured['smallest'], measured['within_class_range'], measured['mape_pp']))
                qualifies = measured['overall'] < 0. and sum(a < 0. for a in fold_delta) >= 4
                local.append({'struct': structure, 'curve': curve, 'penalty': shrinkage, 'relative_weight': weight, 'strength': step,
                              'fits_majority': bool(qualifies), 'strict': bool(qualifies and common and max(measured['largest'], measured['above_class_max']) <= 0.),
                              'loss_change_by_fold': fold_delta, **measured})
        local.sort(key=lambda z: z['overall'])
        result.append({'strict': next((row for row in local if row['strict']), None),
                       'absolute-first': next((row for row in local if row['fits_majority']), None),
                       'trials': local})
        print(('volume', 'energy')[endpoint], 'strict', result[-1]['strict'], 'absolute', result[-1]['absolute-first'], flush=True)
    return result


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    fit, phase6, heads, weights, pre, rear, contours, y, folds, groups, evidence = load(data)
    choices = entries(data, fit, phase6, heads, contours, y, folds, groups)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'training_sources': evidence,
                       'fixed_policies': choices, 'volume_or_energy_physical_output_is_monotone_within_each_context_group': True,
                       'train_specimens': len(data.train), 'test_evaluations': 0})
    observed = upstream.rgb.open_ledger(upstream.rgb.frozen.REFERENCE, data)
    incumbent = upstream.rgb.open_ledger(upstream.tail.OUTPUT / 'locked-predictions.csv', data)
    query, details = upstream.rgb.development_sources(data, weights)
    shadow, _ = upstream.parent_predictions(phase6, heads, y, observed, query, pre, rear, (0, 1))
    np.testing.assert_allclose(shadow, incumbent, atol=1.e-7, rtol=0.)
    new_contour, _ = upstream.shape(data, data.val)
    results = {}
    normalizer = y.mean(0)
    for policy in ('strict', 'absolute-first'):
        output = incumbent.copy()
        for endpoint, spec in enumerate(choices):
            selected = spec[policy]
            if selected is None:
                continue
            current = visual_context(phase6, heads, contours, endpoint)
            incoming = visual_context(observed, query, new_contour, endpoint)
            forecast = fit_predict(fit, y, current, incumbent, incoming, (selected['struct'], selected['curve']), endpoint,
                                   selected['penalty'], selected['relative_weight'], normalizer[endpoint])
            output[..., endpoint] += selected['strength'] * (forecast - output[..., endpoint])
        ledger = OUTPUT / f'{policy}-predictions.csv'
        save_predictions(ledger, data, output, data.val)
        np.testing.assert_array_equal(upstream.rgb.open_ledger(ledger, data), output)
        total = metrics(data, output, data.val)
        p = upstream.rgb.paired(data, incumbent, output)
        truth = data.targets[data.val].astype(np.float64)
        view_change = (np.abs(output - truth[:, None]) - np.abs(incumbent - truth[:, None])) / normalizer
        without_largest = np.delete(view_change, np.argmax(np.abs(view_change.mean((1, 2)))), axis=0)
        results[policy] = {'development': total, 'below_25pct_development': total['selection_score'] <= TARGET,
                           'paired': p, 'changed_images': int(np.any(output != incumbent, axis=-1).sum()),
                           'composite_delta_without_largest_effect_food_pp': float(100 * without_largest.mean()),
                           'ledger_sha256': sha256(ledger),
                           'groups': [upstream.rgb.quantify(output[..., t], incumbent[..., t], truth[:, t, None],
                                       upstream.rgb.bins(data, data.train, data.val, t)) for t in (0, 1)]}
        print(policy, total, flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'lock_sha256': sha256(lock), 'dev_inputs': details,
                'protected_parent': metrics(data, incumbent, data.val), 'results': results, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
