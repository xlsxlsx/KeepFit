"""Check whether scale-free shape supports a different explicit footprint exponent."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_area_exponent as previous
from . import metafood3d_v2_seed7_area_mass as area
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-area-shape-slopes-v1'
ANCHOR = previous.OUTPUT / 'learned-area.csv'
STRENGTHS = (0., .125, .25, .5)
BETAS = 'flat_and_bulky_beta_on_area_to_power_1_5'
MODES = ('dense-conditional-over-global', 'relative-conditional-over-global')


def nonnegative(matrix, rhs):
    """Minimize a two-variable positive quadratic using its interior and boundaries."""
    solution = np.linalg.solve(matrix, rhs)
    if np.all(solution >= 0.):
        return solution
    edges = np.eye(2) * np.maximum(0., rhs / matrix.diagonal())
    objectives = np.einsum('ni,ij,nj->n', edges, matrix, edges) - 2. * (edges @ rhs)
    return edges[objectives.argmin()]


def train_conditional(gram, cross, y, fit_proxy, held_proxy, fit_shape, held_shape):
    """Fit two glued slopes with view-level covariance and shared shrinkage."""
    shape = np.median(fit_shape, axis=1)
    cut = np.median(shape)
    low, high = np.quantile(shape, (.25, .75))
    half_width = max(.1, .5 * (high - low))
    origin = np.median(fit_proxy, axis=1).mean()

    def design(size, compact):
        bulky = 1. / (1. + np.exp(-np.clip((compact - cut) / half_width, -8., 8.)))
        return (size - origin)[..., None] * np.stack((1. - bulky, bulky), axis=-1)

    obj = design(np.median(fit_proxy, axis=1), shape)
    per_view = design(fit_proxy, fit_shape)
    prediction_input = design(held_proxy, held_shape).reshape(-1, 2) - obj.mean(0)
    centered = obj - obj.mean(0)
    residual = per_view - per_view.mean(1, keepdims=True)
    variance = np.einsum('nvi,nvj->ij', residual, residual) / fit_proxy.shape[1]
    gram = gram.astype(np.float64)
    gram.flat[::len(gram) + 1] += common.PENALTY
    inverse = np.linalg.solve(gram, np.column_stack((centered, y - y.mean(0))))
    reg = (previous.VIEWS_NOISE_WEIGHT * variance + previous.SLOPE_RIDGE * np.array([[2., -1.], [-1., 2.]])) / common.PENALTY
    system = centered.T @ inverse[:, :2] + reg
    rhs = centered.T @ inverse[:, 2:]
    coef = np.stack([nonnegative(system, column) for column in rhs.T], axis=1)
    yhat = y.mean(0) + cross @ inverse[:, 2:] + (prediction_input - cross @ inverse[:, :2]) @ coef
    return yhat, {BETAS: coef.tolist(), 'log_pca_short_over_long_cut': float(cut), 'gating_half_width': float(half_width)}


def make_predictions(rgb, outline, cache, fit, query, targets):
    existing, _ = previous.forecast(rgb, outline, cache, fit, query, targets)
    image_fit, image_query = common.visual_kernel(rgb, fit, query)
    shape_fit, shape_query = common.physical_kernel(outline, fit, query)
    stats = {}
    for name, geom in zip(previous.MODELS, cache, strict=True):
        geo_fit, geo_query = common.physical_kernel(area.relative_geometry(geom), fit, query)
        k = image_fit + .4 * shape_fit + common.GEO_WEIGHT * geo_fit
        q = image_query + .4 * shape_query + common.GEO_WEIGHT * geo_query
        p = 1.5 * geom[..., 19].astype(np.float64) + np.log(1.e6)
        lower, upper = np.quantile(p[fit], (.005, .995))
        p = p.clip(lower - .45, upper + .45)
        compact = (geom[..., 17] - geom[..., 15]).astype(np.float64)
        out, stats[name] = train_conditional(k, q, targets[fit], p[fit], p[query], compact[fit], compact[query])
        existing[name]['shape-conditioned'] = out.clip(0., 9.3).reshape(len(query), VIEWS, 2)
    return existing, stats


def increments(out):
    a, b = (out[name] for name in previous.MODELS)
    change_a = a['shape-conditioned'] - a['learned-area']
    change_b = b['shape-conditioned'] - b['learned-area']
    return {MODES[0]: change_b.clip(-.5, .5), MODES[1]: (change_b - change_a).clip(-.5, .5)}


def run(out):
    data = Development.load(common.PREPARED)
    cache, base, dense, options = comparison.geometry(data, common.BASE, comparison.DENSE)
    rgb, outline, dino_sha = common.rgb_inputs(data)
    latest = read_json(previous.OUTPUT / 'results.json')
    lock = read_json(previous.OUTPUT / 'training-lock.json')
    prior = latest['candidates']['learned-area']
    if (latest['dataset'] != data.fingerprint or latest['seed'] != common.SEED or latest['test_evaluations'] != 0
            or latest['training_lock_sha256'] != sha256(previous.OUTPUT / 'training-lock.json')
            or prior['ledger_sha256'] != sha256(ANCHOR)):
        raise ValueError('The previous anchor differs from its locked score.')
    labels = np.column_stack((data.targets[data.train, 0], training_mass(data)[data.train]))
    fitted = np.zeros((len(data.objects), 2))
    fitted[data.train] = np.log1p(labels)
    shape = (len(data.train), VIEWS, 2)
    folds = []
    fields = ('direct-krr', 'learned-area', 'shape-conditioned')
    oof = {key: {field: np.full(shape, np.nan) for field in fields} for key in previous.MODELS}
    for train, valid in data.folds(common.SEED):
        forecast, stats = make_predictions(rgb, outline, cache, train, valid, fitted)
        ids = np.searchsorted(data.train, valid)
        for name in previous.MODELS:
            for field in fields:
                oof[name][field][ids] = forecast[name][field]
        folds.append({'train_ids': train.tolist(), 'held_ids': valid.tolist(), 'fitted_slopes': stats})
    controls = {n: {k: np.abs(np.expm1(v) - labels[:, None]).mean((0, 1)).tolist() for k, v in a.items()}
                for n, a in oof.items()}
    base_log, dense_log = (oof[name]['direct-krr'] for name in previous.MODELS)
    previous_anchor = base_log + np.asarray(lock['old_transfer']) * (dense_log - base_log).clip(-.5, .5)
    older_plans = lock['oof_locked_plans']['learned-area']
    old_delta = previous.deltas(oof, 'learned-area')
    approx = previous_anchor + np.stack([v['strength'] * old_delta[v['method']][..., i]
                                          for i, v in enumerate(older_plans)], axis=-1)
    gate_beta = np.asarray([f['fitted_slopes']['moge3-dense'][BETAS] for f in folds])
    sign = np.sign(gate_beta[:, 1] - gate_beta[:, 0])
    stable = (np.maximum((sign > 0).sum(0), (sign < 0).sum(0)) >= 4)
    changes = increments(oof)
    trials, plan = [], []
    for slot in range(2):
        records = []
        for method in MODES:
            for s in STRENGTHS:
                y = np.expm1(np.maximum(0., approx[..., slot] + s * changes[method][..., slot]))
                records.append({'mode': method, 'weight': s, 'oof_mae': float(np.abs(labels[:, None, slot] - y).mean())})
        trials.append(records)
        plan.append(min(records, key=lambda v: v['oof_mae']) if stable[slot] else records[0])
    out.mkdir(parents=True, exist_ok=False)
    protocol = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
                'source_sha256': sha256(Path(__file__)), 'anchor_sha256': sha256(ANCHOR),
                'reference_lock_sha256': latest['training_lock_sha256'], 'folds': folds, 'dino_sha256': dino_sha,
                'base2': base, 'dense3': dense, 'dense3_extraction': options, 'planned_modes': MODES,
                'candidates-oof': trials, 'oof_locked': plan, 'oof_mae_mL_g': controls,
                'v3_shape_slope_difference': (gate_beta[:, 1] - gate_beta[:, 0]).tolist(),
                'conditional_stability_at_least_four_folds': stable.tolist()}
    atomic_json(out / 'training-lock.json', protocol)
    if not any(x['weight'] for x in plan):
        atomic_json(out / 'results.json', {'training_lock_sha256': sha256(out / 'training-lock.json'),
                    'development_evaluations': 0, 'reason': 'OOF-selected adjustment is zero',
                    'reference': prior['metrics']})
        print(f'Training-only stability {stable.tolist()}, no OOF-supported transfer.', flush=True)
        return

    forecast, full = make_predictions(rgb, outline, cache, data.train, data.val, fitted)
    dev_delta = increments(forecast)
    reference = open_ledger(ANCHOR, data)
    patch = np.stack([z['weight'] * dev_delta[z['mode']][..., i] for i, z in enumerate(plan)], axis=-1)
    prediction = np.expm1(np.maximum(0., np.log1p(reference) + patch))
    ledger = out / 'shape-conditioned.csv'
    save_predictions(ledger, data, prediction, data.val)
    final = {'training_lock_sha256': sha256(out / 'training-lock.json'), 'reference': prior['metrics'],
             'score': metrics(data, prediction, data.val), 'ledger_sha256': sha256(ledger),
             'paired': paired(data, reference, prediction), 'full_training_fit': full, 'development_evaluations': 1}
    atomic_json(out / 'results.json', final)
    print(f'Shape-conditioned: {final["score"]["selection_score"]:.6%}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
