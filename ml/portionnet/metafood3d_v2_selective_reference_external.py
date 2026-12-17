"""Test selective manual marker measurement on the independent ECUSTFD photo cohort."""

import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_camera_reference as marker
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-selective-reference-external-v1')
BUDGETS = (.20, .35)
COUNTS = ('frame', 'class-median')
ZOOM_INDICES = (0, 2, 4)


def measure(rows):
    marker.cv2.setNumThreads(2)
    measured, visibility, contour = map(np.stack, zip(*(marker.measure(r) for r in rows), strict=True))
    food, coin = visibility.transpose(2, 0, 1)
    return measured, food, coin, contour


def fit_readouts(fit, held, features, target, names, kind, coin, contour):
    table = marker.evaluated_rows(fit, held, features, target, names, kind, coin, contour)
    base = table['frame']
    median = table['class-median']
    scale, weight = np.log1p(base).transpose(2, 0, 1)
    size = features[held, :, 0]
    zoom_hint = np.abs(np.log1p(base[..., 0]) - np.log1p(median[..., 0]))
    covariates = np.stack((scale, weight, size, zoom_hint, scale ** 2, zoom_hint ** 2,
                           np.broadcast_to(kind[held, -1, None], size.shape)), -1)
    return table, covariates


def crossout(fit, fold, features, target, names, kind, coin, contour):
    model_records, values, partition = {}, np.empty((*features.shape[:2], 7)), []
    for inner in np.unique(fold[fit]):
        fitting = fit[fold[fit] != inner]
        validation = fit[fold[fit] == inner]
        prior, notes = fit_readouts(fitting, validation, features, target, names, kind, coin, contour)
        values[validation] = notes
        partition.append(validation)
        for key, pred in prior.items():
            model_records.setdefault(key, np.empty((*features.shape[:2], 2)))[validation] = pred
    return {key: p[fit] for key, p in model_records.items()}, values[fit], [np.searchsorted(fit, val) for val in partition]


def model(x, response, eligible, query):
    x = x[eligible]
    center = np.median(x, axis=0)
    spread = x.std(0).clip(.03)
    fixed = ((x - center) / spread).clip(-4., 4.)
    fixed = np.column_stack((np.ones(len(fixed)), fixed))
    penalty = np.diag(np.r_[0., np.full(fixed.shape[-1] - 1, .35)]) * len(fixed)
    bound = np.quantile(np.abs(response[eligible]), .9)
    fit = np.linalg.solve(fixed.T @ fixed + penalty, fixed.T @ response[eligible].clip(-bound, bound))
    return fit[0] + ((query - center) / spread).clip(-4., 4.) @ fit[1:]


def candidates(table, x, outcomes, target, visibility, readout, query_table, query_x, partition):
    expected = target[:, None]
    change = ((np.abs(table[readout] - expected) - np.abs(outcomes - expected)) / target.mean(0)).mean(-1)
    risk_train = np.empty(change.shape)
    for held in partition:
        keep = np.setdiff1d(np.arange(len(x)), held)
        risk_train[held] = model(x[keep], change[keep], visibility[keep], x[held])
    risk_new = model(x, change, visibility, query_x)
    return {'estimated-gain': (risk_train, risk_new), 'large-estimate': (table[readout][..., 0], query_table[readout][..., 0]),
            'disagreement': (x[..., 3], query_x[..., 3])}


def ranked(scores, budget, available):
    indices = np.flatnonzero(available)
    n = round(len(indices) * budget)
    order = np.argsort(-scores[indices], kind='stable')
    flags = np.zeros(scores.shape, dtype=bool)
    flags[indices[order[:n]]] = True
    return flags


def select(train, x, partition, target, food, coin, result, query_x, budget, baseline):
    tries = []
    for fraction in (.50, 1.):
        options = train[baseline] + fraction * (train['coin-box'] - train[baseline])
        output = result[baseline] + fraction * (result['coin-box'] - result[baseline])
        rules = candidates(train, x, options, target, food, baseline, result, query_x, partition)
        true = target[:, None]
        delta = np.abs(options - true) - np.abs(train[baseline] - true)
        for key, (estimate, proposed) in rules.items():
            asked = np.zeros(estimate.shape, bool)
            total = []
            for group in partition:
                for j in ZOOM_INDICES:
                    asked[group, j] = ranked(estimate[group, j], budget, food[group, j])
                valid = asked[group] & coin[group]
                delta_fold = np.where(valid[..., None], delta[group], 0.)
                total.append(float((delta_fold / target.mean(0)).mean()))
            change = np.where((asked & coin)[..., None], delta, 0.)
            original = change[:, 2].mean(0)
            physical = change[:, ZOOM_INDICES].sum((0, 1)) / food[:, ZOOM_INDICES].sum()
            rule = {'ranking': key, 'fraction': fraction, 'folds': total, 'corrected_mean_ml_g': physical.tolist(),
                    'original_mean_ml_g': original.tolist(), 'original_mape_delta': (100 * (change[:, 2] / target).mean(0)).tolist(),
                    'eligible': bool(sum(v < 0. for v in total) >= 2 and (physical <= 0.).all() and (original <= 0.).all()
                                and (change[:, 2] / target).mean(0).max() <= 0.),
                    'cutoff': float(np.quantile(estimate[food], 1. - budget, method='higher'))}
            tries.append((rule, proposed, output))
    best = min((k for k in tries if k[0]['eligible']), key=lambda k: (k[0]['corrected_mean_ml_g'] / target.mean(0)).mean(), default=None)
    return best, [k[0] for k in tries]


def run():
    rows, _, proofs = marker.original.read_manifest()
    protocol = read_json(marker.OUTPUT / 'protocol.json')
    folds = marker.original.splits(rows)
    if folds.tolist() != protocol['folds'] or [r['specimen_id'] for r in rows] != protocol['specimens']:
        raise ValueError('Expected the same signed outer-fold specimen IDs.')
    names = np.array([r['food_class'] for r in rows])
    _, group = np.unique(names, return_inverse=True)
    category_angle = np.column_stack((np.eye(group.max() + 1)[group], [r['view'] == 'top' for r in rows]))
    y = np.asarray([[float(r['volume_ml']), float(r['mass_g'])] for r in rows])
    bank, food, coin, contour = measure(rows)
    forecasts, requests, choices, control = {}, {}, [], {}
    for outer in np.unique(folds):
        fit, held = (np.flatnonzero(folds != outer), np.flatnonzero(folds == outer))
        train, x, groups = crossout(fit, folds, bank, y, names, category_angle, coin, contour)
        query, query_x = fit_readouts(fit, held, bank, y, names, category_angle, coin, contour)
        for name in (*COUNTS, 'coin-box'):
            control.setdefault(name, np.full((*food.shape, 2), np.nan))[held] = query[name]
        for baseline in COUNTS:
            for budget in BUDGETS:
                recipe = f'{baseline}-{budget:g}'
                best, trials = select(train, x, groups, y[fit], food[fit], coin[fit], query, query_x, budget, baseline)
                choices.append({'outer_fold': int(outer), 'recipe': recipe, 'selected': best[0] if best else None, 'trials': trials})
                asked = np.zeros(food[held].shape, dtype=bool)
                prediction = query[baseline].copy()
                if best:
                    rule, score, candidate = best
                    asked = (score >= rule['cutoff']) & food[held]
                    prediction[asked & coin[held]] = candidate[asked & coin[held]]
                forecasts.setdefault(recipe, np.full((*food.shape, 2), np.nan))[held] = prediction
                requests.setdefault(recipe, np.zeros(food.shape, bool))[held] = asked
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'protocol.json'
    atomic_json(lock, {**proofs, 'source_sha256': sha256(__file__), 'prior_protocol_sha256': sha256(marker.OUTPUT / 'protocol.json'),
                'specimens': [r['specimen_id'] for r in rows], 'budgets': BUDGETS, 'folds': folds.tolist(),
                'source_views_per_object': 1, 'choices': choices, 'test_evaluations': 0})
    compare = {}
    ledger = OUTPUT / 'predictions.csv'
    with ledger.open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('specimen_id', 'fold', 'reference_mode', 'zoom', 'asked', 'coin_and_food_visible',
                         'true_ml', 'true_g', 'predicted_ml', 'predicted_g'))
        for name, data in {**control, **forecasts}.items():
            if not np.isfinite(data).all():
                raise ValueError('A held fold is missing estimates.')
            starting = control['class-median' if name.startswith('class-median') else 'frame']
            error = np.abs(data - y[:, None])
            delta = error - np.abs(starting - y[:, None])
            asked = requests.get(name, np.full(food.shape, name == 'coin-box', dtype=bool))
            compare[name] = {}
            for j in ZOOM_INDICES:
                active = food[:, j]
                indices = np.flatnonzero(active)
                draw = np.random.default_rng(7).choice(indices, (5000, len(indices)), replace=True)
                compare[name][str(marker.ZOOMS[j])] = {'cases': int(active.sum()), 'requested': int((active & asked[:, j]).sum()),
                    'full_references': int((active & asked[:, j] & coin[:, j]).sum()), 'mae_ml_g': error[active, j].mean(0).tolist(),
                    'change_ml_g': delta[active, j].mean(0).tolist(), 'change_ci95_ml_g': np.quantile(delta[draw, j].mean(1), (.025, .975), axis=0).T.tolist(),
                    'mape_pct': (100 * (error[active, j] / y[active]).mean(0)).tolist()}
                for i in indices:
                    writer.writerow((rows[i]['specimen_id'], folds[i], name, marker.ZOOMS[j], int(asked[i, j]), int(coin[i, j]), *y[i], *data[i, j]))
    atomic_json(OUTPUT / 'results.json', {'protocol_sha256': sha256(lock), 'ledger_sha256': sha256(ledger),
                'comparison': compare, 'test_evaluations': 0})
    print({n: row['1.0'] for n, row in compare.items()}, flush=True)


if __name__ == '__main__':
    run()
