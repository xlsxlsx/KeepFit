"""Use nested training-only hull error forecasts to gate per-image geometry corrections."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape as shape
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase3_view_kernel import ANCHOR, strong_reference
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = shape.common.ROOT / 'metafood3d-v2-phase4-shape-trust-v1'
GEOMETRY_ARMS = ('hull', 'hull-appearance', 'ellipsoid')
RISK_LEVELS = (.25, .50, .75, 1.)
DIRECTIONS = ('both', 'up', 'down')
STRENGTHS = (.125, .25, .5, .75, 1.)
SEED = shape.common.SEED


def features(outline, geometry, size):
    return np.concatenate((outline[..., :9], shape.shape_inputs(geometry), size,
                           (size[..., 0] - size[..., 1])[..., None], (size[..., 1] - size[..., 3])[..., None]), axis=-1)


def risk_fit(x, y):
    matrix = x.reshape(-1, x.shape[-1])
    response = np.log1p(y.ravel())
    mean = matrix.mean(0)
    scale = matrix.std(0).clip(.025)
    z = ((matrix - mean) / scale).clip(-5., 5.)
    g = z.T @ z
    g.flat[::len(g) + 1] += .1 * len(z)
    beta = np.linalg.solve(g, z.T @ (response - response.mean()))
    return mean, scale, beta


def risk_score(state, x):
    mean, scale, beta = state
    return ((x - mean) / scale).clip(-5., 5.) @ beta


def fold_split(data, ids):
    # Balance classes in each of three inner folds using one stable object-level order.
    rng = np.random.default_rng(SEED)
    labels = data.classes[ids]
    groups = np.concatenate([rng.permutation(ids[labels == c]) for c in np.unique(labels)])
    return [(np.setdiff1d(ids, held), held) for held in (groups[j::3] for j in range(3))]


def inner_size(data, rgb, outline, geometry, labels, fit):
    sizes = np.full((len(fit), VIEWS, 4), np.nan)
    evidence = []
    for tr, held in fold_split(data, fit):
        _, values = shape.forecasts(data, rgb, outline, geometry, labels, tr, held)
        sizes[np.searchsorted(fit, held)] = values
        evidence.append({'fit': tr.tolist(), 'held': held.tolist()})
    if not np.isfinite(sizes).all():
        raise ValueError('Incomplete nested estimates of observed training specimen geometry.')
    return sizes, evidence


def fit_and_score(data, rgb, outline, geometry, labels, fit, query, queried_size):
    sizes, proof = inner_size(data, rgb, outline, geometry, labels, fit)
    bank = features(outline[fit], geometry[fit], sizes)
    physical_error = np.abs(sizes[..., 3] - labels[fit, 1, None])
    model = risk_fit(bank, physical_error)
    query_bank = features(outline[query], geometry[query], queried_size)
    fit_risk = risk_score(model, bank)
    risk = risk_score(model, query_bank)
    limits = np.quantile(fit_risk, RISK_LEVELS[:-1])
    accepted = risk[..., None] <= np.r_[limits, np.inf]
    return risk, accepted, physical_error, proof, limits.tolist()


def grids(data, oof, accepted, strong, slots, strongest_energy):
    y = data.targets[data.train, None].astype(np.float64)
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(SEED)]
    slot_index = np.arange(len(data.train))[:, None], slots
    control = oof[shape.CONTROL]
    wins, tables = [], []
    for dim in range(2):
        truth = y[..., dim]
        options = [{'arm': shape.CONTROL, 'strength': 0., 'eligible': True, 'worst': 0.}]
        for arm in GEOMETRY_ARMS:
            delta = (np.log1p(oof[arm][..., dim]) - np.log1p(control[..., dim])).clip(-.50, .50)
            for column, quantile in enumerate(RISK_LEVELS):
                for direction in DIRECTIONS:
                    direction_mask = {'both': np.ones_like(delta, dtype=bool), 'up': delta > 0., 'down': delta < 0.}[direction]
                    gate = accepted[..., column] & direction_mask
                    signal = delta * gate
                    for strength in STRENGTHS:
                        refs = {'control': (control[..., dim], signal), 'strong': (strong[..., dim], signal)}
                        if dim == 1:
                            refs['strongest-energy'] = (strongest_energy, signal[slot_index])
                        evidence = {}
                        for name, (baseline, shift) in refs.items():
                            pred = np.expm1((np.log1p(baseline) + strength * shift).clip(0.))
                            diff = (np.abs(pred - truth) - np.abs(baseline - truth)).mean(1)
                            series = np.array([diff[fold].mean() for fold in folds])
                            evidence[name] = {'mae_change': float(diff.mean()), 'fold_wins': int((series < 0.).sum()),
                                              'fold_changes': series.tolist()}
                        eligible = all(x['mae_change'] < 0. and x['fold_wins'] >= 4 for x in evidence.values())
                        options.append({'arm': arm, 'risk_column': column, 'risk_limit_fraction': quantile,
                                        'direction': direction, 'strength': strength, 'evidence': evidence,
                                        'eligible': eligible, 'worst': max(x['mae_change'] for x in evidence.values()),
                                        'training_correction_fraction': float(gate.mean())})
        wins.append(min((x for x in options if x['eligible']), key=lambda x: x['worst']))
        tables.append(options)
    return wins, tables


def run(stage, output):
    data = Development.load(shape.common.PREPARED)
    rgb, outline, _ = shape.common.rgb_inputs(data)
    geometry, _ = shape.common.checked_moge(shape.DENSE, data, shape.WEIGHT_SHA256)
    labels, _ = shape.point_targets(data)
    parent_lock_path, parent_predictions_path = (shape.OUTPUT / f for f in ('training-lock.json', 'training-oof.npz'))
    parent_lock = read_json(parent_lock_path)
    parent_plan_path = shape.OUTPUT / 'plan.json'
    parent_plan = read_json(parent_plan_path)
    if (parent_lock['oof_sha256'] != sha256(parent_predictions_path) or parent_lock['plan_sha256'] != sha256(parent_plan_path)
            or parent_plan['source_sha256'] != sha256(shape.__file__) or parent_plan['dataset'] != data.fingerprint):
        raise ValueError('The frozen parent-fold geometry estimates changed.')
    strong, slots, energy, proof = strong_reference(data)
    plan = {'source_sha256': sha256(__file__), 'seed': SEED, 'dataset': data.fingerprint, 'test_evaluations': 0,
            'images_per_prediction': 1, 'risk_label': 'absolute error of fitted log convex hull volume',
            'risk_cutoffs': list(RISK_LEVELS), 'strengths': list(STRENGTHS), 'directions': list(DIRECTIONS),
            'strong_reference': proof, 'parent_plan_sha256': sha256(parent_plan_path),
            'parent_results_sha256': sha256(parent_lock_path), 'parent_oof_sha256': sha256(parent_predictions_path)}
    plan_path, lock_path, archive_path = (output / f for f in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
        with np.load(parent_predictions_path, allow_pickle=False) as cache:
            np.testing.assert_array_equal(cache['ids'], data.train)
            np.testing.assert_array_equal(cache['frames'], data.view_indices[data.train])
            oof = {name: cache[name] for name in shape.ARMS}
            all_size = cache['predicted_log_geometry']
        risk = np.full(all_size.shape[:2], np.nan)
        accepted = np.zeros((*risk.shape, len(RISK_LEVELS)), dtype=bool)
        folds = []
        for i, (fit, held) in enumerate(data.folds(SEED), 1):
            positions = np.searchsorted(data.train, held)
            signed, allowed, _, inner, limits = fit_and_score(data, rgb, outline, geometry, labels, fit, held, all_size[positions])
            risk[positions], accepted[positions] = signed, allowed
            folds.append({'fit': fit.tolist(), 'held': held.tolist(), 'risk_score_cutoffs': limits, 'inner_folds': inner})
            print(f'Hull risk fold {i}/5 complete.', flush=True)
        if not np.isfinite(risk).all():
            raise ValueError('Incomplete held risk scores.')
        best, tested = grids(data, oof, accepted, strong, slots, energy)
        residual = np.abs(all_size[..., 3] - labels[data.train, 1, None])
        np.savez_compressed(archive_path, ids=data.train, frames=data.view_indices[data.train], risk=risk,
                            masks=accepted, log_hull_error=residual)
        result = {'plan_sha256': sha256(plan_path), 'risk_oof_sha256': sha256(archive_path), 'folds': folds,
                  'test_evaluations': 0, 'development_evaluations': 0, 'trials': tested, 'selected': best,
                  'hull_error_under_cutoffs': [float(residual[accepted[..., j]].mean()) for j in range(len(RISK_LEVELS))],
                  'accepted_fraction': accepted.mean((0, 1)).tolist()}
        atomic_json(lock_path, result)
        print('Locked:', [(r['arm'], r['strength']) for r in best], flush=True)
        return

    lock = read_json(lock_path)
    if (read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path)
            or lock['risk_oof_sha256'] != sha256(archive_path)):
        raise ValueError('The fixed two-stage training protocol does not replay.')
    if not any(endpoint['strength'] for endpoint in lock['selected']):
        print('Development evaluation skipped because the training gate selected zero.', flush=True)
        return
    if (output / 'results.json').exists():
        raise FileExistsError(output / 'results.json')
    values, sizes = shape.forecasts(data, rgb, outline, geometry, labels, data.train, data.val)
    _, accepted, _, _, limits = fit_and_score(data, rgb, outline, geometry, labels, data.train, data.val, sizes)
    original = open_ledger(ANCHOR, data)
    result = original.copy()
    for j, endpoint in enumerate(lock['selected']):
        if not endpoint['strength']:
            continue
        delta = (np.log1p(values[endpoint['arm']][..., j]) - np.log1p(values[shape.CONTROL][..., j])).clip(-.50, .50)
        direction = endpoint['direction']
        allow = {'both': np.ones_like(delta, dtype=bool), 'up': delta > 0., 'down': delta < 0.}[direction]
        masked = delta * accepted[..., endpoint['risk_column']] * allow
        changed = masked != 0.
        result[..., j][changed] = np.expm1((np.log1p(original[..., j][changed]) + endpoint['strength'] * masked[changed]).clip(0.))
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    final = {'metrics': metrics(data, result, data.val), 'baseline': metrics(data, original, data.val),
             'paired': paired(data, original, result), 'fit_risk_score_cutoffs': limits,
             'plan_sha256': sha256(plan_path), 'training_lock_sha256': sha256(lock_path), 'ledger_sha256': sha256(ledger),
             'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(output / 'results.json', final)
    print(f"Locked development composite {final['metrics']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
