"""Suppress same-object view effects using ordered pairs from original training RGBs."""

import argparse
from pathlib import PurePosixPath
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from . import metafood3d_v2_phase5_unidepth_reference as incumbent
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase5-view-rank-v1'
LAGS = (1, 3, 5, 9)
RANK_WIDTH = 40
NEIGHBORS = 20
ARMS = ('direct', 'unordered', 'ordered', 'ordered-geometry')
STRENGTHS = (0., .0625, .125, .25, .5, .75, 1.)


def validate_training_order(data):
    for i in data.train:
        positions = []
        for view in data.objects[i]['views']:
            match = re.search(r'([0-9]+)$', PurePosixPath(view).stem)
            if match is None:
                raise ValueError(f'Cannot recover original training view order for {view}.')
            positions.append(int(match.group(1)))
        if np.any(np.diff(positions) <= 0):
            raise ValueError('Original known training render order is not strictly increasing.')


def render_features(visual, outline, geometry):
    rng = np.random.default_rng(common.SEED)
    observed = np.concatenate((outline[..., :16], geometry), axis=-1)
    projected = []
    for block in visual:
        matrix = rng.standard_normal((block.shape[-1], RANK_WIDTH)).astype(np.float32)
        projected.append(common.unit(block) @ matrix)
    return observed, np.concatenate((observed, *projected), axis=-1)


def scaled(x, fit):
    fitting = x[fit].reshape(-1, x.shape[-1])
    median = np.median(fitting, axis=0)
    width = fitting.std(0).clip(.025)
    return ((x - median) / width).clip(-5., 5.).astype(np.float64)


def rank_weights(z, panels):
    # Adjacent and wider pairs both inform the fit. No cyclic endpoint or fixed physical angle is assumed.
    steps = [z[:, lag:] - z[:, :-lag] for lag in LAGS]
    signs = [panels[:, lag:] - panels[:, :-lag] for lag in LAGS]
    x = np.concatenate(steps, axis=1).reshape(-1, z.shape[-1])
    y = np.concatenate(signs, axis=1).reshape(-1, panels.shape[-1])
    parts = []
    for delta in y.T:
        reliable = (np.abs(delta) / .12).clip(0., 1.)
        signed = x * np.sign(delta)[:, None]
        normalizer = reliable.sum()

        def objective(coef):
            margin = signed @ coef
            value = np.logaddexp(0., -margin) @ reliable / normalizer + .035 * coef @ coef
            grad = -(signed.T @ (reliable * expit(-margin))) / normalizer + .07 * coef
            return value, grad

        result = minimize(objective, np.zeros(z.shape[-1]), jac=True, method='L-BFGS-B',
                          options={'maxiter': 65, 'ftol': 1.e-9})
        if not result.success:
            raise RuntimeError(f'Paired ordinal estimator did not converge: {result.message}')
        direction = x @ result.x
        factor = np.dot(direction, delta) / max(np.dot(direction, direction), 1.e-9)
        parts.append(result.x * np.clip(factor, 0., 2.))
    return np.column_stack(parts)


def centered_weights(x, outcome):
    a = (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
    y = (outcome - outcome.mean(1, keepdims=True)).reshape(-1, outcome.shape[-1])
    gram = a.T @ a
    gram.flat[::len(gram) + 1] += .05 * len(a)
    return np.linalg.solve(gram, a.T @ y)


def predict(data, bank, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Ordered-pair supervision may only come from fitted training specimens.')
    visual, outline, geometry, banks = bank
    query = np.r_[fit, held]
    appearance_fit, appearance_query = common.visual_kernel(visual, fit, query)
    o, p = common.physical_kernel(outline, fit, query)
    a, b = common.physical_kernel(geometry, fit, query)
    target = np.log1p(data.targets[fit].astype(np.float64))
    combined = common.readout(appearance_fit + .4 * o + .3 * a,
                              appearance_query + .4 * p + .3 * b, target)[0].reshape(len(query), VIEWS, 2)
    matching = appearance_query[len(fit) * VIEWS:]
    donor = np.argpartition(-matching, NEIGHBORS - 1, axis=1)[:, :NEIGHBORS]
    similarity = np.take_along_axis(matching, donor, axis=1)
    weights = softmax(6. * (similarity - similarity.max(1, keepdims=True)), axis=1)
    pooled_training = combined[:len(fit)]
    result = {'direct': combined[len(fit):]}
    diagnostics = {}
    for name, features in zip(ARMS[1:], (banks[1], banks[1], banks[0]), strict=True):
        z = scaled(features, fit)
        operation = centered_weights if name == 'unordered' else rank_weights
        coef = operation(z[fit], pooled_training)
        train_scores = np.median(z[fit] @ coef, axis=1)
        null = (weights[..., None] * train_scores[donor]).sum(1).reshape(len(held), VIEWS, 2)
        held_score = z[held] @ coef
        delta = (held_score - null).clip(-.50, .50)
        result[name] = result['direct'] - delta
        direction = np.sign(np.diff(held_score, axis=1))
        compared = np.sign(np.diff(result['direct'], axis=1))
        score = ((direction == compared) & (compared != 0.)).sum((0, 1)) / (compared != 0.).sum((0, 1)).clip(1)
        diagnostics[name] = {'sign_agreement': score.tolist(), 'mean_absolute_log_offset': np.abs(delta).mean((0, 1)).tolist()}
    return {k: np.expm1(v.clip(0., 9.3)) for k, v in result.items()}, diagnostics


def select(data, oof, strong, slots, energy):
    y = data.targets[data.train, None]
    exact = np.arange(len(slots))[:, None], slots
    folds = [np.searchsorted(data.train, h) for _, h in data.folds(common.SEED)]
    chosen, grids = [], []
    for end in range(2):
        records = []
        before = oof['direct'][..., end]
        for arm in ARMS[1:]:
            after = oof[arm][..., end]
            for weight in STRENGTHS:
                refs = {'matched': (before, before, after), 'strong': (strong[..., end], before, after),
                        'signed_views': (strong[..., 0][exact] if end == 0 else energy, before[exact], after[exact])}
                scores = {}
                for key, (p, a, b) in refs.items():
                    revised = common.transfer(p, a, b, weight) if weight else p
                    change = (np.abs(revised - y[..., end]) - np.abs(p - y[..., end])).mean(1)
                    by_fold = [float(change[f].mean()) for f in folds]
                    scores[key] = {'change': float(change.mean()), 'fold_delta': by_fold, 'wins': sum(x < 0. for x in by_fold)}
                eligible = not weight or all(s['change'] < 0. and s['wins'] >= 4 for s in scores.values())
                records.append({'arm': arm, 'strength': weight, 'eligible': eligible, 'evidence': scores,
                                'worst': max(s['change'] for s in scores.values())})
        chosen.append(min((m for m in records if m['eligible']), key=lambda x: x['worst']))
        grids.append(records)
    return chosen, grids


def run(args):
    data = Development.load(common.PREPARED)
    validate_training_order(data)
    visual, outline, dino_hash = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = visual, outline, geometry, render_features(visual, outline, geometry)
    strong, slots, energy = incumbent.updated_reference(data)
    output = args.output
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'source_sha256': sha256(__file__), 'dino_sha256': dino_hash,
            'moge_sha256': stamp['features_sha256'], 'outline_sha256': sha256(common.FOREGROUND),
            'anchor_sha256': sha256(incumbent.ANCHOR), 'training_pair_lags': list(LAGS), 'calibration_neighbors': NEIGHBORS,
            'images_per_prediction': 1, 'test_evaluations': 0, 'training_uses_original_order': True,
            'query_uses_view_order_or_other_images': False}
    plan_path, lock, pack = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
        panels = {mode: np.full((len(data.train), VIEWS, 2), np.nan) for mode in ARMS}
        details = []
        for fit, held in data.folds(common.SEED):
            forecast, proof = predict(data, bank, fit, held)
            for mode, value in forecast.items():
                panels[mode][np.searchsorted(data.train, held)] = value
            details.append({'fit': fit.tolist(), 'held': held.tolist(), 'diagnostics': proof})
            print(f'Ordered rank fold {len(details)}/5.', flush=True)
        if not all(np.isfinite(p).all() for p in panels.values()):
            raise ValueError('Incomplete original training RGBs.')
        chosen, grid = select(data, panels, strong, slots, energy)
        np.savez_compressed(pack, ids=data.train, frames=data.view_indices[data.train], slots=slots, **panels)
        scores = {mode: np.abs(p - data.targets[data.train, None]).mean((0, 1)).tolist() for mode, p in panels.items()}
        atomic_json(lock, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(pack), 'choices': chosen, 'grid': grid,
                          'folds': details, 'mae_ml_kcal': scores, 'development_evaluations': 0, 'test_evaluations': 0})
        print(scores, [(p['arm'], p['strength']) for p in chosen], flush=True)
        return

    rules = read_json(lock)
    if read_json(plan_path) != plan or rules['plan_sha256'] != sha256(plan_path) or rules['oof_sha256'] != sha256(pack):
        raise ValueError('The ranked single-view selection is not verified.')
    if not any(r['strength'] for r in rules['choices']):
        print('Training selected zero ordered correction.', flush=True)
        return
    result = output / 'results.json'
    if result.exists():
        raise FileExistsError(result)
    forecast, _ = predict(data, bank, data.train, data.val)
    reference = open_ledger(incumbent.ANCHOR, data)
    values = reference.copy()
    for end, rule in enumerate(rules['choices']):
        if rule['strength']:
            values[..., end] = common.transfer(reference[..., end], forecast['direct'][..., end],
                                               forecast[rule['arm']][..., end], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, values, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), values)
    report = {'baseline': metrics(data, reference, data.val), 'candidate': metrics(data, values, data.val),
              'paired': paired(data, reference, values), 'ledger_sha256': sha256(ledger),
              'training_lock_sha256': sha256(lock), 'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(result, report)
    print(f"Locked ordered-view composite {report['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(parser.parse_args())
