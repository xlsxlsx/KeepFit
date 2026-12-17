"""Test a single-view geometry kernel that shrinks within-specimen view noise."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_moge_capacity as matched
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_dense_features import OUTPUT as GEOMETRY, WEIGHT_SHA256
from .metafood3d_v2_seed7_moge3_dense_compare import OUTPUT as PRIOR
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = matched.ROOT / 'metafood3d-v2-seed7-moge3-view-noise-v1'
CONTROL = 'ordinary'
ANCHOR = PRIOR / 'dense3-over-base2.csv'
VARIANTS = {'diagonal-light': ('diag', .35), 'diagonal-strong': ('diag', .75),
            'covariance-light': ('full', .35), 'covariance-strong': ('full', .75)}
SCALE_POWERS = [0.] * 12 + [1.] * 6 + [3., 2., 3., 2., 0.]
CONTROL_ENTRY = 'moge3-dense-1225'
COVARIANCE_RIDGE = .10
FOLD_VARIATION_PENALTY = .40


def normalize_geometry(values, center, spread):
    return ((values - center) / spread).clip(-5., 5.)


def covariance_rows(values):
    return values.T @ values / len(values)


def protected_operators(fit_values):
    count, views, dimensions = fit_values.shape
    if views != VIEWS or dimensions != len(SCALE_POWERS):
        raise ValueError('Expected all views of original training objects only.')
    q = np.quantile(fit_values.reshape(-1, dimensions), (.05, .50, .95), axis=0).astype(np.float32)
    spread = ((q[2] - q[0]) / 3.2897).clip(.025)
    x = normalize_geometry(fit_values, q[1], spread).astype(np.float64)
    object_means = x.mean(1)
    within = covariance_rows((x - object_means[:, None]).reshape(count * views, dimensions))
    between = covariance_rows(object_means - object_means.mean(0))
    direction = np.asarray(SCALE_POWERS) / spread
    direction /= np.linalg.norm(direction)
    protected = np.outer(direction, direction)
    orthogonal = np.eye(dimensions) - protected
    # Estimate the view-noise fraction in the nuisance subspace only.
    view_cov = orthogonal @ within @ orthogonal
    full_cov = orthogonal @ (within + between) @ orthogonal
    regularizer = COVARIANCE_RIDGE * float(np.trace(full_cov)) / dimensions
    eig, basis = np.linalg.eigh(full_cov + max(regularizer, .01) * np.eye(dimensions))
    inv_sqrt = (basis * eig ** -.5) @ basis.T
    raw = {'full': inv_sqrt @ view_cov @ inv_sqrt,
           'diag': np.diag(view_cov.diagonal() / (full_cov.diagonal() + max(regularizer, .01)))}
    transforms = {}
    evidence = {}
    for name, (mode, proportion) in VARIANTS.items():
        noise = orthogonal @ raw[mode] @ orthogonal
        noise = .5 * (noise + noise.T)
        fractions, axes = np.linalg.eigh(noise)
        if fractions.min() < -1.e-8 or fractions.max() > 1. + 1.e-8:
            raise ValueError('View-noise fraction left the unit interval.')
        confidence = 1. - proportion * fractions.clip(0., 1.)
        transform = (axes * np.sqrt(confidence)) @ axes.T
        if not np.allclose(transform @ direction, direction, rtol=0., atol=1.e-12):
            raise ValueError('A view-noise transform changed the protected scale projection.')
        transforms[name] = transform
        evidence[name] = {'view_noise_fraction_min_median_max': np.quantile(fractions, (0., .5, 1.)).tolist(),
                          'retained_within_trace_fraction': float(np.trace(transform @ within @ transform) / np.trace(within)),
                          'retained_between_trace_fraction': float(np.trace(transform @ between @ transform) / np.trace(between)),
                          'maximum_scale_drift': float(np.abs(transform @ direction - direction).max())}
    return q[1], spread, transforms, evidence


def geometry_similarity(left, right):
    dot = left @ right.T / left.shape[1]
    distance = (np.square(left).mean(1, keepdims=True) + np.square(right).mean(1) - 2. * dot).clip(0.)
    return .25 * dot + np.exp(-.65 * distance)


def forecasts(data, rgb, outline, geometry, fit, query, labels):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Geometry kernel fitting requires original training objects and disjoint queries.')
    fit_rgb, query_rgb = matched.visual_kernel(rgb, fit, query)
    fit_outline, query_outline = matched.physical_kernel(outline, fit, query)
    fit_common, query_common = fit_rgb + .4 * fit_outline, query_rgb + .4 * query_outline
    kernels = {CONTROL: matched.physical_kernel(geometry, fit, query)}
    center, spread, adjustments, evidence = protected_operators(geometry[fit])
    fitted = np.median(normalize_geometry(geometry[fit], center, spread), axis=1)
    held = normalize_geometry(geometry[query], center, spread).reshape(len(query) * VIEWS, -1)
    # Query rows stay flattened. Only fitting objects contribute their within-object covariance and prototypes.
    for name, transform in adjustments.items():
        fit_x = fitted @ transform
        query_x = held @ transform
        kernels[name] = geometry_similarity(fit_x, fit_x), geometry_similarity(query_x, fit_x)
    result = {}
    for name, (fit_kernel, query_kernel) in kernels.items():
        predictions, _ = matched.readout(fit_common + matched.GEO_WEIGHT * fit_kernel,
                                         query_common + matched.GEO_WEIGHT * query_kernel, labels[fit])
        result[name] = np.expm1(predictions.clip(0., 9.3)).reshape(len(query), VIEWS, 2)
    return result, evidence


def select(data, oof):
    anchor = oof[CONTROL]
    truth = data.targets[data.train, None].astype(np.float64)
    scale = np.mean(truth, axis=(0, 1))
    error = np.abs(anchor - truth).mean(1)
    fold_positions = [np.searchsorted(data.train, held) for _, held in data.folds(matched.SEED)]
    records = {CONTROL: {'strength': [0., 0.], 'objective': float((error.mean(0) / scale).mean())}}
    for name in VARIANTS:
        grid = []
        for intensity in matched.STRENGTHS:
            updated = matched.transfer(anchor, anchor, oof[name], intensity)
            errors = np.abs(updated - truth).mean(1)
            by_fold = np.stack([(errors - error)[indices].mean(0) for indices in fold_positions])
            mae = errors.mean(0)
            objective = mae + FOLD_VARIATION_PENALTY * by_fold.std(0)
            grid.append({'strength': float(intensity), 'mae': mae.tolist(), 'objective': objective.tolist(),
                         'fold_changes': by_fold.tolist()})
        columns = np.asarray([row['objective'] for row in grid])
        chosen = columns.argmin(0)
        records[name] = {'strength': matched.STRENGTHS[chosen].tolist(),
                         'objective': float((columns.min(0) / scale).mean()), 'grid': grid}
    return min(records, key=lambda name: records[name]['objective']), records


def run(args):
    data = Development.load(matched.PREPARED)
    original = read_json(PRIOR / 'results.json')
    earlier_protocol = read_json(PRIOR / 'training-lock.json')
    if (original['dataset'] != data.fingerprint or original['seed'] != matched.SEED
            or original['training_lock_sha256'] != sha256(PRIOR / 'training-lock.json')
            or original['candidates']['dense3-over-base2']['ledger_sha256'] != sha256(ANCHOR)):
        raise ValueError('The original 27.142714% incumbent or calibration protocol changed.')
    geometry, stamp = matched.checked_moge(args.geometry, data, WEIGHT_SHA256)
    if stamp['tokens'] != 1225 or stamp != earlier_protocol['moge3_dense']:
        raise ValueError('The geometry must match the archived native MoGe-3 features exactly.')
    rgb, outline, dino_hash = matched.rgb_inputs(data)
    labels = np.zeros((len(data.objects), 2), dtype=np.float64)
    labels[data.train] = np.log1p(data.targets[data.train])
    args.output.mkdir(parents=True, exist_ok=False)
    oof = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in (CONTROL, *VARIANTS)}
    proof = []
    for fit, held in data.folds(matched.SEED):
        predicted, evidence = forecasts(data, rgb, outline, geometry, fit, held, labels)
        ids = np.searchsorted(data.train, held)
        for name, values in predicted.items():
            if np.isfinite(oof[name][ids]).any():
                raise ValueError('A training specimen occurred in multiple held folds.')
            oof[name][ids] = values
        proof.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist(), 'noise_metrics': evidence})
        print(f'Training specimen fold {len(proof)}/5 completed.', flush=True)
    if any(not np.isfinite(value).all() for value in oof.values()):
        raise ValueError('Missing out-of-fold geometry estimates.')
    scores = {name: metrics(data, values, data.train) for name, values in oof.items()}
    if not np.isclose(scores[CONTROL]['selection_score'], earlier_protocol['oof'][CONTROL_ENTRY]['selection_score'],
                      rtol=0., atol=2.e-9):
        raise ValueError('The ordinary 1225-token control does not replay on training folds.')
    winner, records = select(data, oof)
    oof_path = args.output / 'training-oof.npz'
    np.savez(oof_path, ids=data.train, **oof)
    lock = {'dataset': data.fingerprint, 'seed': matched.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'readout_sha256': sha256(Path(matched.__file__)),
            'geometry_sha256': stamp['features_sha256'], 'dino_sha256': dino_hash, 'outline_sha256': sha256(matched.FOREGROUND),
            'anchor_sha256': sha256(ANCHOR), 'oof_sha256': sha256(oof_path), 'folds': proof, 'oof_metrics': scores,
            'winner': winner, 'oof_choices': records, 'protected_scale_powers': SCALE_POWERS,
            'variation_penalty': FOLD_VARIATION_PENALTY, 'covariance_ridge': COVARIANCE_RIDGE, 'variants': VARIANTS}
    lock_path = args.output / 'training-lock.json'
    atomic_json(lock_path, lock)

    predictions, evidence = forecasts(data, rgb, outline, geometry, data.train, data.val, labels)
    baseline_path = PRIOR / f'{CONTROL_ENTRY}.csv'
    if sha256(baseline_path) != original['candidates'][CONTROL_ENTRY]['ledger_sha256']:
        raise ValueError('Archived original 1225-token predictions changed.')
    archived = open_ledger(baseline_path, data)
    if not np.array_equal(predictions[CONTROL], archived):
        raise ValueError('The ordinary MoGe-3 geometry predictions do not replay on development.')
    incumbent = open_ledger(ANCHOR, data)
    winning_prediction = matched.transfer(incumbent, archived, predictions[winner], records[winner]['strength'])
    candidates = {'anchor': (incumbent, incumbent), 'locked': (winning_prediction, incumbent),
                  **{name: (values, archived) for name, values in predictions.items()}}
    results = {}
    for name, (values, reference) in candidates.items():
        path = args.output / f'{name}.csv'
        score = metrics(data, values, data.val)
        save_predictions(path, data, values, data.val)
        results[name] = {'metrics': score, 'ledger_sha256': sha256(path), 'paired': paired(data, reference, values)}
        print(f'{name}: {score["selection_score"]:.8%}', flush=True)
    atomic_json(args.output / 'results.json', {'dataset': data.fingerprint, 'seed': matched.SEED,
                'images_per_prediction': 1, 'test_evaluations': 0, 'winner': winner, 'strength': records[winner]['strength'],
                'training_lock_sha256': sha256(lock_path), 'ordinary_exact_replay': True,
                'all_training_noise_metrics': evidence, 'candidates': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--geometry', type=Path, default=GEOMETRY)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
