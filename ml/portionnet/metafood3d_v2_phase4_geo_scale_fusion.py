"""Fuse independently calibrated single-image scale estimates with held residual covariance."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape as shape
from . import metafood3d_v2_phase4_shape_surface as prior
from . import metafood3d_v2_seed7_depthpro_compare as depth_archive
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase3_nested_readout import subfolds
from .metafood3d_v2_phase3_patch_distribution import numeric_kernel
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = shape.common.ROOT / 'metafood3d-v2-phase4-geo-scale-fusion-v1'
ARMS = ('direct', 'silhouette', 'moge', 'depthpro', 'equal', 'global', 'adaptive')
STRENGTHS = (0., .0625, .125, .25, .50, .75, 1.)
WEIGHTS = np.array([(a, b, 10 - a - b) for a in range(11) for b in range(11 - a)]) / 10.
SECOND_MOMENTS = np.einsum('ai,aj->aij', WEIGHTS, WEIGHTS).reshape(len(WEIGHTS), -1)


def gather(bank, objects, slots, depth):
    idx = objects[:, None], slots
    rgb, outline, geometry = bank
    o, g = outline[idx], geometry[idx]
    proxies = np.stack((.5 * o[..., 0], .5 * g[..., 19], .5 * depth[..., 2]), axis=-1)
    invariant = shape.shape_inputs(g)
    scales = (o[..., :16], g, depth)
    confidence = np.concatenate((o[..., [3, 5, 9, 10, 11, 12]], g[..., [0, 1, 11]], depth[..., -1:],
                                 proxies[..., 1:] - proxies[..., :1], proxies[..., 2:] - proxies[..., 1:2]),
                                axis=-1)
    return [x[idx] for x in rgb], o, g, invariant, scales, proxies, confidence


def read(gram, cross, targets):
    estimate, _ = shape.common.readout(gram, cross, targets)
    return estimate


def calibrate(train, query, log_size):
    """Use a separate shape/size model for each image-derived scale channel."""
    _, _, _, invariants, blocks, proxies, _ = train
    _, _, _, query_invariants, query_blocks, query_proxies, _ = query
    invariant_gram, invariant_cross = numeric_kernel(invariants, query_invariants)
    fits = []
    for channel, (a, b) in enumerate(zip(blocks, query_blocks, strict=True)):
        gram, cross = numeric_kernel(a, b)
        own = proxies[..., channel]
        held = query_proxies[..., channel].reshape(-1)
        # The fixed physical term preserves extrapolation. Fit the calibration residual.
        residual = log_size - np.median(own, axis=1)
        adjusted = held + read(gram + .25 * invariant_gram, cross + .25 * invariant_cross, residual)
        fits.append(adjusted.reshape(query_proxies.shape[:2]))
    return np.stack(fits, axis=-1)


def fit_moments(errors, known, held):
    residual = errors.reshape(-1, 3)
    second = np.einsum('ai,aj->aij', residual, residual).reshape(len(residual), -1)
    global_moment = second.mean(0)
    index = int(np.argmin(global_moment @ SECOND_MOMENTS.T))
    global_weight = WEIGHTS[index]
    flat = known.reshape(-1, known.shape[-1]).astype(np.float64)
    evaluated = held.reshape(-1, held.shape[-1]).astype(np.float64)
    mean = flat.mean(0)
    width = flat.std(0).clip(.035)
    x, q = ((part - mean) / width for part in (flat, evaluated))
    x, q = x.clip(-6., 6.), q.clip(-6., 6.)
    square = np.square(q).sum(1)[:, None] + np.square(x).sum(1) - 2. * q @ x.T
    selected = np.argpartition(square, 89, axis=1)[:, :90]
    local = second[selected].mean(1)
    smoothed = .55 * local + .45 * global_moment
    weights = WEIGHTS[(smoothed @ SECOND_MOMENTS.T).argmin(1)].reshape(*held.shape[:2], 3)
    return global_weight, weights


def take(bundle, rows):
    rgb, outline, geometry, invariant, scales, proxies, confidence = bundle
    return ([x[rows] for x in rgb], outline[rows], geometry[rows], invariant[rows], tuple(x[rows] for x in scales),
            proxies[rows], confidence[rows])


def forecast(data, train, query, ids, held_ids, observed_size):
    if not np.isin(ids, data.train).all() or np.intersect1d(ids, held_ids).size:
        raise ValueError('Cloud labels must only be read for fitted original training objects.')
    size = observed_size[ids]
    nested = np.full_like(train[-2], np.nan)
    for fit, held in subfolds(data, ids):
        a, b = np.searchsorted(ids, fit), np.searchsorted(ids, held)
        nested[b] = calibrate(take(train, a), take(train, b), size[a])
    if not np.isfinite(nested).all():
        raise ValueError('Nested scale calibrations did not cover the complete fitted cohort.')
    estimated = calibrate(train, query, size)
    residuals = nested - size[:, None, None]
    global_weights, local_weights = fit_moments(residuals, train[-1], query[-1])
    single = [estimated[..., i] for i in range(3)]
    fused = [estimated.mean(-1), estimated @ global_weights, (estimated * local_weights).sum(-1)]
    appearance_gram, appearance_cross = prior.visual_kernel(train[0], query[0])
    contour_gram, contour_cross = numeric_kernel(train[1], query[1])
    depth_gram, depth_cross = numeric_kernel(train[2], query[2])
    inv_gram, inv_cross = numeric_kernel(train[3], query[3])
    y = np.log(data.targets[ids].astype(np.float64).clip(.01))
    direct = read(appearance_gram + .4 * contour_gram + .3 * depth_gram,
                  appearance_cross + .4 * contour_cross + .3 * depth_cross, y)
    fill = read(appearance_gram + .25 * inv_gram, appearance_cross + .25 * inv_cross, y - 3. * size[:, None])
    results = [direct.reshape(*estimated.shape[:2], 2)]
    for estimate in (*single, *fused):
        results.append(fill.reshape(*estimate.shape, 2) + 3. * estimate[..., None])
    return {name: np.exp(result.clip(-5., 9.3)) for name, result in zip(ARMS, results, strict=True)}, {
        'global_weights': global_weights.tolist(), 'mean_local_weights': local_weights.mean((0, 1)).tolist(),
        'inner_scale_mae': np.abs(residuals).mean((0, 1)).tolist()}


def choose(data, panel, references):
    truth = data.targets[data.train, None]
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(shape.common.SEED)]
    best, grid = [], []
    for dim in range(2):
        options = []
        for arm in ARMS[1:]:
            # Compare adding a scale signal and the additional benefit over a single-scale or static mixture.
            for control in (('direct', 'moge', 'global') if arm == 'adaptive' else ('direct',)):
                a, b = (panel[name][..., dim] for name in (control, arm))
                for weight in STRENGTHS:
                    evidence = {}
                    for name, anchor in (('matched', a), ('strong', references[..., dim])):
                        after = shape.common.transfer(anchor, a, b, weight) if weight else anchor
                        errors = (np.abs(after - truth[..., dim]) - np.abs(anchor - truth[..., dim])).mean(1)
                        fold = [float(errors[group].mean()) for group in groups]
                        evidence[name] = {'mae_change': float(errors.mean()), 'folds': fold,
                                          'wins': sum(value < 0. for value in fold)}
                    eligible = not weight or all(x['wins'] >= 4 and x['mae_change'] < 0. for x in evidence.values())
                    options.append({'arm': arm, 'control': control, 'strength': weight, 'evidence': evidence,
                                    'eligible': eligible, 'worst': max(x['mae_change'] for x in evidence.values())})
        best.append(min((x for x in options if x['eligible']), key=lambda x: x['worst']))
        grid.append(options)
    return best, grid


def run(stage, output):
    data = Development.load(shape.common.PREPARED)
    rgb, outline, dino_digest = shape.common.rgb_inputs(data)
    geometry, moge = shape.common.checked_moge(shape.DENSE, data, shape.WEIGHT_SHA256)
    point_labels, point_digest = shape.point_targets(data)
    # The ellipsoid volume is measured from fixed-scale training clouds in their source units.
    log_size = point_labels[:, 2] / 3.
    slots = depth_archive.train_view_slots(data)
    depth, stamp = depth_archive.read_features(data, 'train', data.train, slots)
    bank = rgb, outline, geometry
    train = gather(bank, data.train, slots, depth)
    strong, energy_slots, energy = prior.updated_reference(data)
    np.testing.assert_array_equal(slots, energy_slots)
    restricted = strong[np.arange(len(slots))[:, None], slots].copy()
    restricted[..., 1] = energy
    plan_path, lock_path, package = (output / file for file in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    plan = {'dataset': data.fingerprint, 'seed': shape.common.SEED, 'source_sha256': sha256(__file__),
            'dino_sha256': dino_digest, 'moge_sha256': moge['features_sha256'], 'points_sha256': point_digest,
            'depthpro_train_sha256': stamp['archive_sha256'], 'anchor_sha256': sha256(prior.PARENT),
            'training_rows': int(slots.size), 'images_per_prediction': 1, 'test_evaluations': 0}
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=True)
        if lock_path.exists() or package.exists():
            raise FileExistsError('Existing completed fold predictions.')
        atomic_json(plan_path, plan)
        values = {arm: np.full((*slots.shape, 2), np.nan) for arm in ARMS}
        stats = []
        for fit, held in data.folds(shape.common.SEED):
            a, b = np.searchsorted(data.train, fit), np.searchsorted(data.train, held)
            predictions, info = forecast(data, take(train, a), take(train, b), fit, held, log_size)
            for key, v in predictions.items():
                values[key][b] = v
            stats.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist(), **info})
            print(f'Scale fusion fold {len(stats)}/5 completed.', flush=True)
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError('Missing held original predictions.')
        selected, trials = choose(data, values, restricted)
        np.savez_compressed(package, ids=data.train, frames=data.view_indices[data.train[:, None], slots], **values)
        mae = {key: np.abs(v - data.targets[data.train, None]).mean((0, 1)).tolist() for key, v in values.items()}
        atomic_json(lock_path, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(package), 'mae_ml_kcal': mae,
                                'selected': selected, 'trials': trials, 'folds': stats, 'test_evaluations': 0,
                                'development_evaluations': 0})
        print(mae, [(x['arm'], x['strength']) for x in selected], flush=True)
        return
    signed = read_json(lock_path)
    if read_json(plan_path) != plan or signed['plan_sha256'] != sha256(plan_path) or signed['oof_sha256'] != sha256(package):
        raise ValueError('Archived training plan or predictions differ.')
    if not any(item['strength'] for item in signed['selected']):
        print('The grouped training comparison selected zero. Development skipped.', flush=True)
        return
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    dev_slots = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    dev_depth, _ = depth_archive.read_features(data, 'dev', data.val, dev_slots)
    queried = gather(bank, data.val, dev_slots, dev_depth)
    forecast_values, info = forecast(data, train, queried, data.train, data.val, log_size)
    anchor = open_ledger(prior.PARENT, data)
    result = anchor.copy()
    for j, item in enumerate(signed['selected']):
        if item['strength']:
            result[..., j] = shape.common.transfer(anchor[..., j], forecast_values[item['control']][..., j],
                                                    forecast_values[item['arm']][..., j], item['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    record = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, result, data.val),
              'paired': paired(data, anchor, result), 'fusion': info, 'ledger_sha256': sha256(ledger),
              'lock_sha256': sha256(lock_path), 'images_per_prediction': 1, 'test_evaluations': 0}
    atomic_json(result_path, record)
    print(f"Locked development composite {record['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
