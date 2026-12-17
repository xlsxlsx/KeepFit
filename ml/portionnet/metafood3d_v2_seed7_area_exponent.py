"""Fit a noise-regularized footprint exponent jointly with a shape-readout kernel."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_area_mass as area
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-area-exponent-v1'
VIEWS_NOISE_WEIGHT = 1.
SLOPE_RIDGE = 1.
ARMS = ('direct-krr', 'fixed-area', 'learned-area')
MODELS = ('moge2-base', 'moge3-dense')


def joint_fit(gram, cross, labels, fitted_proxy, query_proxy):
    """Partial out the kernel before fitting nonnegative coefficients to the log footprint."""
    size = np.median(fitted_proxy, axis=1)
    origin = size.mean()
    x = size - origin
    y = labels - labels.mean(0)
    covariance = gram.astype(np.float64)
    covariance.flat[::len(covariance) + 1] += common.PENALTY
    coeff = np.linalg.solve(covariance, np.column_stack((x, y)))
    nuisance = coeff[:, 0]
    # The kernel-penalized normal equation is scaled by the readout's ridge penalty.
    within_variance = float(np.var(fitted_proxy, axis=1).sum())
    penalty = (VIEWS_NOISE_WEIGHT * within_variance + SLOPE_RIDGE) / common.PENALTY
    exponent = np.maximum(0., (x @ coeff[:, 1:]) / (x @ nuisance + penalty))
    fill = labels.mean(0) + cross @ coeff[:, 1:]
    footprint = query_proxy.reshape(-1) - origin - cross @ nuisance
    return (fill + footprint[:, None], fill + footprint[:, None] * exponent,
            {'exponent_on_area_to_power_1_5': exponent.tolist(),
             'actual_exponent_on_area': (exponent * 1.5).tolist(),
             'within_object_log_proxy_variance_mean': within_variance / len(x)})


def forecast(rgb, outline, cache, fit, held, targets):
    rgb_fit, rgb_held = common.visual_kernel(rgb, fit, held)
    frame_fit, frame_held = common.physical_kernel(outline, fit, held)
    rgb_fit += .4 * frame_fit
    rgb_held += .4 * frame_held
    results, stats = {}, {}
    for name, geo in zip(MODELS, cache, strict=True):
        geom_fit, geom_held = common.physical_kernel(geo, fit, held)
        direct, _ = common.readout(rgb_fit + common.GEO_WEIGHT * geom_fit,
                                   rgb_held + common.GEO_WEIGHT * geom_held, targets[fit, :2])
        shape_fit, shape_held = common.physical_kernel(area.relative_geometry(geo), fit, held)
        proxy = 1.5 * geo[..., 19].astype(np.float64) + np.log(1.e6)
        lower, upper = np.quantile(proxy[fit], (.005, .995))
        proxy = proxy.clip(lower - .45, upper + .45)
        fixed, learned, info = joint_fit(rgb_fit + common.GEO_WEIGHT * shape_fit,
                                         rgb_held + common.GEO_WEIGHT * shape_held, targets[fit, :2], proxy[fit], proxy[held])
        results[name] = {arm: values.clip(0., 9.3).reshape(len(held), VIEWS, 2)
                         for arm, values in zip(ARMS, (direct, fixed, learned), strict=True)}
        stats[name] = info
    return results, stats


def deltas(arms, key):
    before = arms[MODELS[0]][key] - arms[MODELS[0]]['direct-krr']
    after = arms[MODELS[1]][key] - arms[MODELS[1]]['direct-krr']
    return {'fill-over-direct': after.clip(-.5, .5),
            'incremental-area-discrepancy': (after - before).clip(-.5, .5)}


def run(args):
    data = Development.load(common.PREPARED)
    cache, base, dense, options = comparison.geometry(data, common.BASE, comparison.DENSE)
    rgb, outline, dino_sha = common.rgb_inputs(data)
    strength = np.asarray(area.locked_anchor(data, area.ANCHOR))
    targets = np.zeros((len(data.objects), 2), dtype=np.float64)
    amount = np.column_stack((data.targets[data.train, 0], training_mass(data)[data.train]))
    targets[data.train] = np.log1p(amount)
    shape = (len(data.train), VIEWS, 2)
    oof = {name: {key: np.full(shape, np.nan) for key in ARMS} for name in MODELS}
    folds = []
    for fit, held in data.folds(common.SEED):
        prediction, info = forecast(rgb, outline, cache, fit, held, targets)
        positions = np.searchsorted(data.train, held)
        for name, arms in prediction.items():
            for key, values in arms.items():
                oof[name][key][positions] = values
        folds.append({'training_ids': fit.tolist(), 'held_ids': held.tolist(), 'fit_exponents': info})
        print(f'Joint area fit, fold {len(folds)}/5 complete.', flush=True)

    left, right = (oof[name]['direct-krr'] for name in MODELS)
    proxy_anchor = np.expm1(np.maximum(0., left + strength * (right - left).clip(-.5, .5)))
    plans, selections = {}, {}
    for key in ('fixed-area', 'learned-area'):
        plans[key], selections[key] = area.learn_plan(proxy_anchor, deltas(oof, key), amount)
    errors = {name: {key: np.abs(np.expm1(x) - amount[:, None]).mean((0, 1)).tolist()
                     for key, x in arms.items()} for name, arms in oof.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    lock = {'seed': common.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
            'folds': folds, 'source_sha256': sha256(Path(__file__)), 'frozen_anchor_sha256': sha256(area.ANCHOR),
            'moge2_base': base, 'moge3_dense': dense, 'moge3_dense_extraction': options, 'dino_sha256': dino_sha,
            'base_fill_source_sha256': sha256(Path(area.__file__)), 'matched_readout_sha256': sha256(Path(common.__file__)),
            'weight_workbook_sha256': read_json(data.root / 'dataset.json')['audit']['workbook_sha256'],
            'view_noise_weight': VIEWS_NOISE_WEIGHT, 'coefficient_shrinkage': SLOPE_RIDGE,
            'old_transfer': strength.tolist(), 'oof_mae_ml_g': errors, 'oof_transfer_grid': selections,
            'oof_locked_plans': plans, 'energy_correction': 'mass ratio estimates transferred to (anchor kcal + 1)'}
    atomic_json(args.output / 'training-lock.json', lock)
    verified = read_json(area.OUTPUT / 'results.json')
    if verified['training_lock_sha256'] != sha256(area.OUTPUT / 'training-lock.json'):
        raise ValueError('Could not trace the prior fixed-area control to its OOF lock.')
    incumbent = open_ledger(area.ANCHOR, data)
    arms, full = forecast(rgb, outline, cache, data.train, data.val, targets)
    final = {'seed': common.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
             'training_lock_sha256': sha256(args.output / 'training-lock.json'), 'full_training_exponents': full,
             'incumbent': metrics(data, incumbent, data.val), 'candidates': {}}
    for key, plan in plans.items():
        moves = deltas(arms, key)
        change = np.stack([row['strength'] * moves[row['method']][..., i] for i, row in enumerate(plan)], axis=-1)
        prediction = incumbent if not np.any(change) else np.expm1(np.maximum(0., np.log1p(incumbent) + change))
        path = args.output / f'{key}.csv'
        save_predictions(path, data, prediction, data.val)
        score = metrics(data, prediction, data.val)
        if key == 'fixed-area' and abs(score['selection_score'] - verified['locked']['selection_score']) > 1.e-10:
            raise ValueError('The reproduced fixed exponent differs from the original control.')
        final['candidates'][key] = {'metrics': score, 'ledger_sha256': sha256(path),
                                    'paired_difference': paired(data, incumbent, prediction)}
        print(f'{key}: {score["selection_score"]:.6%}', flush=True)
    atomic_json(args.output / 'results.json', final)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
