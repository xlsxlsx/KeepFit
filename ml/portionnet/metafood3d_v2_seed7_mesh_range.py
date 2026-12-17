"""Train-lock virtual exemplar width and weight around a frozen mesh correction."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_moge3_mesh_pairs as mesh
from . import metafood3d_v2_seed7_mesh_virtual as prior
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-mesh-range-v1'
REFERENCE = prior.OUTPUT / 'locked-virtual-transfer.csv'
WEIGHTS = (.2, .4, .7)
WIDE = np.array([.72, 1.32])
ACTUAL, EXTRAPOLATED = 'actual-paired', 'descriptor-extrapolation'
OLD = (ACTUAL, prior.VIRTUAL_WEIGHT)
RECIPES = tuple((name, w) for name in (ACTUAL, EXTRAPOLATED) for w in WEIGHTS)


def fit_options(data, rgb, outline, geom, mesh_ids, support, fit, query, y, recipes):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('A fitted specimen is outside training or overlaps its held fold.')
    visual, visual_q = common.visual_kernel(rgb, fit, query)
    outline_k, outline_q = common.physical_kernel(outline, fit, query)
    base, base_query = visual + .4 * outline_k, visual_q + .4 * outline_q
    features = geom[fit]
    quant = np.quantile(features.reshape(-1, features.shape[-1]), (.05, .5, .95), axis=0).astype(np.float32)
    spread = ((quant[2] - quant[0]) / 3.2897).clip(.025)

    def scaled(rows):
        return ((rows - quant[1]) / spread).clip(-5., 5.)

    real = np.median(scaled(features), axis=1)
    held = scaled(geom[query]).reshape(len(query) * VIEWS, -1)
    include = np.isin(mesh_ids, fit)
    eligible = mesh_ids[include]
    if np.intersect1d(eligible, query).size:
        raise ValueError('An omitted specimen has a virtual representative in the fit.')
    owner = np.searchsorted(fit, eligible).repeat(2)
    columns = np.r_[np.arange(len(fit)), owner]
    semantic_fit = base[np.ix_(columns, columns)]
    semantic_held = base_query[:, columns]

    def kernels(x):
        return (semantic_fit + common.GEO_WEIGHT * prior.geometry_kernel(x, x),
                semantic_held + common.GEO_WEIGHT * prior.geometry_kernel(held, x))

    controls = kernels(real[columns])
    repeated_target = np.log1p(y[fit][columns])
    original_median = np.median(features, axis=1)[owner]
    info = {}
    expanded = {}
    for name in dict.fromkeys(k[0] for k in recipes):
        scale, offsets = support[name]
        virtual = original_median + offsets[include].reshape(len(owner), -1)
        virtual[:, :2] = virtual[:, :2].clip(0., 1.)
        virtual[:, 2:4] = virtual[:, 2:4].clip(.001)
        matrix = kernels(np.concatenate((real, scaled(virtual))))
        amounts = y[fit][owner] * np.tile(scale ** 3, len(eligible))[:, None]
        expanded[name] = matrix, np.log1p(np.concatenate((y[fit], amounts)))
    fixed = {}
    for name, weight in recipes:
        weights = np.r_[np.ones(len(fit)), np.full(len(owner), weight)]
        if weight not in fixed:
            fixed[weight] = prior.estimate(*controls, repeated_target, weights).reshape(len(query), VIEWS, 2)
        matrix, labels = expanded[name]
        prediction = prior.estimate(*matrix, labels, weights).reshape(len(query), VIEWS, 2)
        info[name, weight] = fixed[weight], prediction
    return info, {'fit_ids': fit.tolist(), 'held_ids': query.tolist(), 'eligible_owners': eligible.tolist(),
                  'virtual_rows_per_fit': len(owner)}


def shift(pair):
    neutral, augmented = pair
    return (np.log1p(augmented) - np.log1p(neutral)).clip(-.5, .5)


def score_choices(data, oof, prior_strength):
    control = oof[OLD][0]
    previous_move = shift(oof[OLD]) * prior_strength
    anchor = np.log1p(control) + previous_move
    truth = data.targets[data.train, None]
    means = truth.astype(np.float64).mean((0, 1))
    candidates = []
    for name, density in RECIPES:
        correction = shift(oof[name, density])
        mae_grid = np.asarray([np.abs(np.expm1(np.maximum(0., anchor + correction * alpha - previous_move)) - truth).mean((0, 1))
                               for alpha in common.STRENGTHS])
        slots = mae_grid.argmin(0)
        lowest = mae_grid[slots, np.arange(2)]
        candidates.append({'support': name, 'virtual_weight': density, 'strengths': common.STRENGTHS[slots].tolist(),
                           'score': float((lowest / means).mean()), 'mae': lowest.tolist(), 'strength_grid_mae': mae_grid.tolist()})
    unchanged = np.abs(np.expm1(np.maximum(0., anchor)) - truth).mean((0, 1))
    candidates.insert(0, {'support': ACTUAL, 'virtual_weight': prior.VIRTUAL_WEIGHT, 'strengths': prior_strength.tolist(),
                          'score': float((unchanged / means).mean()), 'mae': unchanged.tolist(), 'unchanged_reference': True})
    return min(candidates, key=lambda x: x['score']), candidates


def run(args):
    data = Development.load(common.PREPARED)
    mesh_ids, scales, delta, stamp = prior.load(data, mesh.OUTPUT)
    rgb, outline, dino_hash = common.rgb_inputs(data)
    geometry, dense = common.checked_moge(comparison.DENSE, data, comparison.WEIGHT_SHA256)
    if not np.allclose(scales, [.82, 1.18], atol=1.e-6) or dense['tokens'] != stamp['num_tokens']:
        raise ValueError('The measured paired scales or the real descriptor run differ from the locked input.')
    support = {ACTUAL: (scales, delta), EXTRAPOLATED: (WIDE, delta * (np.log(WIDE) / np.log(scales))[None, :, None])}
    previous = read_json(prior.OUTPUT / 'results.json')
    previous_lock = read_json(prior.OUTPUT / 'training-lock.json')
    frozen = prior.OUTPUT / 'training-oof.npz'
    if (previous['training_lock_sha256'] != sha256(prior.OUTPUT / 'training-lock.json')
            or previous['candidates']['locked-virtual-transfer']['ledger_sha256'] != sha256(REFERENCE)
            or previous_lock['training_oof_sha256'] != sha256(frozen) or previous_lock['mesh_cache'] != stamp):
        raise ValueError('Previous mesh ensemble is not from its original OOF lock.')
    prior_strength = np.asarray(previous_lock['oof_selected_strength'])
    truth = np.zeros((len(data.objects), 2), dtype=np.float64)
    truth[data.train] = data.targets[data.train]
    shape = (len(data.train), VIEWS, 2)
    oof = {key: (np.full(shape, np.nan), np.full(shape, np.nan)) for key in RECIPES}
    folds = []
    for fit, held in data.folds(common.SEED):
        predicted, detail = fit_options(data, rgb, outline, geometry, mesh_ids, support, fit, held, truth, RECIPES)
        ids = np.searchsorted(data.train, held)
        for key, pair in predicted.items():
            for slot in range(2):
                oof[key][slot][ids] = pair[slot]
        folds.append(detail)
        print(f'Mesh support and weighting fold {len(folds)}/5 complete.', flush=True)
    with np.load(frozen, allow_pickle=False) as saved:
        if not np.array_equal(saved['ids'], data.train) or any(not np.allclose(oof[OLD][i], saved[key], atol=.002, rtol=1.e-6)
                                                               for i, key in enumerate(('matched-weight', 'virtual-scale'))):
            raise ValueError('The repeated measured-scale training control differs from the frozen anchor.')
    locked, grid = score_choices(data, oof, prior_strength)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'oof-geometry.npz', ids=data.train,
                        **{f'{s}-{w:g}': np.stack(v) for (s, w), v in oof.items()})
    lock = {'seed': common.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'base_source_sha256': sha256(Path(prior.__file__)),
            'features_sha256': stamp['archive_sha256'], 'anchor_sha256': sha256(REFERENCE), 'dino_sha256': dino_hash,
            'real_geometry': dense, 'folds': folds, 'measured_scales': scales.tolist(), 'wide_scales': WIDE.tolist(),
            'extrapolation': 'separate branch, measured descriptor difference × log(target scale)/log(measured scale)',
            'previous_mesh_strength': prior_strength.tolist(), 'synthetic_weights': list(WEIGHTS), 'support_plan': locked,
            'training_choices': grid, 'oof_sha256': sha256(out / 'oof-geometry.npz')}
    atomic_json(out / 'training-lock.json', lock)
    anchor = open_ledger(REFERENCE, data)
    candidate = locked['support'], locked['virtual_weight']
    fit, full = fit_options(data, rgb, outline, geometry, mesh_ids, support, data.train, data.val, truth,
                            list(dict.fromkeys((OLD, candidate))))
    move = shift(fit[candidate]) * np.asarray(locked['strengths']) - shift(fit[OLD]) * prior_strength
    combined = np.expm1(np.maximum(0., np.log1p(anchor) + move)) if np.any(move) else anchor
    forecasts = {'incumbent': anchor, 'locked-range-transfer': combined,
                 'selected-matched-weight': fit[candidate][0], 'selected-virtual-scale': fit[candidate][1]}
    scores = {}
    for key, result in forecasts.items():
        path = out / f'{key}.csv'
        save_predictions(path, data, result, data.val)
        scores[key] = {'score': metrics(data, result, data.val), 'ledger_sha256': sha256(path)}
        print(f'{key}: {scores[key]["score"]["selection_score"]:.6%}', flush=True)
    atomic_json(out / 'results.json', {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'training_lock_sha256': sha256(out / 'training-lock.json'),
                'full_fit': full, 'candidates': scores, 'paired_transfer_vs_reference': paired(data, anchor, combined)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUTPUT)
    run(p.parse_args())
