"""Fuse three metric projected areas using measurement errors held within each fitting fold."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from . import metafood3d_v2_phase4_shape as hull
from . import metafood3d_v2_phase5_unidepth as uni
from . import metafood3d_v2_phase5_unidepth_reference as anchor
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase3_nested_readout import subfolds
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = uni.common.ROOT / 'metafood3d-v2-phase5-tridepth-v1'
ARMS = ('direct', 'two-depth', 'three-static', 'three-adaptive', 'three-contamination')
COMPARISONS = (('direct', 'three-adaptive'), ('two-depth', 'three-static'), ('two-depth', 'three-adaptive'),
               ('three-static', 'three-adaptive'), ('three-adaptive', 'three-contamination'))
TEST_STRENGTHS = (0., .0625, .125, .25, .50, .75, 1.)


def compact(bundle):
    _, outline, m, dp, u = bundle
    area = np.stack((m[..., 19], dp[..., 2], u[..., 4]), -1) / 2.
    invariants = hull.shape_inputs(m)
    blocks = (m, dp, u)
    risk = np.concatenate((outline[..., [0, 3, 9, 10]], m[..., [0, 1, 11]], dp[..., -1:], u[..., -3:],
                           np.abs(area[..., 1:] - area[..., :1]), np.abs(area[..., 2:] - area[..., 1:2])), -1)
    return area, invariants, blocks, risk


def subset(bundle, ids):
    area, invariants, blocks, risk = bundle
    return area[ids], invariants[ids], tuple(x[ids] for x in blocks), risk[ids]


def measured_scales(train, held, truth):
    areas, invariants, descriptors, _ = train
    new_areas, new_invariants, new_descriptors, _ = held
    a, b = uni.kernels.numeric_kernel(invariants, new_invariants)
    predictions = []
    for j, (known, query) in enumerate(zip(descriptors, new_descriptors, strict=True)):
        left, right = uni.kernels.numeric_kernel(known, query)
        target = truth - np.median(areas[..., j], axis=1)
        learned = uni.common.readout(left + .2 * a, right + .2 * b, target)[0].reshape(new_areas.shape[:2])
        predictions.append(new_areas[..., j] + learned)
    return np.stack(predictions, -1)


def reliability(risk, held_risk, residuals):
    matrix = risk.reshape(-1, risk.shape[-1]).astype(np.float64)
    median = np.median(matrix, axis=0)
    center = matrix.mean(0)
    spread = matrix.std(0).clip(.025)
    x = ((matrix - center) / spread).clip(-6., 6.)
    q = ((held_risk.reshape(-1, matrix.shape[-1]) - center) / spread).clip(-6., 6.)
    normalized = residuals.reshape(-1, residuals.shape[-1])
    scale = np.maximum(.06, np.sqrt(np.mean(np.square(normalized), axis=0)))
    target = np.log(np.square(normalized / scale) + .12)
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += .18 * len(x)
    reg = np.linalg.solve(gram, x.T @ (target - target.mean(0)))
    local_log = (q @ reg).clip(-1.6, 1.6)
    conditional_scale = (scale[None, :] * np.exp(.5 * local_log)).reshape(*held_risk.shape[:2], len(scale))
    return scale, conditional_scale, median


def density_median(center, scale, contaminated=False):
    count = center.shape[-1]
    fixed = 1. / scale.clip(.06, 1.)
    weight = fixed / fixed.sum(-1, keepdims=True)
    left, right = center.min(-1), center.max(-1)
    for _ in range(20):
        mid = .5 * (left + right)
        z = (mid[..., None] - center) / scale
        cdf = ndtr(z) if not contaminated else .82 * ndtr(z) + .18 * ndtr(z / 3.)
        p = (weight * cdf).sum(-1)
        left, right = np.where(p < .5, mid, left), np.where(p >= .5, mid, right)
    return (left + right) / 2.


def forecast(data, training, held, fit, query, cloud):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, query).size:
        raise ValueError('Only original fitting specimens may provide measured quantities.')
    y = np.log(data.targets[fit, 0].astype(np.float64))
    stem = cloud[fit, 1] / 3.
    packed, eval_pack = compact(training), compact(held)
    nested = np.full(packed[0].shape, np.nan)
    for know, leave in subfolds(data, fit):
        i, j = np.searchsorted(fit, know), np.searchsorted(fit, leave)
        nested[j] = measured_scales(subset(packed, i), subset(packed, j), stem[i])
    if not np.isfinite(nested).all():
        raise ValueError('Inner cross-fitting did not predict all three scale channels.')
    nested_error = nested - stem[:, None, None]
    spread, hetero, _ = reliability(packed[-1], eval_pack[-1], nested_error)
    query_scale = measured_scales(packed, eval_pack, stem)
    # Correct the nested median signed scale calibration offset per encoder.
    query_scale -= np.median(nested_error, axis=(0, 1))
    arm_scale = (density_median(query_scale[..., :2], spread[:2]), density_median(query_scale, spread),
                 density_median(query_scale, hetero), density_median(query_scale, hetero, contaminated=True))
    visual = uni.surface.visual_kernel(training[0], held[0])
    outline = uni.kernels.numeric_kernel(training[1], held[1])
    moge = uni.kernels.numeric_kernel(training[2], held[2])
    dp = uni.kernels.numeric_kernel(training[3], held[3])
    invariants = uni.kernels.numeric_kernel(packed[1], eval_pack[1])
    controls = tuple(a + .4 * b + .3 * c + .25 * d for a, b, c, d in zip(visual, outline, moge, dp, strict=True))
    resolved = uni.common.readout(*controls, y)[0].reshape(query_scale.shape[:2])
    fill = uni.common.readout(*(a + .25 * b for a, b in zip(visual, invariants, strict=True)), y - 3. * stem)[0]
    result = [resolved, *(fill.reshape(t.shape) + 3. * t for t in arm_scale)]
    return {name: np.exp(guess.clip(-5., 9.3)) for name, guess in zip(ARMS, result, strict=True)}, {
        'inner_scale_mae': np.abs(nested_error).mean((0, 1)).tolist(), 'inner_scale_sigma': spread.tolist(),
        'estimated_query_sigma': hetero.mean((0, 1)).tolist()}


def choose(data, values, strong):
    target = data.targets[data.train, 0, None]
    groups = [np.searchsorted(data.train, group) for _, group in data.folds(uni.common.SEED)]
    options = []
    for before, after in COMPARISONS:
        a, b = values[before], values[after]
        for w in TEST_STRENGTHS:
            evidence = {}
            for name, ref in (('matched', a), ('strong', strong)):
                correction = uni.common.transfer(ref, a, b, w) if w else ref
                delta = (np.abs(correction - target) - np.abs(ref - target)).mean(1)
                changes = [float(delta[idx].mean()) for idx in groups]
                evidence[name] = {'delta_ml': float(delta.mean()), 'wins': sum(x < 0 for x in changes), 'fold_ml': changes}
            qualifies = w == 0. or all(s['wins'] >= 4 and s['delta_ml'] < 0 for s in evidence.values())
            options.append({'control': before, 'arm': after, 'strength': w, 'evidence': evidence, 'eligible': qualifies,
                            'worst': max(f['delta_ml'] for f in evidence.values())})
    return min((r for r in options if r['eligible']), key=lambda r: r['worst']), options


def run(args):
    data = Development.load(uni.common.PREPARED)
    strong, slots, _ = anchor.updated_reference(data)
    strong = strong[np.arange(len(data.train))[:, None], slots, 0]
    frames = data.view_indices[data.train[:, None], slots]
    old_features = uni.OUTPUT / 'unidepth-train.npz'
    previous = read_json(uni.OUTPUT / 'training-lock.json')
    if previous['feature_sha256'] != sha256(old_features):
        raise ValueError('The official UniDepth train cache changed.')
    with np.load(old_features, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['frames'], frames)
        uni_feature = saved['values']
    depth, _ = uni.depthpro.read_features(data, 'train', data.train, slots)
    rgb, outline, rgb_sha = uni.common.rgb_inputs(data)
    geometry, stamp = uni.common.checked_moge(uni.dense.DENSE, data, uni.dense.WEIGHT_SHA256)
    inputs = rgb, outline, geometry
    cloud, hull_sha = hull.point_targets(data)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': uni.common.SEED, 'source_sha256': sha256(__file__),
            'images_per_prediction': 1, 'test_evaluations': 0, 'old_anchor_sha256': sha256(anchor.ANCHOR),
            'unidepth_train_sha256': previous['feature_sha256'], 'rgb_sha256': rgb_sha,
            'moge_sha256': stamp['features_sha256'], 'cloud_train_sha256': hull_sha,
            'comparisons': [list(r) for r in COMPARISONS], 'strengths': list(TEST_STRENGTHS)}
    spec, lock, archive = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(spec, plan)
        values = {name: np.full(slots.shape, np.nan) for name in ARMS}
        evidence = []
        for fit, held in data.folds(uni.common.SEED):
            i, j = np.searchsorted(data.train, fit), np.searchsorted(data.train, held)
            guesses, stats = forecast(data, uni.gather(inputs, fit, slots[i], depth[i], uni_feature[i]),
                                       uni.gather(inputs, held, slots[j], depth[j], uni_feature[j]), fit, held, cloud)
            for arm, number in guesses.items():
                values[arm][j] = number
            evidence.append({'fit': fit.tolist(), 'held': held.tolist(), **stats})
            print(f'Tri-depth grouped fold {len(evidence)}/5.', flush=True)
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError('Grouped three-depth experiment missed held RGBs.')
        selection, table = choose(data, values, strong)
        np.savez_compressed(archive, ids=data.train, frames=frames, slots=slots, **values)
        errors = {k: float(np.abs(v - data.targets[data.train, 0, None]).mean()) for k, v in values.items()}
        atomic_json(lock, {'plan_sha256': sha256(spec), 'oof_sha256': sha256(archive), 'volume_oof_ml': errors,
                          'selected': selection, 'trials': table, 'folds': evidence,
                          'development_evaluations': 0, 'test_evaluations': 0})
        print(errors, selection, flush=True)
        return
    previous = read_json(lock)
    if read_json(spec) != plan or previous['plan_sha256'] != sha256(spec) or previous['oof_sha256'] != sha256(archive):
        raise ValueError('Three-depth training artifacts changed after lock.')
    chosen = previous['selected']
    if not chosen['strength']:
        print('No three-depth transfer was locked. Development scoring skipped.', flush=True)
        return
    if (output / 'results.json').exists():
        raise FileExistsError('The candidate was already evaluated.')
    torch = uni.torch
    torch.set_num_threads(4)
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    dev_depth, _ = uni.depthpro.read_features(data, 'dev', data.val, dev_slots)
    dev_uni = uni.extract(data, data.view_indices[data.val], 16)
    training = uni.gather(inputs, data.train, slots, depth, uni_feature)
    held = uni.gather(inputs, data.val, dev_slots, dev_depth, dev_uni)
    forecasts, diagnostics = forecast(data, training, held, data.train, data.val, cloud)
    base = open_ledger(anchor.ANCHOR, data)
    result = base.copy()
    result[..., 0] = uni.common.transfer(base[..., 0], forecasts[chosen['control']], forecasts[chosen['arm']], chosen['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    metrics_doc = {'candidate': metrics(data, result, data.val), 'baseline': metrics(data, base, data.val),
                   'paired': paired(data, base, result), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
                   'development_evaluations': 1, 'test_evaluations': 0, **diagnostics}
    atomic_json(output / 'results.json', metrics_doc)
    print(f"Locked three-depth score {metrics_doc['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=Path, default=OUTPUT)
    run(p.parse_args())
