"""Fit a sparse signed residual calibration directly on specimen-held predictions."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape_surface as incumbent
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-residual-v1'
ARMS = ('constant', 'linear', 'piecewise')
PENALTIES = (.025, .12)
STRENGTHS = (0., .125, .25, .5, .75, 1.)


def calibrated_features(amount, outline, geo):
    v, e = np.moveaxis(np.log1p(amount), -1, 0)
    area = outline[..., 0]
    geom_diameter = geo[..., 19] / 2.
    return np.stack((v, e, e - v, area, outline[..., 3], outline[..., 5], outline[..., 9],
                     geom_diameter, geo[..., 6], geo[..., 10], geo[..., 15] - geo[..., 17],
                     geo[..., 20] - 1.5 * geo[..., 19], geom_diameter - area / 2.,
                     np.log1p(geo[..., 2].clip(0.)), geo[..., 0]), axis=-1).astype(np.float64)


def design(values, center, spread, mode):
    z = ((values - center) / spread).clip(-5., 5.)
    columns = [np.ones((*z.shape[:-1], 1))]
    if mode != 'constant':
        columns.append(z)
    if mode == 'piecewise':
        pivots = z[..., (0, 1, 2, 3, 7, 12)]
        columns.extend((np.maximum(np.abs(pivots) - 1., 0.) * np.sign(pivots), .5 * pivots[..., :2] * pivots[..., 3:4],
                        .5 * pivots[..., :2] * pivots[..., 5:6]))
    return np.concatenate(columns, -1)


def estimate(x, query, base, truth, mode, penalty):
    handled = x.reshape(-1, x.shape[-1])
    center = np.median(handled, axis=0)
    spread = handled.std(0).clip(.04)
    train = design(handled, center, spread, mode)
    held = design(query, center, spread, mode)
    physical_multiplier = np.maximum(base.reshape(-1), 10.)
    y = np.broadcast_to(truth, base.shape).ravel() - base.reshape(-1)
    design_ml = train * physical_multiplier[:, None]
    reg = np.eye(train.shape[-1]) * penalty * np.mean(physical_multiplier ** 2)
    reg[0, 0] *= .2
    coef = np.zeros(train.shape[1])
    transition = .08 * np.mean(truth)
    for _ in range(9):
        weight = transition / np.maximum(transition, np.abs(y - design_ml @ coef))
        mat = design_ml.T * weight
        estimate = np.linalg.solve(mat @ design_ml / len(y) + reg, mat @ y / len(y))
        coef = .2 * coef + .8 * estimate
    return (held @ coef).clip(-.5, .65)


def adjusted(base, shift, strength):
    return (base + strength * np.maximum(base, 10.) * shift).clip(0.)


def fit_scores(data, rgb, base, slots, energy):
    outline, geometry = rgb
    bank = calibrated_features(base, outline[data.train], geometry[data.train])
    truth = data.targets[data.train, None].astype(np.float64)
    groups = [np.searchsorted(data.train, h) for _, h in data.folds(common.SEED)]
    ii = np.arange(len(data.train))[:, None], slots
    configs = [(mode, penalty) for mode in ARMS for penalty in PENALTIES]
    shifts = {f'{mode}-{p}': np.full(base.shape, np.nan) for mode, p in configs}
    chosen = []
    options = []
    for j in (0, 1):
        candidates = []
        for mode, p in configs:
            target = shifts[f'{mode}-{p}'][..., j]
            for fit, query in data.folds(common.SEED):
                k, h = (np.searchsorted(data.train, sect) for sect in (fit, query))
                target[h] = estimate(bank[k], bank[h], base[k, :, j], truth[k, :, j], mode, p)
            if not np.isfinite(target).all():
                raise ValueError('Incomplete original training OOF results.')
            for strength in STRENGTHS:
                checks = {'all': (base[..., j], target)}
                if j == 1:
                    checks['depth_aligned'] = energy, target[ii]
                evidence = {}
                for key, (ref, shift) in checks.items():
                    diff = (np.abs(adjusted(ref, shift, strength) - truth[..., j]) - np.abs(ref - truth[..., j])).mean(1)
                    fold = [float(diff[index].mean()) for index in groups]
                    evidence[key] = {'delta': float(diff.mean()), 'wins': sum(v < 0 for v in fold), 'fold_delta': fold}
                eligible = strength == 0. or all(r['wins'] >= 4 and r['delta'] < 0 for r in evidence.values())
                candidates.append({'mode': mode, 'penalty': p, 'strength': strength, 'eligible': eligible,
                                   'evidence': evidence, 'worst_delta': max(r['delta'] for r in evidence.values())})
        chosen.append(min((row for row in candidates if row['eligible']), key=lambda row: row['worst_delta']))
        options.append(candidates)
    return chosen, options, shifts, bank


def run(args):
    data = Development.load(common.PREPARED)
    geom, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    with np.load(common.FOREGROUND, allow_pickle=False) as f:
        np.testing.assert_equal(f['fingerprint'].item(), data.fingerprint)
        outline = f['features']
    strong, slots, energy = incumbent.updated_reference(data)
    anchor = incumbent.PARENT
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(__file__), 'rgb_outline_sha256': sha256(common.FOREGROUND), 'moge_sha256': stamp['features_sha256'],
            'anchor_sha256': sha256(anchor), 'reference_oof_source_sha256': sha256(incumbent.__file__),
            'oof_note': 'Second-level grouped folds reuse first-level archived predictions whose training sets overlap.',
            'penalties': list(PENALTIES), 'strengths': list(STRENGTHS)}
    plan_path, lock_path, ledger = (output / name for name in ('plan.json', 'training-lock.json', 'locked-predictions.csv'))
    package = output / 'training-oof.npz'
    if args.stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        atomic_json(plan_path, plan)
        chosen, options, shifts, _ = fit_scores(data, (outline, geom), strong, slots, energy)
        np.savez_compressed(package, ids=data.train, frames=data.view_indices[data.train], strong=strong, **shifts)
        atomic_json(lock_path, {'chosen': chosen, 'options': options, 'plan_sha256': sha256(plan_path),
                                'oof_sha256': sha256(package), 'development_evaluations': 0, 'test_evaluations': 0})
        print('Residual calibration locked:', [(r['mode'], r['strength']) for r in chosen], flush=True)
        return
    lock = read_json(lock_path)
    if read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path) or lock['oof_sha256'] != sha256(package):
        raise ValueError('Signed training artifacts differ.')
    if not any(row['strength'] for row in lock['chosen']):
        print('Grouped training selected no correction.', flush=True)
        return
    if ledger.exists():
        raise FileExistsError(ledger)
    base = open_ledger(anchor, data)
    fit = calibrated_features(strong, outline[data.train], geom[data.train])
    query = calibrated_features(base, outline[data.val], geom[data.val])
    proposal = base.copy()
    for j, rule in enumerate(lock['chosen']):
        if rule['strength']:
            diff = estimate(fit, query, strong[..., j], data.targets[data.train, j, None], rule['mode'], rule['penalty'])
            proposal[..., j] = adjusted(base[..., j], diff, rule['strength'])
    save_predictions(ledger, data, proposal, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), proposal)
    results = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, proposal, data.val),
               'paired': paired(data, base, proposal), 'ledger_sha256': sha256(ledger), 'lock_sha256': sha256(lock_path),
               'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(output / 'results.json', results)
    print(f"Locked single-image composite {results['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=Path, default=OUTPUT)
    run(p.parse_args())
