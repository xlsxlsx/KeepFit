"""Fit scan-to-portion conversions on measured training portions before teaching an RGB student."""

from itertools import product

import numpy as np
from scipy.optimize import least_squares

from . import metafood3d_v2_voxel_shell as shell
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUT = shell.OUTPUT
SEEDS = (7, 53)
ARMS = ('outer', 'filled', 'shuffled')


def fitted_conversion(train, query, fit_target, arm, groups):
    def descriptors(g):
        relative = (g[:, 1:] - g[:, :1]).clip(-4., 0.)
        return np.column_stack((g[:, 0], relative)) if arm != 'outer' else g[:, :1]
    x, y = descriptors(train), np.log(fit_target.clip(.01))
    q = descriptors(query)
    if arm == 'shuffled':
        order = np.arange(len(x))
        rng = np.random.default_rng(341)
        for k in np.unique(groups):
            pos = rng.permutation(np.flatnonzero(groups == k))
            order[pos] = np.roll(pos, 1)
        x[:, 1:] = x[order, 1:]
    mu, sd = np.median(x, axis=0), x.std(0).clip(.08)
    def matrix(a):
        return np.column_stack((np.ones(len(a)), ((a-mu)/sd).clip(-5., 5.)))
    a = matrix(x)
    ridge = (.03 * len(x)) ** .5
    obj = lambda z: np.r_[a @ z - y, ridge * z[1:]]
    coeff = least_squares(obj, np.r_[np.median(y), np.zeros(x.shape[1])], loss='huber', f_scale=.25).x
    # All returned training teachers are assigned by the unpermuted measurements.
    return matrix(descriptors(train)) @ coeff, matrix(q) @ coeff


def forecast(data, inputs, geom, fit, held, score_scans=False):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Held target entered the RGB fit.')
    rgb, border, depth = inputs
    a, b = shell.bank.visual_kernel(rgb, fit, held)
    c, d = shell.bank.physical_kernel(border, fit, held)
    e, f = shell.bank.physical_kernel(depth, fit, held)
    y = np.log(data.targets[fit, 0].astype(np.float64))
    preds, truth_scans = {}, {}
    for arm in ARMS:
        target, scan = fitted_conversion(geom[fit], geom[held] if score_scans else geom[fit][:0],
                                         data.targets[fit, 0], arm, data.classes[fit])
        if score_scans:
            truth_scans[arm] = np.exp(scan.clip(-5., 9.3))
        amount = shell.bank.readout(.3*a + .7*c + .65*e, .3*b + .7*d + .65*f, target[:, None])[0]
        residual = shell.bank.readout(a + .15*c, b + .15*d, (y-target)[:, None])[0]
        preds[arm] = np.exp((amount + residual).clip(-5., 9.3)).reshape(len(held), VIEWS)
    return preds, truth_scans


def shifted(base, raw, gain, limit):
    diff = (np.log1p(raw['filled']) - np.log1p(raw['outer'])).clip(-limit, limit)
    return np.expm1(np.log1p(base) + gain*diff).clip(0.)


def run():
    data = Development.load(PREPARED)
    root = read_json(OUT/'gate-training-lock.json')
    file = OUT/'geometry-evaluation.npz'
    if root['geometry_archive_sha256'] != sha256(file):
        raise ValueError('Voxel teachers changed.')
    with np.load(file) as z:
        np.testing.assert_array_equal(z['train_ids'], data.train)
        geom = np.zeros((len(data.objects), len(shell.NAMES)))
        geom[data.train] = z['train_geometry']
    gallery = OUT.parent/'portionnet-local-patch-gallery-guard-v1'
    if sha256(gallery/'training-oof.npz') != read_json(gallery/'training-lock.json')['training_oof_sha256']:
        raise ValueError('OOF baseline changed.')
    with np.load(gallery/'training-oof.npz') as z:
        np.testing.assert_array_equal(z['ids'], data.train)
        slots, base = z['slots'], z['base']
    rgb, border, _ = shell.bank.rgb_inputs(data)
    depth, _ = shell.bank.checked_moge(shell.DENSE, data, shell.WEIGHT_SHA256)
    inputs = rgb, border, depth
    gold = data.targets[data.train, None, 0]
    trials, diag, oofs = {}, {}, {}
    for seed in SEEDS:
        raw = {k: np.full(slots.shape, np.nan) for k in ARMS}
        diag[seed] = {k: np.full(len(base), np.nan) for k in ARMS}
        folds = []
        for fit, held in data.folds(seed):
            h = np.searchsorted(data.train, held)
            reads, scans = forecast(data, inputs, geom, fit, held, score_scans=True)
            for k in ARMS:
                raw[k][h] = reads[k][np.arange(len(h))[:, None], slots[h]]
                diag[seed][k][h] = scans[k]
            folds.append(h)
        for k in ARMS:
            if not np.isfinite(raw[k]).all():
                raise ValueError('Missing a fitted training food.')
        for gain, limit in product((.125, .375, .75, 1.), (.15, .4)):
            after = shifted(base[..., 0], raw, gain, limit)
            diff = abs(after-gold)-abs(base[..., 0]-gold)
            trials.setdefault((gain, limit), []).extend(float(diff[h].mean()) for h in folds)
        oofs[seed] = raw
        diag[seed] = {k: float(np.mean(abs(value - gold[:, 0]))) for k, value in diag[seed].items()}
    rank = []
    for rule, values in trials.items():
        d = np.array(values).reshape(2, 5)
        eligible = bool(all(sum(delta < 0) >= 4 and delta.mean() < 0 for delta in d))
        rank.append({'rule': rule, 'folds': values, 'mean_ml': float(d.mean()), 'eligible': eligible})
    rank.sort(key=lambda v: v['mean_ml'])
    selected = next((r for r in rank if r['eligible']), None)
    archive = OUT/'calibrated-training.npz'
    np.savez_compressed(archive, ids=data.train, slots=slots, base=base,
        **{f'{seed}-{arm}': p for seed, obj in oofs.items() for arm, p in obj.items()})
    lock = OUT/'calibration-lock.json'
    atomic_json(lock, {'inputs': root['geometry_archive_sha256'], 'source_sha256': sha256(__file__),
                'trials': rank, 'selected': selected, 'training_oof_sha256': sha256(archive),
                'training_with_scan_mae_ml': diag, 'development_evaluations': 0})
    # Only the diagnostic scan regression reads development 3-D data after the RGB predictions are fixed.
    pred, _ = forecast(data, inputs, geom, data.train, data.val)
    with np.load(file) as z:
        np.testing.assert_array_equal(z['held_ids'], data.val)
        held_geom = z['held_geometry']
    dev_scan = {arm: np.exp(fitted_conversion(geom[data.train], held_geom, data.targets[data.train, 0], arm,
                     data.classes[data.train])[1].clip(-5., 9.3)) for arm in ARMS}
    actual = data.targets[data.val, None, 0]
    dev_raw = {arm: float(abs(p - actual).mean()) for arm, p in pred.items()}
    ref = open_ledger(shell.REFERENCE, data)
    reports = {}
    for name, chosen in (('locked', selected), ('train-best', rank[0])):
        candidate = ref.copy()
        if chosen:
            candidate[..., 0] = shifted(ref[..., 0], pred, *chosen['rule'])
        ledger = OUT/(name+'-calibrated.csv')
        save_predictions(ledger, data, candidate, data.val)
        np.testing.assert_array_equal(candidate, open_ledger(ledger, data))
        reports[name] = {'metrics': metrics(data, candidate, data.val), 'paired': paired(data, ref, candidate),
                         'ledger_sha256': sha256(ledger)}
    draw = np.random.default_rng(685).integers(0, len(data.val), (10000, len(data.val)))
    scan_deltas = {}
    for control in ('outer', 'shuffled'):
        difference = abs(dev_scan['filled']-actual[:, 0]) - abs(dev_scan[control]-actual[:, 0])
        scan_deltas[control] = {'mean_ml': float(difference.mean()),
                                'ci95_ml': np.quantile(difference[draw].mean(1), (.025, .975)).tolist()}
    final = {'training_lock_sha256': sha256(lock), 'single_rgb_ml': dev_raw, 'development': reports,
             'scan_calibrated_minus_control': scan_deltas,
             'with_scan_mae_ml': {k: float(abs(x-actual[:, 0]).mean()) for k, x in dev_scan.items()},
             'historical_test_evaluations': 0}
    atomic_json(OUT/'calibration-results.json', final)
    print('Training choice', selected, diag, 'development', final, flush=True)


if __name__ == '__main__':
    run()
