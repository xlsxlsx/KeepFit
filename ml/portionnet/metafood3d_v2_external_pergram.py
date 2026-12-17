"""Calibrate image-only, real-meal energy-density estimates on held MetaFood3D foods."""

from argparse import ArgumentParser
from itertools import product

import numpy as np
from scipy.linalg import solve

from . import metafood3d_v2_composition_mixture as mix
from . import metafood3d_v2_external_pergram_features as ext
from . import metafood3d_v2_target_joint as joint
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


METHODS = ('reference-only', 'composition', 'mass-times-density', 'density-ratio', 'raw-kcal-per-g')
WEIGHTS = (.125, .375, .75, 1.)


def project(train, held):
    mid = np.median(train, axis=(0, 1))
    spread = train.std((0, 1)).clip(.018)
    return tuple(((z-mid)/spread).clip(-5., 5.) for z in (train, held))


def fit_robust(a, b, labels):
    x = np.column_stack((np.ones(a.shape[0] * a.shape[1]), a.reshape(-1, a.shape[-1])))
    y = labels.reshape(len(x), -1)
    penalty = np.diag(np.r_[.001, np.full(a.shape[-1], 22.)])
    pred = []
    for j in range(y.shape[1]):
        w = np.ones(len(x))
        for _ in range(5):
            coeff = solve((x.T*w) @ x + penalty, (x.T*w) @ y[:, j], assume_a='pos')
            w = 1. / np.maximum(1., abs(y[:, j] - x @ coeff) / .30)
        pred.append(b @ coeff[1:] + coeff[0])
    return np.stack(pred, axis=-1)


def design(parent, nutrition):
    v, e = np.moveaxis(np.log(parent.clip(.01)), -1, 0)
    baseline = np.stack((v, e-v, .3 * (v-4.)**2), -1)
    n = np.log1p(nutrition.clip(0.) * np.array([1., 10., 10., 10.]))
    full, crop = n[..., 0, :], n[..., 1, :]
    return baseline, np.concatenate((baseline, full, crop, (full-crop)**2, full * (e-v)[..., None]), -1)


def forecast(train, held, p, q, truth, grams):
    a, ax = design(p, train)
    b, bx = design(q, held)
    pvol, penergy = np.moveaxis(np.log(p.clip(.01)), -1, 0)
    qvol, qenergy = np.moveaxis(np.log(q.clip(.01)), -1, 0)
    gold = np.log(truth[:, 1:2].clip(.01))
    mass = np.log(grams[:, None])
    labels = np.stack((gold - penergy, mass - pvol, np.broadcast_to(gold-mass, pvol.shape)), -1)
    base = fit_robust(*project(a, b), labels)
    fit = fit_robust(*project(ax, bx), labels)
    source_density = np.log(held[..., 0].mean(-1).clip(.05))
    raw = qvol + base[..., 1] + source_density
    raw_fit = np.log(train[..., 0].mean(-1).clip(.05))
    # Preserve the relative density signal while removing the overall cross-domain offset.
    external_delta = source_density - np.median(raw_fit - (gold-mass))
    outcomes = (base[..., 0], fit[..., 0], qvol-qenergy+fit[..., 1]+fit[..., 2],
                qvol-qenergy+base[..., 1]+external_delta, raw-qenergy)
    return dict(zip(METHODS, outcomes, strict=True))


def apply(q, delta, strength, scope, boundary):
    z = delta.clip(-.65, .65)
    if scope == 'protect-high':
        z = np.where((q >= boundary) & (z < 0), 0., z)
    elif scope == 'only-down':
        z = z.clip(max=0.)
    return q * np.exp(strength * z)


def run(stage):
    data = Development.load(PREPARED)
    grams, chemistry, book = mix.mixture_data(data)
    feature_path = ext.OUTPUT / 'image-density.npz'
    details = read_json(ext.OUTPUT / 'features.json')
    if details['dataset'] != data.fingerprint or details['sha256'] != sha256(feature_path):
        raise ValueError('Invalid external features.')
    with np.load(feature_path) as z:
        np.testing.assert_array_equal(z['inputs'], data.view_indices)
        feat = z['estimates'].astype(np.float64)
    raw, slots, models, _, parent_rules, limits, evidence = joint.sources(data)
    truth = data.targets[data.train].astype(np.float64)
    folds, base, nested = joint.nested_bases(data, raw, models, truth, parent_rules, limits)
    fit_x = feat[data.train[:, None], slots]
    lock_path = ext.OUTPUT / 'training-lock.json'
    proof = {'source_sha256': sha256(__file__), 'image_sha256': details['sha256'], 'workbook_sha256': book,
             'dataset': data.fingerprint, 'parent_sha256': evidence['baseline_development_sha256'],
             'historical_test_evaluations': 0}
    if stage == 'train':
        oof = {k: np.full(slots.shape, np.nan) for k in METHODS}
        boundary = np.empty((len(base), 1))
        for (f, h), inner in zip(folds, nested, strict=True):
            pred = forecast(fit_x[f], fit_x[h], inner[f], base[h], truth[f], grams[f])
            for key in oof:
                oof[key][h] = pred[key]
            boundary[h] = np.quantile(inner[f, :, 1], .75)
        recipe = {}
        trials = []
        old = abs(base[..., 1] - truth[:, 1:2])
        for key, step, scope in product(METHODS, WEIGHTS, ('all', 'protect-high', 'only-down')):
            if not np.isfinite(oof[key]).all():
                raise ValueError('Missing training food.')
            val = apply(base[..., 1], oof[key], step, scope, boundary)
            err = abs(val - truth[:, 1:2]) - old
            by_fold = np.asarray([err[h].mean() for _, h in folds])
            case = {'method': key, 'strength': step, 'scope': scope, 'kcal': float(err.mean()),
                    'folds': by_fold.tolist(), 'mape_pp': float(100. * (err / truth[:, 1:2]).mean())}
            case['eligible'] = bool((by_fold < 0.).sum() >= 4 and case['kcal'] < 0 and case['mape_pp'] <= 0.)
            trials.append(case)
        for k in ('reference-only', 'external'):
            options = [r for r in trials if r['eligible'] and ((r['method'] == 'reference-only') == (k == 'reference-only'))]
            recipe[k] = min(options, key=lambda c: c['kcal'], default=None)
        recipe['external-best-training'] = min((r for r in trials if r['method'] != 'reference-only'), key=lambda c: c['kcal'])
        by_food = fit_x[..., 0].mean(-1).mean(1)
        real = np.exp(chemistry[:, -1])
        diag = {'train_density_median': float(np.median(real)), 'external_density_median': float(np.median(by_food)),
                'density_pearson': float(np.corrcoef(by_food, real)[0, 1]), 'density_mae': float(abs(by_food - real).mean())}
        bank = ext.OUTPUT / 'training-oof.npz'
        np.savez_compressed(bank, ids=data.train, slots=slots, base=base, **oof)
        atomic_json(lock_path, {**proof, 'selection': recipe, 'oof_sha256': sha256(bank), 'trials': trials,
                                'diagnostic': diag, 'dev_evaluations': 0})
        print('External training lock', recipe, diag, flush=True)
        return
    locked = read_json(lock_path)
    if any(locked[k] != v for k, v in proof.items()):
        raise ValueError('Changed inputs since training lock.')
    ref = open_ledger(joint.tail.OUTPUT / 'locked-predictions.csv', data)
    pred = forecast(fit_x, feat[data.val], base, ref, truth, grams)
    results = {}
    for name, rule in locked['selection'].items():
        val = ref.copy()
        if rule:
            val[..., 1] = apply(ref[..., 1], pred[rule['method']], rule['strength'], rule['scope'],
                                np.quantile(base[..., 1], .75))
        ledger = ext.OUTPUT / (name + '-predictions.csv')
        save_predictions(ledger, data, val, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), val)
        results[name] = {'metrics': metrics(data, val, data.val), 'paired': paired(data, ref, val),
                         'ledger_sha256': sha256(ledger)}
    atomic_json(ext.OUTPUT / 'results.json', {**proof, 'results': results, 'lock_sha256': sha256(lock_path)})
    print('External development', {k: v['metrics'] for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
