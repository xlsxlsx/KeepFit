"""Train single-image residual and direct quantity models with held-food validation."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_single_structure_features as structure
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = structure.OUTPUT
REF = OUTPUT.parent / 'portionnet-selective-rgb-tail-v1'
ALIGNED = OUTPUT.parent / 'portionnet-target-joint-v1'
BANKS = ('appearance', 'structure', 'combined')
HEADS = ('direct', 'residual', 'consensus', 'robust')
STRENGTHS = (.125, .375, .75, 1.)
SEEDS = (7, 53)


def load_inputs(data):
    sources = read_json(OUTPUT / 'image-features.json')
    if sources['sha256'] != sha256(structure.ARCHIVE) or sources['dataset'] != data.fingerprint:
        raise ValueError('Mismatched structure feature file.')
    with np.load(structure.ARCHIVE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['view_indices'], data.view_indices)
        descriptors = z['descriptors'].astype(np.float32)
    visual, outline, _ = common.rgb_inputs(data)
    inputs = {'appearance': [(visual[0], .7), (visual[1], .3)], 'silhouette': [(outline, 1.)]}
    # Split each stage before normalization, giving shallow and deep cues equal influence.
    stages = np.split(descriptors, (384, 1152), axis=-1)
    inputs['structure'] = [(stage[:, :, framing], 1. / 6.) for stage in stages for framing in (0, 1)]
    path = ALIGNED / 'review-predictions.npz'
    if read_json(ALIGNED / 'results.json')['raw_prediction_sha256'] != sha256(path):
        raise ValueError('Mismatched grouped out-of-fold baseline.')
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['train_ids'], data.train)
        baseline = z['oof-protected'].astype(np.float64)
        slots = z['train_slots']
    return inputs, baseline, slots, sources['sha256']


def design(x, fit, query, slots):
    fit_views = x[fit]
    offset = fit_views.mean((0, 1))
    scale = fit_views.std((0, 1)).clip(.001)
    def normalize(raw):
        return common.unit(((raw - offset) / scale).clip(-6., 6.))
    anchors = normalize(fit_views.mean(1))
    a = normalize(x[fit[:, None], slots])
    b = normalize(x[query])
    def kernel(rows):
        dot = rows @ anchors.T
        return dot + .6 * np.exp(3. * (dot - 1.))
    return kernel(a), kernel(b)


def kernel_features(left, right):
    # SVD of the observed training design supplies one common scale for all shrinkage penalties.
    flat = left.reshape(-1, left.shape[-1]).astype(np.float64)
    center = flat.mean(0)
    u, s, vt = np.linalg.svd(flat - center, full_matrices=False)
    n = min(120, len(s))
    x = u[:, :n] * s[:n]
    query = (right.astype(np.float64) - center) @ vt[:n].T
    return x, query, s[:n]


def heads(a, b, reference, label):
    x, query, s = kernel_features(a, b)
    anchor = np.log1p(reference)
    expected = np.broadcast_to(np.log1p(label)[:, None], anchor.shape)
    residual = expected - anchor
    # Consensus is the correction common to the three different OOF views of a training food.
    values = (expected, residual, np.broadcast_to(np.median(residual, 1, keepdims=True), residual.shape))
    labels = np.concatenate(values, -1).reshape(len(x), -1)
    mean = labels.mean(0)
    penalty = np.median(s ** 2) * 3. + .8
    beta = (x.T @ (labels - mean)) / (s[:, None] ** 2 + penalty)
    direct, offset, consensus = np.split(query @ beta + mean, 3, axis=-1)
    target = residual.reshape(len(x), -1)
    design = np.column_stack((np.ones(len(x)), x))
    ridge = np.diag(np.r_[1.e-6, np.full(len(s), penalty)])
    robust = []
    for j in range(2):
        coeff = np.r_[mean[2 + j], beta[:, 2 + j]]
        for _ in range(5):
            w = 1. / np.maximum(1., np.abs(target[:, j] - design @ coeff) / .20)
            coef_system = (design.T * w) @ design + ridge
            coeff = solve(coef_system, (design.T * w) @ target[:, j], assume_a='pos')
        robust.append(query @ coeff[1:] + coeff[0])
    return {'direct': direct, 'residual': offset, 'consensus': consensus, 'robust': np.stack(robust, -1)}


def forecast(data, inputs, reference, slots, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('A query specimen entered training.')
    f = np.searchsorted(data.train, fit)
    banks = {}
    for name, parts in inputs.items():
        left = right = 0.
        for block, weight in parts:
            a, b = design(block, fit, query, slots[f])
            left, right = left + weight * a, right + weight * b
        banks[name] = left, right
    configs = {'appearance': (.85, 0., .15), 'structure': (0., .85, .15), 'combined': (.45, .40, .15)}
    out = {}
    for name, weights in configs.items():
        a, b = [sum(weight * banks[k][side] for weight, k in zip(weights, ('appearance', 'structure', 'silhouette')))
                for side in (0, 1)]
        for head, p in heads(a, b, reference[f], data.targets[fit]).items():
            out[name + '-' + head] = p
    return out


def apply(base, suggested, key, weight):
    z = np.log1p(base)
    delta = suggested - z if key.endswith('-direct') else suggested
    return np.expm1((z + weight * delta.clip(-.65, .65)).clip(0., 10.))


def train(data, inputs, base, slots, proof):
    truth = data.targets[data.train, None]
    rows, archives = {}, {}
    for seed in SEEDS:
        folds = data.folds(seed)
        values = {k + '-' + h: np.full_like(base, np.nan) for k, h in product(BANKS, HEADS)}
        positions = []
        for fit, query in folds:
            idx = np.searchsorted(data.train, query)
            positions.append(idx)
            raw = forecast(data, inputs, base, slots, fit, query)
            for name in values:
                values[name][idx] = raw[name][np.arange(len(idx))[:, None], slots[idx]]
        archives[seed] = values
        for key, val in values.items():
            if not np.isfinite(val).all():
                raise ValueError('Incomplete held-food predictions.')
            for strength in STRENGTHS:
                candidate = apply(base, val, key, strength)
                delta = (abs(candidate - truth) - abs(base - truth)).mean(1)
                entry = rows.setdefault((key, strength), [])
                entry.extend([delta[p].mean(0).tolist() for p in positions])
        print('Grouped fits complete', seed, flush=True)
    screens = {}
    for family in (*BANKS, 'all'):
        choices = []
        for t in (0, 1):
            trials = []
            for (name, strength), changes in rows.items():
                if family != 'all' and not name.startswith(family + '-'):
                    continue
                d = np.asarray(changes)[:, t]
                if (d[:5].mean() < 0 and d[5:].mean() < 0 and (d < 0).sum() >= 7):
                    trials.append((d.mean(), name, strength))
            trials.append((0., 'baseline', 0.))
            loss, key, weight = min(trials)
            choices.append({'method': key, 'weight': weight, 'mean_change': float(loss)})
        screens[family] = choices
    saved = OUTPUT / 'training-oof.npz'
    np.savez_compressed(saved, ids=data.train, slots=slots, base=base, **archives[SEEDS[0]])
    lock = {**proof, 'seeds': SEEDS, 'selection': screens, 'training_oof_sha256': sha256(saved),
            'fold_changes': [{'name': k, 'weight': w, 'folds': v} for (k, w), v in rows.items()]}
    atomic_json(OUTPUT / 'training-lock.json', lock)
    print('Training choices', screens, flush=True)


def arm_prediction(base, raw, row):
    result = base.copy()
    for t, sel in enumerate(row):
        key = sel['method']
        if key != 'baseline':
            result[..., t] = apply(base[..., t], raw[key][..., t], key, sel['weight'])
    return result


def run(stage):
    data = Development.load(PREPARED)
    inputs, base, slots, signature = load_inputs(data)
    proof = {'source_sha256': sha256(__file__), 'features_sha256': signature, 'dataset': data.fingerprint,
             'images_per_prediction': 1, 'historical_test_evaluations': 0}
    if stage == 'train':
        return train(data, inputs, base, slots, proof)
    lockfile = OUTPUT / 'training-lock.json'
    lock = read_json(lockfile)
    if any(lock[k] != v for k, v in proof.items()):
        raise ValueError('Training choices or features are stale.')
    ref_file = REF / 'locked-predictions.csv'
    if sha256(ref_file) != read_json(REF / 'results.json')['ledger_sha256']:
        raise ValueError('Reference changed.')
    ref = open_ledger(ref_file, data)
    raw = forecast(data, inputs, base, slots, data.train, data.val)
    results = {}
    for family, choices in lock['selection'].items():
        forecasted = arm_prediction(ref, raw, choices)
        path = OUTPUT / (family + '-predictions.csv')
        save_predictions(path, data, forecasted, data.val)
        np.testing.assert_array_equal(forecasted, open_ledger(path, data))
        results[family] = {'metrics': metrics(data, forecasted, data.val), 'paired': paired(data, ref, forecasted),
                           'ledger_sha256': sha256(path)}
    print({k: v['metrics'] for k, v in results.items()}, flush=True)
    atomic_json(OUTPUT / 'results.json', {**proof, 'lock_sha256': sha256(lockfile), 'results': results,
                'baseline': metrics(data, ref, data.val)})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
