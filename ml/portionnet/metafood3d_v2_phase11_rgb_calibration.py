"""Fit compact single-photo corrections with penalized physical-unit Huber regression."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase11_rgb_local_quantiles as local
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase11-rgb-calibration-v1')
BASES = ('global', 'size-calibration', 'geometry-aware', 'appearance-aware')
L2 = (.03, .15)
REWEIGHT = (0., .25)
BLEND = (.125, .25, .5, 1.)


def features(panel, fit_idx, held_idx, name):
    size, outline, depth, appearance = panel
    log = size.reshape(-1, 2)
    q, e = log.T
    low, high = np.quantile(q[fit_idx], [.25, .75])
    lowe, highe = np.quantile(e[fit_idx], [.25, .75])
    amount = np.column_stack((q, e, e - q, (q - high).clip(0), (low - q).clip(0),
                               (e - highe).clip(0), (lowe - e).clip(0)))
    if name == 'global':
        return np.ones((len(fit_idx), 1)), np.ones((len(held_idx), 1))
    if name in ('geometry-aware', 'appearance-aware'):
        physical = np.column_stack((outline.reshape(len(q), -1), depth.reshape(len(q), -1)))
        amount = np.column_stack((amount, physical))
    if name == 'appearance-aware':
        # Train-projected visual axes are shared across both corrected outcomes.
        a = appearance.reshape(len(q), -1).astype(np.float64)
        center = a[fit_idx].mean(0)
        td = a[fit_idx] - center
        rng = np.random.default_rng(7)
        random = rng.standard_normal((a.shape[1], 32))
        _, singular, vectors = np.linalg.svd(td @ random, full_matrices=False)
        modes = random @ vectors[:12].T
        amount = np.column_stack((amount, (a - center) @ modes / singular[:12].clip(.01)))
    center, spread = np.median(amount[fit_idx], 0), amount[fit_idx].std(0).clip(.025)

    def design(ids):
        z = ((amount[ids] - center) / spread).clip(-4., 4.)
        return np.column_stack((np.ones(len(ids)), z))

    return design(fit_idx), design(held_idx)


def fit_adjustment(x, query, known, held, actual, l2, reweight):
    steps = []
    for j in (0, 1):
        target = actual[:, j]
        reference = known[:, j]
        scale = target.mean()
        # The correction is a relative edit with a small physical-unit floor.
        amplitude = np.maximum(.15 * scale, reference)
        held_scale = np.maximum(.15 * scale, held[:, j])
        lhs = x * (amplitude / scale)[:, None]
        rhs = (target - reference) / scale
        w_base = 1. + reweight * np.clip((scale / target.clip(.05 * scale)) ** .4 - 1, 0., 4.)
        penalty = np.diag(np.r_[l2 * .2, np.full(x.shape[1] - 1, l2)])
        fit = np.zeros(x.shape[1])
        for _ in range(11):
            error = lhs @ fit - rhs
            w = w_base / np.maximum(1., np.abs(error) / .075)
            hessian = lhs.T @ (w[:, None] * lhs) / len(x) + penalty
            fit = np.linalg.solve(hessian, lhs.T @ (w * rhs) / len(x))
        steps.append((query @ fit).clip(-.45, .45) * held_scale)
    return np.column_stack(tuple(steps))


def fit_predict(known, held, anchor, base, actual, settings):
    train_shape, held_shape = anchor.shape, base.shape
    known_rows, held_rows = [x.shape[0] * x.shape[1] for x in (anchor, base)]
    s = tuple(np.concatenate((a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))) for a, b in zip(known, held, strict=True))
    a, b = np.arange(known_rows), np.arange(known_rows, known_rows + held_rows)
    prior, query = anchor.reshape(-1, 2), base.reshape(-1, 2)
    truth = np.repeat(actual, train_shape[1], 0)
    complete = {}
    prepared = {}
    for name, penalty, weights in settings:
        if name not in prepared:
            prepared[name] = features(s, a, b, name)
        x, y = prepared[name]
        complete[name, penalty, weights] = fit_adjustment(x, y, prior, query, truth, penalty, weights).reshape(held_shape)
    return complete


def select(data, train, anchor):
    target = data.targets[data.train].astype(float)
    config = [(mode, l2, reweight) for mode in BASES for l2 in L2 for reweight in REWEIGHT]
    maps = {}
    folds = []
    for i, j in data.folds(7):
        i, j = (np.searchsorted(data.train, ids) for ids in (i, j))
        folds.append(j)
        for key, values in fit_predict(local.subset(train, i), local.subset(train, j), anchor[i], anchor[j], target[i], config).items():
            maps.setdefault(key, np.full_like(anchor, np.nan))[j] = values
    if not all(np.isfinite(v).all() for v in maps.values()):
        raise ValueError('Out-of-fold calibration must cover each aligned image.')
    y = target[:, None]
    prior = np.abs(anchor - y)
    cutoff = np.quantile(target, .75, axis=0)
    trials = [[], []]
    for key, delta in maps.items():
        for amount in BLEND:
            prediction = (anchor + amount * delta).clip(0.)
            difference = np.abs(prediction - y) - prior
            avg = difference.mean(1)
            for j in (0, 1):
                wins = [float(avg[k, j].mean()) for k in folds]
                pooled = float(avg[:, j].mean())
                relative = float((difference[..., j] / y[..., j].clip(.005)).mean())
                large = float(avg[target[:, j] >= cutoff[j], j].mean())
                eligible = sum(x < 0. for x in wins) >= 4 and pooled < 0. and relative <= 0. and large <= 0.
                trials[j].append({'settings': key, 'strength': amount, 'fold_deltas': wins, 'fold_wins': sum(x < 0. for x in wins),
                                  'mae_delta': pooled, 'mape_delta_pct': 100 * relative, 'large_delta': large, 'eligible': eligible})

    def best(options):
        return min(options, key=lambda v: v['mae_delta'], default=None)

    choices = {'selected': [best(x for x in tr if x['eligible']) for tr in trials],
               'exploratory': [best(tr) for tr in trials],
               'global-only': [best(x for x in tr if x['settings'][0] == 'global') for tr in trials]}
    return choices, trials


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    a, slots, record = local.reference_predictions(data)
    bank, inputs = local.tail.features.inputs(data)
    train, depth = local.feature_rows(data, bank, data.train, slots, a, 'train')
    lock = OUTPUT / 'training-lock.json'
    evidence = {'source_sha256': sha256(__file__), 'input_module_sha256': sha256(local.__file__), 'dataset': data.fingerprint,
                **record, **inputs, 'train_depth_sha256': depth, 'test_evaluations': 0, 'images_per_prediction': 1}
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        selection, trials = select(data, train, a)
        atomic_json(lock, {**evidence, 'selection': selection, 'trials': trials, 'development_evaluations': 0})
        print(selection, flush=True)
        return
    protocol = read_json(lock)
    if any(protocol[k] != value for k, value in evidence.items()):
        raise ValueError('Training calibration protocol changed.')
    base = open_ledger(local.reference.PARENT, data)
    slots_dev = np.broadcast_to(np.arange(VIEWS), base.shape[:2])
    query, query_depth = local.feature_rows(data, bank, data.val, slots_dev, base, 'dev')
    settings = {tuple(rule['settings']) for rules in protocol['selection'].values() for rule in rules if rule}
    delta = fit_predict(train, query, a, base, data.targets[data.train].astype(float), sorted(settings))
    results = {}
    for name, decisions in protocol['selection'].items():
        if not any(decisions):
            continue
        prediction = base.copy()
        for j, decision in enumerate(decisions):
            if decision:
                prediction[..., j] = (base[..., j] + decision['strength'] * delta[tuple(decision['settings'])][..., j]).clip(0.)
        path = OUTPUT / f'{name}-predictions.csv'
        if path.exists():
            raise FileExistsError(path)
        save_predictions(path, data, prediction, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), prediction)
        results[name] = {'metrics': metrics(data, prediction, data.val), 'paired': paired(data, base, prediction),
                         'subgroups': local.summarize_groups(data, base, prediction), 'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', {'reference': metrics(data, base, data.val), 'results': results,
                'training_lock_sha256': sha256(lock), 'dev_depth_sha256': query_depth,
                'development_evaluations': len(results), 'test_evaluations': 0})
    print({name: result['metrics']['selection_score'] for name, result in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
