"""Calibrate single-photo estimates using conditional residual medians of held objects."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_phase7_scale_pairs as reference
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase11-rgb-local-quantiles-v1')
MODES = ('quantity', 'quantity-and-outline', 'with-depth', 'with-appearance')
NEIGHBORS = (32, 96, 192)
STRENGTHS = (.0625, .125, .25, .5, 1.)
UNITS = ('physical', 'log')
WEIGHTING = ('median', 'sign-certain')


def reference_predictions(data):
    base, slots, energy = tail.incumbent.updated_reference(data)
    lock = read_json(reference.OUTPUT / 'training-lock.json')
    archive = reference.OUTPUT / 'training-oof.npz'
    if lock['oof_sha256'] != sha256(archive) or lock['phase6_sha256'] != sha256(reference.PARENT):
        raise ValueError('Cannot reconstruct the exact frozen volume-only training forecast.')
    with np.load(archive, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['ids'], data.train)
        np.testing.assert_array_equal(arrays['slots'], slots)
        aligned = np.arange(len(slots))[:, None], slots
        held = base[aligned].copy()
        held[..., 0] = tail.apply(held[..., 0], arrays['phase6'][aligned], reference.PARENT_STRENGTH)
        held[..., 1] = energy
    return held, slots, {'reference_archive_sha256': sha256(archive), 'reference_ledger_sha256': sha256(reference.PARENT)}


def feature_rows(data, bank, ids, slots, forecast, split):
    rgb, outline, geo = bank
    row = ids[:, None], slots
    depth, proof = tail.features.read_features(data, split, ids, slots)
    size = np.log1p(forecast)
    focus = np.stack((outline[row][..., 0], outline[row][..., 3], outline[row][..., 5],
                      outline[row][..., 1] - outline[row][..., 2]), axis=-1)
    geometry = geo[row]
    physical = np.stack((geometry[..., 10], geometry[..., 17] - geometry[..., 15], geometry[..., 18],
                         geometry[..., 20] - 1.5 * geometry[..., 19], depth[..., 2], depth[..., 3]), axis=-1)
    crop, full, part = (tail.features.common.unit(x[row]) for x in rgb)
    appearance = np.concatenate((np.sqrt(.5) * crop, .5 * full, .5 * part), axis=-1)
    return (size, focus, physical, appearance), proof['archive_sha256']


def query_distances(known, query):
    norms = []
    for a, b in zip(known[:3], query[:3], strict=True):
        a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
        median = np.median(a, axis=0)
        width = np.std(a, axis=0).clip(.05)
        a, b = (np.clip((x - median) / width, -5., 5.) for x in (a, b))
        distance = (np.square(b).mean(1, keepdims=True) + np.square(a).mean(1) - 2. * b @ a.T / a.shape[1]).clip(0.)
        norms.append(distance)
    a, b = known[-1].reshape(-1, known[-1].shape[-1]), query[-1].reshape(-1, query[-1].shape[-1])
    center = a.mean(0)
    a, b = (tail.features.common.unit(t - center) for t in (a, b))
    visual = (1. - b @ a.T).clip(0.)
    quantity, shape, depth = norms
    return dict(zip(MODES, (quantity, quantity + .35 * shape, quantity + .35 * shape + .25 * depth,
                            quantity + .35 * shape + .25 * depth + 1.5 * visual), strict=True))


def weighted_median(weight, sample):
    order = np.argsort(sample, axis=-1)
    sorted_weight = np.take_along_axis(weight, order, axis=-1)
    slot = (sorted_weight.cumsum(-1) < .5).sum(-1).clip(0, sample.shape[-1] - 1)
    index = np.take_along_axis(order, slot[..., None], axis=-1)
    return np.take_along_axis(sample, index, axis=-1)[..., 0]


def candidates(known, query, base, target, query_base, requested=None):
    views = base.shape[1]
    y = target[:, None]
    labels = {'physical': (y - base).reshape(-1, 2), 'log': (np.log1p(y) - np.log1p(base)).reshape(-1, 2)}
    reference_scale = target.mean(0)
    out = {}
    for mode, distance in query_distances(known, query).items():
        for n in NEIGHBORS:
            if requested and not any(key[:2] == (mode, n) for key in requested):
                continue
            index = np.argpartition(distance, n - 1, axis=-1)[:, :n]
            selected = np.take_along_axis(distance, index, axis=-1)
            radius = selected.max(-1, keepdims=True).clip(.03)
            votes = np.exp(-2. * selected / radius)
            # Downweight neighboring views when the same specimen repeatedly enters the list.
            counts = (index[:, :, None] // views == index[:, None, :] // views).sum(-1)
            w = votes / counts
            w /= w.sum(-1, keepdims=True)
            for unit, residual in labels.items():
                evidence = residual[index]
                vote = np.broadcast_to(w[:, None], (len(w), 2, n))
                residuals = evidence.transpose(0, 2, 1)
                median = weighted_median(vote, residuals)
                sign_support = (vote * (np.sign(residuals) == np.sign(median)[..., None])).sum(-1)
                answer = (median.clip(-.5, .5) if unit == 'log' else median.clip(-.5 * reference_scale, .5 * reference_scale))
                for style in WEIGHTING:
                    key = mode, n, unit, style
                    if requested and key not in requested:
                        continue
                    correction = answer.copy()
                    if style == 'sign-certain':
                        correction *= ((sign_support - .55) / .2).clip(0., 1.)
                    out[key] = correction.reshape(query_base.shape)
    return out


def apply(reference, delta, strength, unit):
    if unit == 'log':
        return tail.apply(reference, delta, strength)
    return (reference + strength * delta).clip(0.)


def subset(array, indices):
    return tuple(x[indices] for x in array)


def fit_select(data, train, base):
    truth = data.targets[data.train].astype(np.float64)
    shifts = {}
    folds = []
    for fit, held in data.folds(7):
        a, b = (np.searchsorted(data.train, i) for i in (fit, held))
        for key, value in candidates(subset(train, a), subset(train, b), base[a], truth[a], base[b]).items():
            shifts.setdefault(key, np.full_like(base, np.nan))[b] = value
        folds.append(b)
    if not all(np.isfinite(s).all() for s in shifts.values()):
        raise ValueError('The correction predictions do not cover all original aligned training views.')
    gold = truth[:, None]
    old = np.abs(base - gold)
    small, large = truth <= np.quantile(truth, .25, axis=0), truth >= np.quantile(truth, .75, axis=0)
    trials = [[], []]
    for rule, values in shifts.items():
        for strength in STRENGTHS:
            predicted = apply(base, values, strength, rule[2])
            change = (np.abs(predicted - gold) - old).mean(1)
            for j in (0, 1):
                fold_delta = [float(change[fold, j].mean()) for fold in folds]
                total, low, high = float(change[:, j].mean()), float(change[small[:, j], j].mean()), float(change[large[:, j], j].mean())
                wins = sum(x < 0. for x in fold_delta)
                trials[j].append({'rule': list(rule), 'strength': strength, 'fold_mean_change': fold_delta, 'fold_wins': wins,
                                  'mean_change': total, 'small_change': low, 'large_change': high,
                                  'eligible': wins >= 4 and total < 0. and low <= 0. and high <= 0.})
    choose = lambda seq: min(seq, key=lambda row: row['mean_change'], default=None)
    conservative = [choose(v for v in end if v['eligible']) for end in trials]
    exploratory = [choose(end) for end in trials]
    return conservative, exploratory, trials


def summarize_groups(data, base, estimates):
    y = data.targets[data.val].astype(float)
    t = data.targets[data.train].astype(float)
    groups = []
    for j in (0, 1):
        out = np.zeros(len(data.val), dtype=bool)
        for mask in np.unique(data.classes[data.val]):
            jdx = data.classes[data.val] == mask
            local = t[data.classes[data.train] == mask, j]
            if len(local):
                out[jdx] = y[jdx, j] > max(local)
        a = np.abs(base[..., j] - y[:, j, None]).mean(1)
        b = np.abs(estimates[..., j] - y[:, j, None]).mean(1)
        groups.append({'above_its_class_training_max': {'objects': int(out.sum()), 'before': float(a[out].mean()), 'after': float(b[out].mean())},
                       'opposite_group': {'objects': int((~out).sum()), 'before': float(a[~out].mean()), 'after': float(b[~out].mean())}})
    return groups


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    train_anchor, slots, ref_proof = reference_predictions(data)
    bank, assets = tail.features.inputs(data)
    known, depth_sha = feature_rows(data, bank, data.train, slots, train_anchor, 'train')
    train_lock = OUTPUT / 'training-lock.json'
    protocol = {'source_sha256': sha256(__file__), 'dataset': data.fingerprint, **ref_proof, **assets,
                'train_depth_sha256': depth_sha, 'test_evaluations': 0, 'images_per_prediction': 1}
    if stage == 'train':
        if train_lock.exists():
            raise FileExistsError(train_lock)
        accepted, exploratory, trials = fit_select(data, known, train_anchor)
        atomic_json(train_lock, {**protocol, 'selected': accepted, 'exploratory': exploratory, 'trials': trials, 'development_evaluations': 0})
        print('Accepted and exploratory', accepted, exploratory, flush=True)
        return
    lock = read_json(train_lock)
    if any(lock[k] != x for k, x in protocol.items()):
        raise ValueError('Training and development protocols must match.')
    dev = open_ledger(reference.PARENT, data)
    dev_slots = np.broadcast_to(np.arange(VIEWS), dev.shape[:2])
    images, dev_depth_sha = feature_rows(data, bank, data.val, dev_slots, dev, 'dev')
    truth = data.targets[data.train].astype(float)
    requested = {tuple(row['rule']) for arm in ('selected', 'exploratory') for row in lock[arm] if row}
    corrections = candidates(known, images, train_anchor, truth, dev, requested)
    results = {}
    for name in ('selected', 'exploratory'):
        rows = lock[name]
        if not any(rows):
            continue
        pred = dev.copy()
        for j, row in enumerate(rows):
            if row:
                rule = tuple(row['rule'])
                pred[..., j] = apply(dev[..., j], corrections[rule][..., j], row['strength'], rule[2])
        path = OUTPUT / f'{name}-predictions.csv'
        if path.exists():
            raise FileExistsError(path)
        save_predictions(path, data, pred, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), pred)
        results[name] = {'metrics': metrics(data, pred, data.val), 'paired': paired(data, dev, pred),
                         'subgroups': summarize_groups(data, dev, pred), 'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', {'reference': metrics(data, dev, data.val), 'results': results,
                'training_lock_sha256': sha256(train_lock), 'dev_depth_sha256': dev_depth_sha,
                'development_evaluations': len(results), 'test_evaluations': 0})
    print({name: row['metrics']['selection_score'] for name, row in results.items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train', 'evaluate'))
    run(cli.parse_args().stage)
