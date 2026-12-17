"""Learn the single-image volume error associated with view geometry separately from portion bias."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import metafood3d_v2_target_volume as base
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-target-volume-view-v1')
KEYS = ('metric', 'thickness')
READOUTS = ('raw', 'ratio')
PENALTIES = (.08, .45)
STRENGTHS = (.25, .5, 1.)


def nearby_pose(fit, held, values, bandwidth):
    query_trials = np.prod(held['guarded'].shape[:2], dtype=int)
    votes = np.zeros((query_trials, len(fit['guarded'])), np.float32)
    for x, q, share in zip(fit['semantic'], held['semantic'], (.7, .3), strict=True):
        mu = x.mean((0, 1))
        anchor = base.visual_input.unit(x.mean(1) - mu)
        observer = base.visual_input.unit(q.reshape(query_trials, -1) - mu)
        votes += share * (observer @ anchor.T)
    strength = bandwidth * (votes - votes.max(-1, keepdims=True))
    weights = np.exp(strength)
    weights /= weights.sum(1, keepdims=True)
    same = {key: np.einsum('ij,jk->ik', weights, a.mean(1)).reshape(*held['guarded'].shape[:2], -1)
            for key, a in values.items()}
    return votes, same


def standardize(fit, held):
    all_rows = fit.reshape(-1, fit.shape[-1])
    loc = np.median(all_rows, axis=0)
    p05, p95 = np.quantile(all_rows, (.05, .95), axis=0)
    dev = ((p95 - p05) / 3.2897).clip(.04)
    return [((x - loc) / dev).clip(-5., 5.) for x in (fit, held)]


def solve_ridge(x, y, penalty, symmetric):
    x = x.reshape(-1, x.shape[-1])
    y = y.ravel()
    x_mean = np.zeros(x.shape[1]) if symmetric else x.mean(0)
    y_mean = 0. if symmetric else np.median(y)
    x = x - x_mean
    y = y - y_mean
    size = np.median(np.abs(y)) + 1e-3
    weight = np.ones(len(y))
    alpha = penalty * np.eye(x.shape[1])
    for _ in range(8):
        w = weight / weight.sum()
        result = np.linalg.solve((x.T * w) @ x + alpha, x.T @ (y * w))
        miss = (x @ result - y) / size
        weight = 1. / np.hypot(miss, .45)
    return x_mean, y_mean, result


def forecast(model, x):
    return (x - model[0]) @ model[2] + model[1]


def infer(train, query, truth):
    known, held = base.features(train, query, truth)
    original = train['guarded'][..., 0]
    center, estimates = {}, {}
    for name in KEYS:
        x, q = standardize(known[name], held[name])
        center[name] = (x, q, x - x.mean(1, keepdims=True))
    for bandwidth in (11., 23.):
        _, reference_pose = nearby_pose(train, query, {k: p[0] for k, p in center.items()}, bandwidth)
        for name, mode, penalty in product(KEYS, READOUTS, PENALTIES):
            x, q, difference = center[name]
            ref = reference_pose[name]
            residual = truth[:, None] - original if mode == 'raw' else np.log1p(truth[:, None]) - np.log1p(original)
            span = 70. if mode == 'raw' else .22
            within = residual - residual.mean(1, keepdims=True)
            # During training, using other views of that same labelled specimen removes its true amount exactly.
            # For a single-image query, estimate its neutral pose from other training specimens solely by RGB similarity.
            pose = solve_ridge(difference, within, penalty, True)
            query_pose = forecast(pose, q - ref).clip(-span, span)
            object_effect = solve_ridge(x.mean(1), residual.mean(1), penalty, False)
            normal_amount = forecast(object_effect, .5 * q + .5 * ref).clip(-span, span)
            stem = f'{name}/{mode}/{penalty:g}/{bandwidth:g}'
            estimates[f'pose/{stem}'] = (query_pose, mode)
            estimates[f'split/{stem}'] = (query_pose + normal_amount, mode)
    for mode, key, penalty in product(READOUTS, KEYS, PENALTIES):
        x, q, _ = center[key]
        residual = truth[:, None] - original if mode == 'raw' else np.log1p(truth[:, None]) - np.log1p(original)
        pooled = solve_ridge(x, residual, penalty, False)
        span = 70. if mode == 'raw' else .22
        estimates[f'pooled/{key}/{mode}/{penalty:g}'] = (forecast(pooled, q).clip(-span, span), mode)
    return estimates


def select(data, bank):
    from .metafood3d_v2_selective_rgb import bins, quantify
    objects = data.train
    truth = data.targets[objects, 0].astype(np.float64)
    masks = {k: np.zeros(len(objects), bool) for k in bins(data, objects, objects, 0)}
    estimates, groups = {}, []
    for number, (fit, held) in enumerate(data.folds(7), 1):
        f, h = (np.searchsorted(objects, i) for i in (fit, held))
        groups.append(h)
        for tag, mask in bins(data, fit, held, 0).items():
            masks[tag][h] = mask
        for name, (value, mode) in infer(base.subset(bank, f), base.subset(bank, h), truth[f]).items():
            estimates.setdefault(name, (np.full(bank['guarded'].shape[:2], np.nan), mode))[0][h] = value
        print(f'RGB pose and amount calibration fold {number}/5', flush=True)
    anchor = bank['guarded'][..., 0]
    actual = truth[:, None]
    trials = []
    for arm, (shift, mode) in estimates.items():
        if not np.isfinite(shift).all():
            raise ValueError('Expected all original training views in the OOF outcomes.')
        for w in STRENGTHS:
            forecast_value = base.update(anchor, shift, mode, w)
            scores = quantify(forecast_value, anchor, actual, masks)
            difference = np.abs(forecast_value - actual) - np.abs(anchor - actual)
            fold_changes = [float(difference[h].mean()) for h in groups]
            passed = sum(d < 0 for d in fold_changes) >= 4 and scores['overall'] < 0 and all(scores[k] <= 0 for k in (*masks, 'mape_pp'))
            trials.append({'arm': arm, 'mode': mode, 'strength': w, 'passed': passed, 'fold_changes_ml': fold_changes, **scores})
    trials.sort(key=lambda row: row['overall'])
    return trials


def run(stage):
    from .metafood3d_v2_selective_rgb import bins, open_ledger, paired, quantify
    data = base.Development.load(base.PREPARED)
    upstream = base.OUTPUT / 'training-lock.json'
    evidence = read_json(upstream)
    saved_oof = base.OUTPUT / 'training-oof.npz'
    if evidence['dataset'] != data.fingerprint or sha256(saved_oof) != evidence['oof_sha256'] or evidence['source_sha256'] != sha256(base.__file__):
        raise ValueError('The signed base fold predictions and silhouette features must match.')
    parents, _, _, _, _, slots, _ = base.guard.load(data)
    visual, _, dino = base.visual_input.rgb_inputs(data)
    with np.load(saved_oof, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['ids'], data.train)
        np.testing.assert_array_equal(arrays['slots'], slots)
        protected = arrays['protected']
    bank, sources = base.panel(data, data.train, slots, 'train', parents, protected, visual)
    signatures = {'dataset': data.fingerprint, 'prior_lock_sha256': sha256(upstream), 'source_sha256': sha256(__file__),
                  'dino_sha256': dino, 'rgb_geometry': sources}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    if stage == 'train':
        trials = select(data, bank)
        options = {'lowest-oof-mae': trials[0], 'fully-protected': next((r for r in trials if r['passed']), None),
                   **{f'{kind}-lowest-mae': next(r for r in trials if r['arm'].split('/')[0] == kind)
                      for kind in ('pose', 'split', 'pooled')}}
        atomic_json(lock, {**signatures, 'choice': options, 'trials': trials, 'historical_test_evaluations': 0})
        print(options, flush=True)
        return
    frozen = read_json(lock)
    if any(frozen[tag] != value for tag, value in signatures.items()):
        raise ValueError('Development must reuse the exact training-fitted recipe.')
    main = open_ledger(base.guard.tail.OUTPUT / 'locked-predictions.csv', data)
    phase6 = open_ledger(base.guard.rgb.frozen.REFERENCE, data)
    all_angles = np.broadcast_to(np.arange(base.VIEWS), main.shape[:2])
    dev, source = base.panel(data, data.val, all_angles, 'dev', phase6, main, visual)
    estimates = infer(bank, dev, data.targets[data.train, 0].astype(np.float64))
    truth = data.targets[data.val, 0:1].astype(np.float64)
    groups = bins(data, data.train, data.val, 0)
    outputs = {}
    for name, row in frozen['choice'].items():
        if not row:
            continue
        shift, mode = estimates[row['arm']]
        result = main.copy()
        result[..., 0] = base.update(main[..., 0], shift, mode, row['strength'])
        ledger = OUTPUT / f'{name}-predictions.csv'
        base.save_predictions(ledger, data, result, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), result)
        delta = np.abs(result[..., 0] - truth).mean(1) - np.abs(main[..., 0] - truth).mean(1)
        outputs[name] = {'training_rule': row, 'development': base.metrics(data, result, data.val),
                         'paired_vs_protected': paired(data, main, result),
                         'development_volume_strata': quantify(result[..., 0], main[..., 0], truth, groups),
                         'slight_change_without_best_object': float(np.delete(delta, delta.argmin()).mean()),
                         'improved_objects': int((delta < 0).sum()), 'ledger_sha256': sha256(ledger)}
        print(name, outputs[name], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock),
                'development_sources': source, 'results': outputs, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    with threadpool_limits(limits=3):
        run(parser.parse_args().stage)
