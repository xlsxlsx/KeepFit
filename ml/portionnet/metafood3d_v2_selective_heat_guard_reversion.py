"""Test selective reversion of both upward and downward RGB heat adjustments."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_heat_guard as previous
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-selective-heat-guard-reversion-v1')
QUANTILES = (.45, .55, .65, .75)
CONFIDENCE = (None, -.25, 0., .25)
SHRINK = (.50, 1.)
SIGN = ('both', 'downward', 'upward')
rgb = previous.rgb


def stratum_risk(anchor, heads, foreground, parent):
    features = previous.feature_panel(anchor, heads, foreground)['energy-volume-heads-and-shape']
    step = np.log1p(parent) - np.log1p(anchor[..., 1])
    return np.concatenate((features, step[..., None] * 30., np.abs(step[..., None]) * 30.), axis=-1)


def confidence_model(anchor, heads, foreground, parent, y, held, held_heads, held_foreground, held_parent):
    a = anchor[..., 1]
    proposed = parent - a
    alive = np.abs(proposed) > 1e-10
    if not alive.any():
        raise ValueError('A confidence fit needs previously edited training views.')
    gain = np.abs(a - y[:, None]) - np.abs(parent - y[:, None])
    normalized = (gain[alive] / np.abs(proposed[alive])).clip(-1., 1.)
    features = stratum_risk(anchor, heads, foreground, parent)[alive]
    future = stratum_risk(held, held_heads, held_foreground, held_parent)
    return previous.fit_ridge(features, normalized, future, regular=.20)


def refit_parent(anchor, heads, y, local_fit, groups, earlier, latest):
    held_crossfit = np.full(anchor.shape[:2], np.nan)
    for _, held in groups:
        query = np.intersect1d(local_fit, held)
        if not len(query):
            continue
        nested_fit = np.setdiff1d(local_fit, query)
        holdout, _ = previous.parent_predictions(anchor[nested_fit], heads[nested_fit], y[nested_fit],
                                                  anchor[query], heads[query], earlier, latest, (1,))
        held_crossfit[query] = holdout[..., 1]
    values = held_crossfit[local_fit]
    if not np.isfinite(values).all():
        raise ValueError('Confidence labels require fitted RGB quantities for every training-only held view.')
    return values


def changed(parent, anchor, guide_eligible, gain, threshold, strength, direction):
    delta = anchor - parent
    if threshold is not None:
        guide_eligible = guide_eligible & (gain <= threshold)
    if direction == 'downward':
        guide_eligible = guide_eligible & (delta > 0.)
    elif direction == 'upward':
        guide_eligible = guide_eligible & (delta < 0.)
    return np.where(guide_eligible, parent + strength * delta, parent)


def fit_split(data, a, heads, foreground, earlier, latest, seed, only=None):
    y = data.targets[data.train].astype(float)
    x = previous.feature_panel(a, heads, foreground)
    f = lambda ids: np.searchsorted(data.train, ids)
    groups = [(f(known), f(held)) for known, held in data.folds(seed)]
    nested_groups = [(f(known), f(held)) for known, held in data.folds(17 + seed)]
    b = a[..., 1]
    parent = np.full_like(b, np.nan)
    gain = np.full_like(b, np.nan)
    active = {(k, q): np.zeros(b.shape, bool) for k, q in product(previous.RISK_FEATURES, QUANTILES)}
    masks = {k: np.zeros(len(b), bool) for k in rgb.bins(data, data.train, data.train, 1)}
    for known, held in groups:
        old, _ = previous.parent_predictions(a[known], heads[known], y[known], a[held], heads[held], earlier, latest, (1,))
        parent[held] = old[..., 1]
        inner = refit_parent(a, heads, y, known, nested_groups, earlier, latest)
        train_x, held_x = [{k: q[i] for k, q in x.items()} for i in (known, held)]
        r1, r2, _ = previous.risk_fitted(a[known], train_x, y[known, 1], held_x)
        gain[held] = confidence_model(a[known], heads[known], foreground[known], inner, y[known, 1],
                                      a[held], heads[held], foreground[held], parent[held])
        for key, q in active:
            active[key, q][held] = r2[key] >= np.quantile(r1[key], q)
        for name, group in rgb.bins(data, data.train[known], data.train[held], 1).items():
            masks[name][held] = group
    if not (np.isfinite(parent).all() and np.isfinite(gain).all()):
        raise ValueError('Each specimen requires an independently held confidence estimate.')
    trials = []
    for k, q, cut, strength, direction in (only or product(previous.RISK_FEATURES, QUANTILES, CONFIDENCE, SHRINK, SIGN)):
        forecast = changed(parent, b, active[k, q], gain, cut, strength, direction)
        card = previous.changes(forecast, parent, b, y[:, 1:2], masks, [h for _, h in groups])
        from_previous, from_phase6 = card['relative_to_tail_guard'], card['relative_to_phase6']
        support = (from_previous['overall'] <= 0. and from_previous['largest'] < 0.
                   and card['outer_folds_not_worsened'] >= 4
                   and all(from_phase6[m] <= 0. for m in ('overall', 'largest', 'smallest', 'above_class_max', 'within_class_range', 'mape_pp')))
        trials.append({'rule': (k, q, cut, strength, direction), 'eligible': support, **card})
    return sorted(trials, key=lambda v: (v['relative_to_tail_guard']['overall'], v['relative_to_tail_guard']['largest']))


def run():
    torch.set_num_threads(2)
    data = rgb.Development.load(rgb.PREPARED)
    a, heads, states, earlier, latest, slots, proof = previous.load(data)
    foreground, shape_sha = previous.shape(data, data.train, slots)
    trials = fit_split(data, a, heads, foreground, earlier, latest, 7)
    selected = next((r for r in trials if r['eligible']), None)
    tail_bound = .025
    priority = min((r for r in trials if r['relative_to_tail_guard']['overall'] <= tail_bound),
                   key=lambda r: r['relative_to_tail_guard']['largest'], default=None)
    candidates = {'train-selected': selected, 'train-lowest-overall-diagnostic': trials[0],
                  'train-tail-priority-diagnostic': priority}
    # Keep the earlier rule hyperparameters fixed and repeat grouped fitting only.
    codes = tuple(dict.fromkeys(record['rule'] for record in candidates.values() if record))
    replay = {seed: fit_split(data, a, heads, foreground, earlier, latest, seed, codes) for seed in previous.SEEDS}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rules = OUTPUT / 'training-lock.json'
    atomic_json(rules, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'paired_input_receipts': proof,
                'foreground_sha256': shape_sha, 'conditioned_on_judged_energy_error_before_edit': True,
                'independent_refit_seeds': previous.SEEDS, 'prior_fixed_predictions_still_reused': True,
                'candidates': len(trials), 'diagnostic_overall_budget_kcal': tail_bound,
                'selection': candidates, 'trials': trials, 'refits': replay, 'historical_test_evaluations': 0})
    baseline = rgb.open_ledger(rgb.frozen.REFERENCE, data)
    parent_ledger = previous.tail.OUTPUT / 'locked-predictions.csv'
    if sha256(parent_ledger) != proof['previous_development_ledger_sha256']:
        raise ValueError('The Phase 6 plus threshold parent changed.')
    parent = rgb.open_ledger(parent_ledger, data)
    heads_dev, dev_proof = rgb.development_sources(data, states)
    fg_dev, confirm = previous.shape(data, data.val)
    if confirm != shape_sha:
        raise ValueError('Foreground metadata differs between the two sets of original views.')
    y = data.targets[data.train].astype(float)
    x, q = [previous.feature_panel(i, j, k) for i, j, k in ((a, heads, foreground), (baseline, heads_dev, fg_dev))]
    scores, held_scores, _ = previous.risk_fitted(a, x, y[:, 1], q)
    fold_ids = [(np.searchsorted(data.train, f), np.searchsorted(data.train, h)) for f, h in data.folds(24)]
    inner = refit_parent(a, heads, y, np.arange(len(a)), fold_ids, earlier, latest)
    confidence = confidence_model(a, heads, foreground, inner, y[:, 1], baseline, heads_dev, fg_dev, parent[..., 1])
    results = {}
    for name, design in candidates.items():
        predictor = parent.copy()
        if design:
            features, q, cut, amount, direction = design['rule']
            gate = held_scores[features] >= np.quantile(scores[features], q)
            predictor[..., 1] = changed(parent[..., 1], baseline[..., 1], gate, confidence, cut, amount, direction)
        path = OUTPUT / f'{name}-predictions.csv'
        rgb.save_predictions(path, data, predictor, data.val)
        np.testing.assert_array_equal(predictor, rgb.open_ledger(path, data))
        np.testing.assert_array_equal(predictor[..., 0], parent[..., 0])
        results[name] = {'metrics': rgb.metrics(data, predictor, data.val), 'ledger_sha256': sha256(path), 'rule': design,
                         'parent_paired': rgb.paired(data, parent, predictor), 'phase6_paired': rgb.paired(data, baseline, predictor),
                         'groups_versus_parent': previous.groupcheck(data, parent, predictor),
                         'groups_versus_phase6': previous.groupcheck(data, baseline, predictor)}
        print(name, design['rule'] if design else None, results[name]['metrics'], results[name]['groups_versus_parent']['largest'], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(rules),
                'source_inputs': dev_proof, 'development': results, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
