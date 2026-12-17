"""Protect high-energy single-RGB predictions using only pre-request visual risk."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_rgb as rgb
from . import metafood3d_v2_selective_rgb_tail as tail
from . import metafood3d_v2_selective_rgb_stress as stress
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-selective-heat-guard-v1')
RISK_FEATURES = ('estimated-energy', 'energy-volume-and-heads', 'energy-volume-heads-and-shape')
QUANTILES = (.60, .70, .80, .90)
SCHEMES = ('veto-decreases', 'restore-positive-stack', 'veto-and-restore', 'bias-up-2.5pct', 'bias-up-5pct',
           'bias-up-10pct', 'learned-positive-residual')
STRENGTHS = (.25, .5, 1.)
SEEDS = (7, 13, 53, 97, 121, 2023)


def load(data):
    old = rgb.OUTPUT / 'training-lock.json'
    guard = tail.OUTPUT / 'training-lock.json'
    report = read_json(tail.OUTPUT / 'results.json')
    earlier, latest = read_json(old), read_json(guard)
    if (earlier['dataset'] != data.fingerprint or latest['dataset'] != data.fingerprint or
            earlier['source_sha256'] != sha256(rgb.__file__) or latest['script_sha256'] != sha256(tail.__file__) or
            latest['parent_lock_sha256'] != sha256(old) or report['lock_sha256'] != sha256(guard)):
        raise ValueError('The previous signed calibration choices changed.')
    parents, slots, receipt = rgb.measurement.fold_reference(data)
    exact, aligned = rgb.frozen.base_oof(data)
    np.testing.assert_array_equal(aligned, slots)
    parents[..., 0] = exact
    values, states, input_receipt = rgb.source_predictions(data, slots)
    if earlier['training_inputs'] != input_receipt or earlier['aligned_phase6_oof_reference_sha256'] != receipt:
        raise ValueError('The original OOF accounts differ from the frozen previous training input.')
    evidence = {'prior_source_receipts': input_receipt, 'prior_training_lock_sha256': sha256(old),
                'parent_training_lock_sha256': sha256(guard), 'phase6_sha256': sha256(rgb.frozen.REFERENCE),
                'previous_development_ledger_sha256': report['ledger_sha256'], 'slots': slots.tolist()}
    return parents, values, states, earlier, latest, slots, evidence


def shape(data, which, slots=None):
    from .metafood3d_v2_seed7_moge_capacity import FOREGROUND

    with np.load(FOREGROUND, allow_pickle=False) as ledger:
        if ledger['fingerprint'].item() != data.fingerprint:
            raise ValueError('Silhouette rows cannot be joined to different original views.')
        values = ledger['features'][which, :, :5]
        if slots is not None:
            values = values[np.arange(len(which))[:, None], slots]
    return values, sha256(FOREGROUND)


def feature_panel(phase6, heads, silhouettes):
    anchor = np.log1p(phase6)
    heads = np.log1p(heads)
    energy = anchor[..., 1]
    volume = anchor[..., 0]
    dis = heads[..., 1, :] - energy[..., None]
    side = np.median(heads[..., 0, :], axis=-1) - volume
    x = np.concatenate((np.stack((energy, volume, energy - volume, energy ** 2, energy * volume,
                                  np.median(dis, axis=-1), np.ptp(dis, axis=-1), side), axis=-1), dis), axis=-1)
    return {'estimated-energy': energy, 'energy-volume-and-heads': x,
            'energy-volume-heads-and-shape': np.concatenate((x, silhouettes), axis=-1)}


def fit_ridge(train, truth, held, regular=.1):
    x = train.reshape(-1, train.shape[-1])
    y = truth.reshape(len(x), -1)
    center = np.median(x, axis=0)
    spread = x.std(0).clip(.02)
    scaled = ((x-center)/spread).clip(-5., 5.)
    offset = scaled.mean(0)
    scaled -= offset
    coef = np.linalg.solve(scaled.T @ scaled + regular * len(x) * np.eye(x.shape[-1]),
                           scaled.T @ (y - y.mean(0)))
    test = ((held-center)/spread).clip(-5., 5.)
    return ((test - offset) @ coef + y.mean(0)).squeeze(-1)


def risk_fitted(known, x, target, held):
    label = (target >= np.quantile(target, .75)).astype(float)
    grouped = np.broadcast_to(label[:, None], known.shape[:2])
    fit_risk = {k: fit_ridge(x[k], grouped, x[k]) if k != 'estimated-energy' else x[k] for k in RISK_FEATURES}
    projection = {k: (fit_ridge(x[k], grouped, held[k]) if k != 'estimated-energy' else held[k]) for k in RISK_FEATURES}
    high = label[:, None] > 0.
    sample_residual = (np.log1p(target[:, None]) - np.log1p(known[..., 1])).clip(-.75, .75)
    residual = np.broadcast_to(high, sample_residual.shape) * sample_residual
    correction = fit_ridge(x['energy-volume-heads-and-shape'], residual,
                           held['energy-volume-heads-and-shape'], regular=.20)
    return fit_risk, projection, correction.clip(0., .20)


def parent_predictions(train, donors, tr_y, held, held_donors, earlier, latest, endpoints):
    p = held.copy()
    raw = held.copy()
    for j in endpoints:
        selected = latest['decision'][j]['config']
        proposed = tail.proposals(train, donors, tr_y, j, (held, held_donors), earlier['selection'][j])
        raw[..., j] += proposed
        p[..., j] = tail.adjust(held[..., j], proposed, np.quantile(train[..., j], selected[1]), selected)
    return p, raw


def alternative(parent, anchor, raw, active, raise_log, method, strength):
    veto = (anchor - parent).clip(0.)
    restore = (raw - parent).clip(0.)
    if method == 'veto-decreases':
        delta = veto
    elif method == 'restore-positive-stack':
        delta = restore
    elif method == 'veto-and-restore':
        delta = np.maximum(veto, restore)
    elif method.startswith('bias-up'):
        delta = max(float(method.split('-')[-1].removesuffix('pct')) / 100., 0.) * anchor
    elif method == 'learned-positive-residual':
        delta = np.expm1(np.log1p(parent) + raise_log) - parent
    else:
        raise ValueError(f'Unknown form of single-RGB scale guard: {method}')
    return np.where(active, parent + strength * delta, parent)


def changes(guess, earlier, image, truth, masks, held_indices):
    records = rgb.quantify(guess, earlier, truth, masks)
    relative_phase6 = rgb.quantify(guess, image, truth, masks)
    delta = np.abs(guess - truth) - np.abs(earlier - truth)
    by_fold = [float(delta[h].mean()) for h in held_indices]
    beneficial = sum(value < -1e-10 for value in by_fold)
    no_harm = sum(value <= 1e-10 for value in by_fold)
    return {'relative_to_tail_guard': records, 'relative_to_phase6': relative_phase6,
            'outer_fold_mae_delta_from_tail': by_fold, 'outer_folds_improved': beneficial, 'outer_folds_not_worsened': no_harm}


def fit_cross(data, anchor, sources, silhouettes, earlier, latest, split_seed, requested=None):
    score_observed = feature_panel(anchor, sources, silhouettes)
    train_y = data.targets[data.train].astype(np.float64)
    y = train_y[:, 1:2]
    heat = anchor[..., 1]
    parent = np.full_like(heat, np.nan)
    raw = np.full_like(heat, np.nan)
    raise_log = np.full_like(heat, np.nan)
    actual = {(k, q): np.zeros(heat.shape, bool) for k, q in product(RISK_FEATURES, QUANTILES)}
    masks = {k: np.zeros(len(anchor), bool) for k in rgb.bins(data, data.train, data.train, 1)}
    folds = []
    for known, held in data.folds(split_seed):
        f, h = (np.searchsorted(data.train, idx) for idx in (known, held))
        folds.append(h)
        train_x, query_x = [{k: q[idx] for k, q in score_observed.items()} for idx in (f, h)]
        baseline, untouched = parent_predictions(anchor[f], sources[f], train_y[f], anchor[h], sources[h], earlier, latest, (1,))
        parent[h], raw[h] = baseline[..., 1], untouched[..., 1]
        fit_scores, query_scores, residual = risk_fitted(anchor[f], train_x, train_y[f, 1], query_x)
        raise_log[h] = residual
        for (k, q), val in actual.items():
            val[h] = query_scores[k] >= np.quantile(fit_scores[k], q)
        for k, v in rgb.bins(data, known, held, 1).items():
            masks[k][h] = v
    if not all(np.isfinite(a).all() for a in (parent, raw, raise_log)):
        raise ValueError('Every corrected held view must have an out-of-fold prediction.')
    rows = []
    for guide, q, method, s in (requested or product(RISK_FEATURES, QUANTILES, SCHEMES, STRENGTHS)):
        active = actual[guide, q]
        value = alternative(parent, heat, raw, active, raise_log, method, s)
        record = changes(value, parent, heat, y, masks, folds)
        first = record['relative_to_tail_guard']
        second = record['relative_to_phase6']
        okay = first['overall'] <= 0. and first['largest'] < 0. and record['outer_folds_not_worsened'] >= 4
        policy = okay and all(second[key] <= 0. for key in ('overall', 'largest', 'mape_pp', 'smallest', 'above_class_max', 'within_class_range'))
        rows.append({'rule': (guide, q, method, s), 'share_flagged': float(active.mean()), 'eligible': policy, **record})
    return sorted(rows, key=lambda res: (res['relative_to_tail_guard']['overall'], res['relative_to_tail_guard']['largest']))


def groupcheck(data, first, second):
    results = {}
    truth = data.targets[data.val].astype(np.float64)
    groups = rgb.bins(data, data.train, data.val, 1)
    scales = data.targets[data.train].mean(0, dtype=np.float64)
    rng = np.random.default_rng(117)
    for name, mask in groups.items():
        old, new, actual = first[mask, :, 1], second[mask, :, 1], truth[mask, 1][:, None]
        delta = (np.abs(new-actual) - np.abs(old-actual)).mean(1)
        strongest = int(np.abs(delta).argmax())
        b = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
        results[name] = {'n': len(delta), 'old_mae': float(np.abs(old-actual).mean()), 'new_mae': float(np.abs(new-actual).mean()),
                         'delta': float(delta.mean()), 'bootstrap_ci95': np.quantile(b, (.025, .975)).tolist(),
                         'specimen_with_largest_absolute_influence': data.objects[data.val[mask][strongest]]['object_id'],
                         'delta_excluding_largest_influence': float(np.delete(delta, strongest).mean()) if len(delta) > 1 else None}
    errors = ((np.abs(second - truth[:, None]) - np.abs(first - truth[:, None])) / scales).mean((1, 2)) * 100.
    results['overall'] = {'composite_without_most_helped': float(np.delete(errors, errors.argmin()).mean()),
                          'composite_without_largest_abs_influence': float(np.delete(errors, np.abs(errors).argmax()).mean()),
                          'foods_improved': int((errors < -1e-10).sum()), 'foods_worsened': int((errors > 1e-10).sum())}
    return results


def run():
    torch.set_num_threads(2)
    data = rgb.Development.load(rgb.PREPARED)
    phase6, donors, states, earlier, latest, slots, proof = load(data)
    foreground, fore_sha = shape(data, data.train, slots)
    examined = fit_cross(data, phase6, donors, foreground, earlier, latest, 7)
    winner = next((row for row in examined if row['eligible']), None)
    # Independent bounded families are shown even if none qualifies to replace the previous rule.
    winners = {'train-selected': winner, 'train-lowest-mae-diagnostic': examined[0],
               'train-best-tail-safe-aggregate': min((a for a in examined if a['relative_to_tail_guard']['overall'] <= 0.),
                                                     key=lambda z: z['relative_to_tail_guard']['largest'], default=None)}
    allocations = {}
    replay = [item['rule'] for name, item in winners.items() if item is not None]
    for seed in SEEDS:
        allocations[seed] = fit_cross(data, phase6, donors, foreground, earlier, latest, seed, tuple(dict.fromkeys(replay)))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': proof,
                       'silhouette_sha256': fore_sha, 'references': RISK_FEATURES, 'grid': len(examined), 'seeds': SEEDS,
                       'winner': winners, 'six_fixed_allocation_refits': allocations, 'trials': examined,
                       'historical_test_evaluations': 0})
    first = rgb.open_ledger(rgb.frozen.REFERENCE, data)
    previous_path = tail.OUTPUT / 'locked-predictions.csv'
    if sha256(previous_path) != proof['previous_development_ledger_sha256']:
        raise ValueError('The prior winning parent ledger changed.')
    previous = rgb.open_ledger(previous_path, data)
    held_donors, held_proof = rgb.development_sources(data, states)
    silhouette, held_fore = shape(data, data.val)
    if held_fore != fore_sha:
        raise ValueError('Original RGB feature source changed across dev roles.')
    y = data.targets[data.train].astype(np.float64)
    repro, compare = parent_predictions(phase6, donors, y, first, held_donors, earlier, latest, (0, 1))
    reproduction = float(np.max(np.abs(repro - previous)))
    np.testing.assert_allclose(repro, previous, atol=1e-4, rtol=1e-7)
    features, held = [feature_panel(a, x, s) for a, x, s in ((phase6, donors, foreground), (first, held_donors, silhouette))]
    fit_scores, held_scores, correction = risk_fitted(phase6, features, y[:, 1], held)
    report = {}
    cases = {'phase6': first, 'previous-tail-guard': previous}
    for label, choice in winners.items():
        guess = previous.copy()
        if choice is not None:
            key, q, method, s = choice['rule']
            risk = held_scores[key] >= np.quantile(fit_scores[key], q)
            guess[..., 1] = alternative(previous[..., 1], first[..., 1], compare[..., 1], risk, correction, method, s)
        path = OUTPUT / f'{label}-predictions.csv'
        rgb.save_predictions(path, data, guess, data.val)
        np.testing.assert_array_equal(rgb.open_ledger(path, data), guess)
        np.testing.assert_array_equal(guess[..., 0], previous[..., 0])
        entries = {'metrics': rgb.metrics(data, guess, data.val), 'ledger_sha256': sha256(path), 'training': choice}
        for name, baseline in cases.items():
            entries[f'versus-{name}'] = {'pairing': rgb.paired(data, baseline, guess), 'strata': groupcheck(data, baseline, guess)}
        report[label] = entries
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock),
                'development_sources': held_proof, 'phase6': rgb.metrics(data, first, data.val),
                'previous_tail_guard': rgb.metrics(data, previous, data.val), 'records': report,
                'maximum_parent_prediction_replay_difference': reproduction, 'historical_test_evaluations': 0})
    for name, row in report.items():
        print(name, row['training']['rule'] if row['training'] else None, row['metrics'],
              row['versus-previous-tail-guard']['strata']['largest'], flush=True)


if __name__ == '__main__':
    run()
