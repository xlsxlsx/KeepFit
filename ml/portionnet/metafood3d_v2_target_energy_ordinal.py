"""Use energy and density distributions as supervised targets for single RGB."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_target_energy as upstream
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-target-energy-ordinal-v1')
KINDS = ('nominal-density', 'effective-density', 'heat-residual', 'direct-heat')
FRACTIONS = (.35, .5, .65)
PENALTIES = (.12, .6)
BANKS = ('visual', 'visual-and-amount')
CONFIGS = tuple(product(BANKS, PENALTIES, KINDS, FRACTIONS, (False, True)))
POWERS = (.125, .25, .5, .75, 1.)
REGIONS = ('all', 'high-estimated', 'agreement')
SEEDS = (7, 13, 2023)


def ordinal_design(labels):
    endpoints = labels.min(0), labels.max(0)
    anchors = np.quantile(labels, np.linspace(.025, .975, 27), axis=0)
    knots = np.vstack((endpoints[0] - 1.e-4, anchors, endpoints[1] + 1.e-4))
    targets = (labels[:, None] <= knots[None]).astype(np.float64)
    return knots, targets


def masses(cdf):
    cdf = np.maximum.accumulate(cdf.clip(0., 1.), axis=1)
    cdf[:, 0] = 0.
    cdf[:, -1] = 1.
    return np.diff(cdf, axis=1)


def pull_quantile(table, knots, probability):
    full = np.column_stack((np.zeros(len(table)), table.cumsum(axis=1)))
    upper = (full < probability).sum(axis=1).clip(1, full.shape[1] - 1)
    rows = np.arange(len(full))
    left_prob, right_prob = full[rows, upper - 1], full[rows, upper]
    d = (probability - left_prob) / (right_prob - left_prob).clip(1.e-12)
    return knots[upper - 1] + d * (knots[upper] - knots[upper - 1])


def forecast(data, fit, held, visual, slots, fit_estimate, held_estimate, collect_diagnostics):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Each ordinal target must come from a disjoint fitting specimen.')
    physical = np.log1p(data.targets[fit].astype(np.float64))
    fitted = np.log1p(fit_estimate).mean(1)
    query = np.log1p(held_estimate.reshape(-1, 2))
    y = np.column_stack((physical[:, 1] - physical[:, 0], physical[:, 1] - fitted[:, 0],
                         physical[:, 1] - fitted[:, 1], physical[:, 1]))
    offsets = (query[:, 0], query[:, 0], query[:, 1], np.zeros(len(query)))
    knots, labels = ordinal_design(y)
    center = labels.mean(0)
    g, h = (np.mean(t, axis=0) for t in zip(*(upstream.similarity(z, fit, held, slots) for z in visual), strict=True))
    f_delta = fitted[:, None, :1] - fitted[None, :, :1]
    h_delta = query[:, None, :1] - fitted[None, :, :1]
    f_geometry, h_geometry = (np.exp(-.45 * delta[..., 0] ** 2) for delta in (f_delta, h_delta))
    out, diagnostics = {}, {}
    for bank, mass_weight in zip(BANKS, (0., .45), strict=True):
        basis, query_basis = g + mass_weight * f_geometry, h + mass_weight * h_geometry
        for regular in PENALTIES:
            alpha = np.linalg.solve(basis + regular * np.eye(len(g)), (labels - center).reshape(len(g), -1))
            cdf = (query_basis @ alpha).reshape(len(query), *center.shape) + center
            for kind, values, add, row_mass in zip(KINDS, knots.T, offsets,
                                                    (masses(cdf[..., i]) for i in range(len(KINDS))), strict=True):
                if collect_diagnostics:
                    predicted_distribution = np.cumsum(row_mass, axis=1)
                    diagnostics[bank, regular, kind] = {
                        'monotone_mean_first_five_cdf': predicted_distribution[:, :5].mean(0).tolist(),
                        'median_predictive_span_log': float(np.median(pull_quantile(row_mass, values, .9) - pull_quantile(row_mass, values, .1)))}
                for anchored in (False, True):
                    histogram = row_mass
                    if anchored:
                        middle = (values[1:] + values[:-1]) * .5
                        heat = add[:, None] + middle[None, :]
                        distance = heat - query[:, 1:2]
                        histogram = row_mass * np.exp(-.5 * (distance / .55) ** 2)
                        histogram /= histogram.sum(axis=-1, keepdims=True)
                    for fraction in FRACTIONS:
                        proposal = np.expm1((pull_quantile(histogram, values, fraction) + add).clip(0., 8.5))
                        out[bank, regular, kind, fraction, anchored] = proposal.reshape(held_estimate.shape[:2])
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError('The ordinal distributions must produce finite held proposals.')
    return out, diagnostics


def evaluate_split(data, phase6, sources, visual, slots, earlier, latest, seed, keep=CONFIGS):
    truth = data.targets[data.train].astype(np.float64)
    parent = np.full_like(phase6, np.nan)
    proposals = {name: np.full(phase6.shape[:2], np.nan) for name in keep}
    cutoffs = np.full((len(truth), 1), np.nan)
    bins = {k: np.zeros(len(truth), bool) for k in upstream.frozen.rgb.bins(data, data.train, data.train, 1)}
    folds = []
    for fit, held in data.folds(seed):
        a, b = (np.searchsorted(data.train, x) for x in (fit, held))
        folds.append(b)
        parent[b] = upstream.aligned_reference(phase6[a], sources[a], truth[a], phase6[b], sources[b], earlier, latest)
        p, _ = forecast(data, fit, held, visual, slots[b], phase6[a], parent[b], False)
        for name, response in proposals.items():
            response[b] = p[name]
        cutoffs[b] = np.quantile(phase6[a, ..., 1], .65)
        for name, mask in upstream.frozen.rgb.bins(data, fit, held, 1).items():
            bins[name][b] = mask
    return parent, proposals, cutoffs, bins, folds


def apply(parent, estimate, volume_prior, cutoff, power, region, direction):
    p = parent[..., 1]
    if region == 'high-estimated':
        estimate = np.where(p >= cutoff, estimate, p)
    if region == 'agreement':
        estimate = np.where(((estimate - p) * (volume_prior - p)) > 0., estimate, p)
    return upstream.modify(p, estimate, power, 'all', direction, cutoff)


def assess(data, panel, modes=None):
    parent, proposals, cutoffs, bins, folds = panel
    truth = data.targets[data.train, 1:2].astype(np.float64)
    old = parent[..., 1]
    baseline = np.abs(old - truth)
    if modes is None:
        modes = product(proposals, POWERS, REGIONS, ('both', 'raise', 'lower'))
    records = []
    for config, power, region, direction in modes:
        support = list(config)
        support[2] = 'nominal-density' if config[2] in ('direct-heat', 'heat-residual') else 'direct-heat'
        vote = proposals.get(tuple(support), proposals[config])
        estimate = apply(parent, proposals[config], vote, cutoffs, power, region, direction)
        record = upstream.frozen.rgb.quantify(estimate, old, truth, bins)
        deltas = [float((np.abs(estimate[h] - truth[h]) - baseline[h]).mean()) for h in folds]
        good = sum(m < 0 for m in deltas)
        rows = (config, power, region, direction)
        records.append({'rule': rows, 'fold_deltas_kcal': deltas, 'fold_wins': good,
                       'passes_training_guards': bool(good >= 4 and record['overall'] < 0. and
                                                      max(record[k] for k in (*bins, 'mape_pp')) <= 0.), **record})
    return sorted(records, key=lambda x: x['overall'])


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    phase6, base_heads, _, earlier, latest, slots, receipt = upstream.frozen.load(data)
    dino, _, visual_receipt = upstream.common.rgb_inputs(data)
    recipe, tag = upstream.irclip.verify_features(data, upstream.irclip.IR_FEATURES, 768,
                                                   ['recipe_crop', 'recipe_full', 'recipe_parts'])
    visual = (dino, recipe)
    calibration = evaluate_split(data, phase6, base_heads, visual, slots, earlier, latest, SEEDS[0])
    grid = assess(data, calibration)
    best = next((row for row in grid if row['passes_training_guards']), None)
    designs = {'training-locked': best, 'best-overall-diagnostic': grid[0],
               'best-tail-diagnostic': min((x for x in grid if x['overall'] <= 0), key=lambda x: x['largest'])}
    selected_modes = tuple(dict.fromkeys(x['rule'] for x in designs.values() if x))
    keys = set(r[0] for r in selected_modes)
    for name, _, _, _ in selected_modes:
        row = list(name)
        row[2] = 'nominal-density' if name[2] in ('direct-heat', 'heat-residual') else 'direct-heat'
        keys.add(tuple(row))
    repeated = {str(seed): assess(data, evaluate_split(data, phase6, base_heads, visual, slots, earlier, latest, seed, keys), selected_modes)
                for seed in SEEDS[1:]}
    print('Ordinal training selections', designs, 'replay', repeated, flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    evidence = OUTPUT / 'ordinal-oof.npz'
    np.savez_compressed(evidence, parent=calibration[0], train_ids=data.train, slots=slots,
                        **{f'candidate-{i}': calibration[1][name] for i, name in enumerate(CONFIGS)})
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'parent': receipt,
                       'visual_sha256': visual_receipt, 'irclip_sha256': tag['sha256'], 'oof_sha256': sha256(evidence),
                       'oof_configs': CONFIGS, 'training_primary_seed': SEEDS[0], 'held_partition_replay': repeated,
                       'designs': designs, 'training_rules': grid, 'historical_test_evaluations': 0})

    locator = upstream.frozen.tail.OUTPUT / 'locked-predictions.csv'
    if sha256(locator) != receipt['previous_development_ledger_sha256']:
        raise ValueError('The development reference ledger must match its signed checksum.')
    reference = upstream.frozen.rgb.open_ledger(locator, data)
    held_slots = np.broadcast_to(np.arange(VIEWS), reference.shape[:2])
    candidates, diagnostics = forecast(data, data.train, data.val, visual, held_slots, phase6, reference, True)
    y = data.targets[data.val, 1:2].astype(np.float64)
    cutoff = float(np.quantile(phase6[..., 1], .65))
    bins = upstream.frozen.rgb.bins(data, data.train, data.val, 1)
    outcomes = {}
    for role, rule in designs.items():
        values = reference.copy()
        if rule is not None:
            name, power, region, direction = rule['rule']
            auxiliary = list(name)
            auxiliary[2] = 'nominal-density' if name[2] in ('direct-heat', 'heat-residual') else 'direct-heat'
            values[..., 1] = apply(reference, candidates[name], candidates[tuple(auxiliary)], cutoff, power, region, direction)
        path = OUTPUT / f'{role}-predictions.csv'
        save_predictions(path, data, values, data.val)
        np.testing.assert_array_equal(upstream.frozen.rgb.open_ledger(path, data), values)
        np.testing.assert_array_equal(values[..., 0], reference[..., 0])
        card = {'metrics': metrics(data, values, data.val), 'paired': upstream.frozen.rgb.paired(data, reference, values),
                'groups': upstream.frozen.rgb.quantify(values[..., 1], reference[..., 1], y, bins),
                'ledger_sha256': sha256(path), 'rule': rule}
        outcomes[role] = card
        print(role, card['metrics'], card['groups'], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock),
                'baseline': metrics(data, reference, data.val), 'development': outcomes, 'historical_test_evaluations': 0,
                'distributions': {'/'.join(map(str, key)): v for key, v in diagnostics.items()}})


if __name__ == '__main__':
    run()
