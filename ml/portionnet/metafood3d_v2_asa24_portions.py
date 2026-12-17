"""Use external ASA24 serving grids as a soft constraint on a single-photo estimate."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import softmax

from . import metafood3d_v2_composition_mixture as mix
from . import metafood3d_v2_portion_difference as portions
from .common import atomic_json, sha256


SOURCE = Path('data/raw/asa24-portions-v1/asa24_train.csv')
SOURCE_SHA = '0cb34c344629ed0051c2fcb9e03d809f3ebf1d0ec26758ab2800c5402a275177'
OUTPUT = Path('research/portionnet/portionnet-asa24-portions-v1')
CONTROLS = ('matched', 'permuted', 'local')
WIDTHS = (.30, .65, 1.0)
STEPS = (.125, .375, .75, 1.)


def read_labels(data):
    if sha256(SOURCE) != SOURCE_SHA:
        raise ValueError('The external ASA24 training set list changed.')
    with SOURCE.open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    if len({r['image_file'] for r in rows}) != len(rows):
        raise ValueError('Duplicate image IDs in the external table.')
    grids = {}
    for row in rows:
        grams = float(row['mass_g'])
        if grams <= 0. or not np.isfinite(grams):
            raise ValueError('An external portion lacks a valid mass.')
        grids.setdefault(row['food_code'], set()).add(grams)
    mass = mix.training_mass(data)
    _, groups, _ = portions.training_pairs(data, mass)
    codes = np.full(len(data.train), '', dtype='U16')
    for (_, code), ids in groups.items():
        codes[np.searchsorted(data.train, ids)] = code
    keys = set(codes) & set(grids)
    audit = {'external_images': len(rows), 'external_codes': len(grids),
             'external_series': len({r['series'] for r in rows}), 'matched_codes': len(keys),
             'matched_local_training_foods': int(np.isin(codes, sorted(keys)).sum()),
             'matched_external_images': sum(r['food_code'] in keys for r in rows),
             'local_training_code_count': len(set(codes)), 'overlap_codes': sorted(keys)}
    return codes, {k: np.log(sorted(a)) for k, a in grids.items()}, mass[data.train].astype(np.float64), audit


def forecast(data, fit, held, hslots, base, bank, codes, grids, grams):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('A held food entered training.')
    f = np.searchsorted(data.train, fit)
    g, q = [np.mean(xs, axis=0).astype(np.float64) for xs in zip(
        *(mix.common.visual_kernel(features, fit, held) for features in bank), strict=True)]
    q = q[(np.arange(len(held))[:, None] * mix.VIEWS + hslots).ravel()]
    strings, klass = np.unique(codes[f], return_inverse=True)
    target = np.eye(len(strings))[klass]
    support = q @ np.linalg.solve(g + .27 * np.eye(len(fit)), target - target.mean(0)) + target.mean(0)
    probabilities = softmax(14. * support, axis=1)
    match = np.asarray([i for i, k in enumerate(strings) if k in grids])
    if not len(match):
        raise ValueError('No external profiles matched the fitting pool.')
    swap = np.random.default_rng(242).permutation(match)
    # A common bias would distort the ranking of categories. Estimate median offsets separately per endpoint.
    density = np.log(grams[f, None] / data.targets[fit].clip(.01))
    local = np.asarray([np.median(density[klass == i], axis=0) for i in match])
    original = np.log(base.reshape(-1, 2).clip(.01))
    absolute = original[:, None] + local
    change = {(c, w): np.zeros_like(original) for c, w in product(CONTROLS, WIDTHS)}
    for j, idx in enumerate(match):
        profiles = {'matched': grids[strings[idx]], 'permuted': grids[strings[swap[j]]],
                    'local': np.log(grams[f][klass == idx])}
        estimated_mass = absolute[:, j, :, None]
        for name, bins in profiles.items():
            offsets = bins - estimated_mass
            for width in WIDTHS:
                delta = np.sum(softmax(-.5 * (offsets / width) ** 2, axis=-1) * offsets, axis=-1)
                change[name, width] += probabilities[:, idx:idx+1] * delta.clip(-.75, .75)
    return {k: z.reshape(base.shape) for k, z in change.items()}, probabilities[:, match].sum(1).reshape(base.shape[:2])


def edit(base, direction, step, policy, high):
    if policy == 'protect-high':
        direction = np.where(base >= high, np.maximum(direction, 0.), direction)
    return base * np.exp(step * direction)


def run():
    data = mix.Development.load(mix.PREPARED)
    initial, slots, src, _, rule, veto, proof = mix.joint.sources(data)
    truth = data.targets[data.train].astype(np.float64)
    folds, parent, _ = mix.joint.nested_bases(data, initial, src, truth, rule, veto)
    rgb, _, rgb_sha = mix.common.rgb_inputs(data)
    recipe, receipt = mix.irclip.verify_features(data, mix.irclip.IR_FEATURES, 768,
                                                 ['recipe_crop', 'recipe_full', 'recipe_parts'])
    bank = rgb, recipe
    codes, grids, grams, audit = read_labels(data)
    oof = {k: np.full_like(parent, np.nan) for k in product(CONTROLS, WIDTHS)}
    support = np.full(slots.shape, np.nan)
    high = np.zeros((len(parent), 1, 2))
    groups = [{k: np.zeros(len(parent), bool) for k in mix.joint.stack.bins(data, data.train, data.train, t)}
              for t in (0, 1)]
    for f, h in folds:
        held, support[h] = forecast(data, data.train[f], data.train[h], slots[h], parent[h], bank, codes, grids, grams)
        high[h] = np.quantile(initial[f], .75, axis=(0, 1))
        for k, v in held.items():
            oof[k][h] = v
        for t in (0, 1):
            for k, m in mix.joint.stack.bins(data, data.train[f], data.train[h], t).items():
                groups[t][k][h] = m
    if not all(np.isfinite(x).all() for x in (support, *oof.values())):
        raise ValueError('Not all held forecasts are available.')
    selections, gridscores = [], []
    for t in (0, 1):
        rows = []
        old, real = parent[..., t], truth[:, t:t+1]
        for width, step, policy in product(WIDTHS, STEPS, ('all', 'protect-high')):
            pred = {k: edit(old, oof[k, width][..., t], step, policy, high[..., t]) for k in CONTROLS}
            loss = abs(pred['matched'] - real)
            d = loss - abs(old - real)
            by_fold = [float(d[h].mean()) for _, h in folds]
            vs = {k: float((loss - abs(pred[k] - real)).mean()) for k in CONTROLS[1:]}
            strata = mix.joint.stack.quantify(pred['matched'], old, real, groups[t])
            ok = sum(x < 0 for x in by_fold) >= 4 and d.mean() < 0 and max(vs.values()) < 0
            ok &= max(strata[k] for k in ('mape_pp', 'largest', 'smallest')) <= 0.
            rows.append({'config': [width, step, policy], 'eligible': bool(ok), 'mean': float(d.mean()),
                         'compared_to_controls': vs, 'fold_delta': by_fold, 'groups': strata})
        rows.sort(key=lambda x: x['mean'])
        selections.append({'protected': next((x for x in rows if x['eligible']), None), 'best-training': rows[0]})
        gridscores.extend([dict(endpoint=t, **row) for row in rows])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    archive = OUTPUT / 'training-oof.npz'
    np.savez_compressed(archive, ids=data.train, slots=slots, parent=parent, high=high, support=support,
                        **{f'{n}-{w}': a for (n, w), a in oof.items()})
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'external_sha256': SOURCE_SHA, 'source_sha256': sha256(__file__),
                'parent_predictions': proof, 'dino_sha256': rgb_sha, 'irclip_sha256': receipt['sha256'],
                'source_audit': audit, 'oof_sha256': sha256(archive), 'chosen': selections, 'grid': gridscores,
                'historical_test_evaluations': 0})
    ref = mix.joint.stack.open_ledger(mix.joint.tail.OUTPUT / 'locked-predictions.csv', data)
    vslots = np.broadcast_to(np.arange(mix.VIEWS), ref.shape[:2])
    dev, seen = forecast(data, data.train, data.val, vslots, ref, bank, codes, grids, grams)
    limit = np.quantile(initial, .75, axis=(0, 1))
    result = {}
    for name, ctrl in product(('protected','best-training'), CONTROLS):
        estimate = ref.copy()
        for t in (0, 1):
            row = selections[t][name]
            if row:
                width, step, policy = row['config']
                estimate[..., t] = edit(ref[..., t], dev[ctrl, width][..., t], step, policy, limit[t])
        path = OUTPUT / f'{name}-{ctrl}-predictions.csv'
        mix.save_predictions(path, data, estimate, data.val)
        np.testing.assert_array_equal(estimate, mix.joint.stack.open_ledger(path, data))
        result[name + '-' + ctrl] = {'metrics': mix.metrics(data, estimate, data.val),
                                    'paired': mix.joint.stack.paired(data, ref, estimate), 'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock),
                'baseline': mix.metrics(data, ref, data.val), 'mean_probability_assigned_to_matched_codes': float(seen.mean()),
                'results': result, 'historical_test_evaluations': 0})
    print(audit, selections, {k: v['metrics']['selection_score'] for k, v in result.items()}, flush=True)


if __name__ == '__main__':
    run()
