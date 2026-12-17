"""Fit energy only when independent single-image composition estimates agree."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_composition_mixture as mix
from . import metafood3d_v2_composition_portion_posterior as posterior
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-composition-agreement-v1')
METHODS = ('median', 'agree', 'conservative-agree')
TAILS = ('all', 'protect-down', 'protect-both')
STEPS = (.125, .25, .5)
SEEDS = (7, 53, 97)


def nested(data, initial, src, y, rule, veto, seed):
    folds = [(np.searchsorted(data.train, f), np.searchsorted(data.train, h)) for f, h in data.folds(seed)]
    out = np.full_like(initial, np.nan)
    nested_anchors = []
    for f, h in folds:
        out[h] = mix.joint.protected(initial, src, y, f, h, rule, veto)
        train = np.full_like(initial, np.nan)
        for _, ix in folds:
            common = np.intersect1d(f, ix)
            if len(common):
                train[common] = mix.joint.protected(initial, src, y, np.setdiff1d(f, common), common, rule, veto)
        nested_anchors.append(train)
    return folds, out, nested_anchors


def forecasts(data, f, h, fslots, hslots, train_parent, held_parent, bank, grams, chemistry):
    args = data, f, h, fslots, hslots, train_parent, held_parent, bank, grams, chemistry
    by_recipe, _ = mix.forecast(*args)
    continuous, _, _ = posterior.forecast(*args)
    members = [by_recipe[n, 'paired', 'mass-times-density'] for n in mix.CLUSTERS]
    members.append(continuous['chemical-distribution', 'point-density'])
    return np.stack(members, -1)


def predict(base, panel, limit, config):
    name, tail, step = config
    delta = (np.log(panel.clip(.01)) - np.log(base.clip(.01))[..., None]).clip(-.6, .6)
    typical = np.median(delta, -1)
    if name.endswith('agree'):
        agree = (delta.min(-1) * delta.max(-1)) > 0.
        if name == 'conservative-agree':
            typical = np.sign(typical) * np.abs(delta).min(-1)
        typical = np.where(agree, typical, 0.)
    if tail == 'protect-down':
        typical = np.where(base >= limit, np.maximum(typical, 0.), typical)
    elif tail == 'protect-both':
        typical = np.where(base >= limit, 0., typical)
    return base * np.exp(step * typical)


def run():
    torch.set_num_threads(2)
    data = mix.Development.load(mix.PREPARED)
    initial, slots, src, _, rule, veto, proof = mix.joint.sources(data)
    truth = data.targets[data.train].astype(np.float64)
    y = truth[:, 1:2]
    rgb, shape, rgb_sha = mix.common.rgb_inputs(data)
    recipe, receipt = mix.irclip.verify_features(data, mix.irclip.IR_FEATURES, 768,
                                                 ['recipe_crop', 'recipe_full', 'recipe_parts'])
    grams, chemistry, workbook = mix.mixture_data(data)
    bank = rgb, recipe, shape
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configs = tuple(product(METHODS, TAILS, STEPS))
    trials = {k: [] for k in configs}
    sensitivity = []
    all_seeds = {}
    for seed in SEEDS:
        fold_list, parent, train_parent = nested(data, initial, src, truth, rule, veto, seed)
        base = parent[..., 1]
        panel = np.full((*base.shape, 4), np.nan)
        limit = np.full((len(y), 1), np.nan)
        for (f, h), inner in zip(fold_list, train_parent, strict=True):
            panel[h] = forecasts(data, data.train[f], data.train[h], slots[f], slots[h], inner[f], parent[h],
                                 bank, grams, chemistry)
            limit[h] = np.quantile(inner[f, :, 1], .75)
        if not np.isfinite(panel).all():
            raise ValueError('Incomplete held energy panel.')
        mixture = mix.apply(base, panel[..., 1], .125, 'both')
        raw_delta = abs(mixture - y) - abs(base - y)
        sensitivity.append({'seed': seed, 'change_kcal': float(raw_delta.mean()),
                            'folds': [float(raw_delta[h].mean()) for _, h in fold_list]})
        groups = {}
        for f, h in fold_list:
            for key, mask in mix.joint.stack.bins(data, data.train[f], data.train[h], 1).items():
                groups.setdefault(key, np.zeros(len(y), dtype=bool))[h] = mask
        for cfg in configs:
            estimate = predict(base, panel, limit, cfg)
            d = abs(estimate - y) - abs(mixture - y)
            diagnostics = mix.joint.stack.quantify(estimate, base, y, groups)
            trials[cfg].append({'seed': seed, 'mean_vs_recipe': float(d.mean()),
                                'folds_vs_recipe': [float(d[h].mean()) for _, h in fold_list],
                                'versus_reference': diagnostics})
        all_seeds[seed] = parent, panel, limit
        print('Grouped repeat', sensitivity[-1], flush=True)
    ordered = []
    for rule_key, rows in trials.items():
        gain = [r['mean_vs_recipe'] for r in rows]
        wins = sum(x < 0 for r in rows for x in r['folds_vs_recipe'])
        safe = all(max(r['versus_reference'][k] for k in ('overall','mape_pp','largest','smallest',
                        'above_class_max','within_class_range')) <= 0. for r in rows)
        ordered.append({'config': list(rule_key), 'eligible': safe and max(gain) < 0. and wins >= 10,
                        'mean_vs_recipe': float(np.mean(gain)), 'folds_won': wins, 'rows': rows})
    ordered.sort(key=lambda x: x['mean_vs_recipe'])
    choice = next((r for r in ordered if r['eligible']), None)
    parent, panel, limit = all_seeds[7]
    np.testing.assert_allclose(parent, np.load(mix.OUTPUT / 'training-oof.npz')['parent'], rtol=0., atol=1e-7)
    archive = OUTPUT / 'training-oof.npz'
    held = (predict(parent[..., 1], panel, limit, choice['config']) if choice
            else mix.apply(parent[..., 1], panel[..., 1], .125, 'both'))
    np.savez_compressed(archive, ids=data.train, slots=slots, parent=parent, selected=held)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'source_sha256': sha256(__file__), 'dataset': data.fingerprint, 'upstream': proof,
                       'rgb_sha256': rgb_sha, 'recipe_sha256': receipt['sha256'], 'workbook_sha256': workbook,
                       'oof_sha256': sha256(archive), 'three_repeats_first_recipe': sensitivity,
                       'selected': choice, 'exploratory': ordered[0], 'trials': ordered,
                       'historical_test_evaluations': 0})
    ref = mix.joint.stack.open_ledger(mix.joint.tail.OUTPUT / 'locked-predictions.csv', data)
    first = mix.joint.stack.open_ledger(mix.OUTPUT / 'protected-paired-predictions.csv', data)
    vslots = np.broadcast_to(np.arange(mix.VIEWS), ref.shape[:2])
    final_panel = forecasts(data, data.train, data.val, slots, vslots, parent, ref, bank, grams, chemistry)
    np.testing.assert_allclose(mix.apply(ref[..., 1], final_panel[..., 1], .125, 'both'),
                               first[..., 1], rtol=1e-11, atol=1e-7)
    high = np.quantile(parent[..., 1], .75)
    results = {}
    for name, row in (('protected', choice), ('best-training', ordered[0])):
        out = first.copy()
        if row:
            out[..., 1] = predict(ref[..., 1], final_panel, high, row['config'])
        ledger = OUTPUT / f'{name}-predictions.csv'
        mix.save_predictions(ledger, data, out, data.val)
        np.testing.assert_array_equal(mix.joint.stack.open_ledger(ledger, data), out)
        results[name] = {'metrics': mix.metrics(data, out, data.val), 'vs_first_recipe': mix.joint.stack.paired(data, first, out),
                         'versus_baseline': mix.joint.stack.paired(data, ref, out), 'ledger_sha256': sha256(ledger),
                         'strata_vs_baseline': mix.joint.stack.quantify(out[..., 1], ref[..., 1],
                            data.targets[data.val, 1:2], mix.joint.stack.bins(data, data.train, data.val, 1))}
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'results': results,
                'historical_test_evaluations': 0})
    print('Selection', choice and choice['config'], 'alternate', ordered[0]['config'],
          {k: v['metrics'] for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    run()
