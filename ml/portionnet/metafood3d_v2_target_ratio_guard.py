"""Test whether a lower-portion guard keeps visual density corrections useful."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_target_ratio_bounds as ratio
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-target-ratio-guard-v1')
LOW = (.25, .4, .55, .7)
AMPLITUDE = (.25, .5, .75, 1.)
MODES = ('both-ends', 'raise-only', 'no-small-increase')


def protect(guess, anchor, trigger, cutoff, weight, mode):
    step = (guess - anchor) * weight
    if mode == 'raise-only':
        step = np.maximum(step, 0.)
    stable = np.where(trigger >= cutoff, step,
                      np.minimum(step, 0.) if mode == 'no-small-increase' else 0.)
    return anchor + stable


def quantities(data, rendered, size, old, prior, folds, nested, y):
    before = [np.full_like(old[..., 1], np.nan) for _ in prior]
    thresholds = {(feature, low): np.full_like(old[..., 1], np.nan)
                  for feature, low in product(('kcal', 'volume'), LOW)}
    masks = {name: np.zeros(len(y), bool) for name in ratio.protected.rgb.bins(data, data.train, data.train, 1)}
    for (fit, held), parent in zip(folds, nested, strict=True):
        panel = ratio.features(data, rendered, data.train[fit], data.train[held], size[held])
        high = np.quantile(parent[fit, :, 1], .8)
        for number, plan in enumerate(prior):
            before[number][held] = ratio.correction(old[held], panel[plan['source'], plan['count'], tuple(plan['quantiles'])],
                              plan['shares'], plan['gate'], high)[..., 1]
        for (feature, low), table in thresholds.items():
            table[held] = np.quantile(parent[fit, :, 1 if feature == 'kcal' else 0], low)
        for label, rows in ratio.protected.rgb.bins(data, data.train[fit], data.train[held], 1).items():
            masks[label][held] = rows
    if not all(np.isfinite(values).all() for values in (*before, *thresholds.values())):
        raise ValueError('Risk gating must cover every held training image.')
    return before, thresholds, masks


def train(incumbent, preprotected, cut, strata, y, folds):
    records = []
    before = incumbent[..., 1]
    for number, (kind, low), mode, weight in product(range(len(preprotected)), cut, MODES, AMPLITUDE):
        guess = protect(preprotected[number], before, incumbent[..., 1 if kind == 'kcal' else 0], cut[kind, low], weight, mode)
        scores = ratio.protected.rgb.quantify(guess, before, y[:, 1, None], strata)
        errors = np.abs(guess - y[:, 1, None]) - np.abs(before - y[:, 1, None])
        by_fold = [float(errors[h].mean()) for _, h in folds]
        wins = sum(a < 0. for a in by_fold)
        absolute = wins >= 4 and scores['overall'] < 0.
        strict = absolute and all(scores[group] <= 0. for group in ('largest', 'smallest', 'above_class_max', 'within_class_range', 'mape_pp'))
        records.append({'from': number, 'cond': kind, 'gate_quantile': low, 'mode': mode, 'weight': weight,
                        'strict': strict, 'absolute': absolute, 'fold_wins': wins, 'fold_changes': by_fold, **scores})
    records.sort(key=lambda item: item['overall'])
    return {'strict': next((x for x in records if x['strict']), None),
            'absolute': next((x for x in records if x['absolute']), None), 'best-train': records[0]}, records


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    receipt = ratio.OUTPUT / 'training-lock.json'
    lock = read_json(receipt)
    results_ratio = read_json(ratio.OUTPUT / 'results.json')
    if lock['dataset'] != data.fingerprint or results_ratio['lock_sha256'] != sha256(receipt):
        raise ValueError('The unguarded tests differ from the source used for this follow-up.')
    selected = [lock['picked'][name] for name in ('protected', 'best-oof')]
    if not all(row['shares'][0] == 0. for row in selected):
        raise ValueError('This follow-up concerns corrections to heat only.')
    base, slots, source, _, saved, old_guard, origin = ratio.joint.sources(data)
    target = data.targets[data.train].astype(np.float64)
    folds, incumbent, nested = ratio.joint.nested_bases(data, base, source, target, saved, old_guard)
    visual, _, dino = ratio.irclip.matched.rgb_inputs(data)
    food, result = ratio.irclip.verify_features(data, ratio.irclip.IR_FEATURES, 1024)
    bank = {'dino': visual, 'food': food}
    candidates, threshold, strata = quantities(data, bank, slots, incumbent, selected, folds, nested, target)
    choices, records = train(incumbent, candidates, threshold, strata, target, folds)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'training-lock.json'
    atomic_json(path, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'links': origin,
                      'upstream_density_lock_sha256': sha256(receipt), 'dino_sha256': dino, 'irclip_sha256': result['sha256'],
                      'choices': choices, 'trials': records, 'previous_trials': selected, 'historical_test_evaluations': 0})
    starting = ratio.protected.rgb.open_ledger(ratio.protected.tail.OUTPUT / 'locked-predictions.csv', data)
    card = ratio.features(data, bank, data.train, data.val, np.broadcast_to(np.arange(VIEWS), starting.shape[:2]))
    gold = data.targets[data.val].astype(np.float64)
    developed = {}
    for name, plan in choices.items():
        p = starting.copy()
        if plan:
            source = selected[plan['from']]
            predicted = ratio.correction(starting, card[source['source'], source['count'], tuple(source['quantiles'])],
                                        source['shares'], source['gate'], np.quantile(incumbent[..., 1], .8))[..., 1]
            dimension = 1 if plan['cond'] == 'kcal' else 0
            trim = np.quantile(incumbent[..., dimension], plan['gate_quantile'])
            p[..., 1] = protect(predicted, starting[..., 1], starting[..., dimension], trim, plan['weight'], plan['mode'])
        ledger = OUTPUT / f'{name}-predictions.csv'
        save_predictions(ledger, data, p, data.val)
        np.testing.assert_array_equal(ratio.protected.rgb.open_ledger(ledger, data), p)
        developed[name] = {'metrics': metrics(data, p, data.val), 'paired': ratio.protected.rgb.paired(data, starting, p),
                           'heat_groups': ratio.protected.rgb.quantify(p[..., 1], starting[..., 1], gold[:, 1, None],
                                     ratio.protected.rgb.bins(data, data.train, data.val, 1)), 'ledger_sha256': sha256(ledger)}
        print(name, developed[name]['metrics'], developed[name]['heat_groups'], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'lock_sha256': sha256(path), 'trials': len(records),
                'baseline': metrics(data, starting, data.val), 'development': developed, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
