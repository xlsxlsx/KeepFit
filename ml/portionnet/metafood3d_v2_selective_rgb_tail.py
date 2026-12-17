"""Check whether a training-selected veto prevents tail compression in recalibrated predictions."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_rgb as original
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-selective-rgb-tail-v1')
CUTOFFS = (.35, .50, .65, .80)
STRENGTHS = (.25, .5, .75, 1.)
DESIGNS = ('no-large-edit', 'no-large-decrease', 'fade-large-edit', 'fade-large-decrease')


def proposals(base, source, truth, endpoint, cutoff, row):
    rule = tuple(row['rules'])
    design, gate, amount = rule[0], row['gate'], row['strength']
    known = {design: original.inputs(base, source, endpoint, design)[0]}
    target = {design: original.inputs(cutoff[0], cutoff[1], endpoint, design)[0]}
    prediction = original.fit_all(base, truth, endpoint, [rule], known, target)[rule]
    reference = cutoff[0][..., endpoint]
    eligibility = original.gates(cutoff[0], cutoff[1], endpoint, np.median(np.log1p(base[..., endpoint])))[gate]
    edited = np.where(eligibility, original.apply(reference, prediction, gate, amount), reference)
    return edited - reference


def adjust(base, delta, bound, config):
    design, q, w = config
    alpha = np.where(base < bound, 1., 0.)
    if design.startswith('fade'):
        alpha = (1.5 - (base / bound)).clip(0., 1.)
    if design.endswith('decrease'):
        alpha = np.where(delta >= 0., 1., alpha)
    return (base + w * alpha * delta).clip(0.)


def run():
    torch.set_num_threads(2)
    data = original.Development.load(original.PREPARED)
    old = original.OUTPUT / 'training-lock.json'
    parent = read_json(old)
    if (parent['dataset'] != data.fingerprint or parent['source_sha256'] != sha256(original.__file__)
            or parent['phase6_sha256'] != sha256(original.frozen.REFERENCE) or parent['historical_test_evaluations']):
        raise ValueError('The earlier signed calibration experiment changed.')
    train, slots, _ = original.measurement.fold_reference(data)
    direct, ids = original.frozen.base_oof(data)
    np.testing.assert_array_equal(ids, slots)
    train[..., 0] = direct
    sources, weights, proof = original.source_predictions(data, slots)
    if proof != parent['training_inputs']:
        raise ValueError('Cannot reuse different estimates for the tail-veto experiment.')
    truth = data.targets[data.train].astype(np.float64)
    configs = tuple(product(DESIGNS, CUTOFFS, STRENGTHS))
    pool, choices = [], []
    for endpoint, row in enumerate(parent['selection']):
        base = train[..., endpoint]
        label = truth[:, endpoint:endpoint+1]
        delta = np.full_like(base, np.nan)
        cutoffs = {key: np.full_like(base, np.nan) for key in CUTOFFS}
        masks = {key: np.zeros(len(base), bool) for key in original.bins(data, data.train, data.train, endpoint)}
        folds = []
        for fitted, held in data.folds(7):
            f, h = (np.searchsorted(data.train, x) for x in (fitted, held))
            delta[h] = proposals(train[f], sources[f], truth[f], endpoint, (train[h], sources[h]), row)
            for key in cutoffs:
                cutoffs[key][h] = np.quantile(base[f], key)
            for key, mask in original.bins(data, fitted, held, endpoint).items():
                masks[key][h] = mask
            folds.append(h)
        if not np.isfinite(delta).all():
            raise ValueError('Missing held adjustments for the signed stacker.')
        candidates = []
        for key in configs:
            p = adjust(base, delta, cutoffs[key[1]], key)
            scores = original.quantify(p, base, label, masks)
            errors = np.abs(p - label) - np.abs(base - label)
            by_fold = [float(errors[h].mean()) for h in folds]
            wins = sum(x < 0. for x in by_fold)
            eligible = (wins >= 4 and scores['overall'] < 0. and
                        all(scores[m] <= 0. for m in (*masks, 'mape_pp')))
            candidates.append({'config': list(key), 'folds_won': wins, 'fold_changes': by_fold, 'eligible': eligible, **scores})
        ordered = sorted(candidates, key=lambda v: v['overall'])
        pool.append(ordered)
        choices.append(next((row for row in ordered if row['eligible']), None))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'parent_lock_sha256': sha256(old),
                       'decision': choices, 'trials': pool, 'historical_test_evaluations': 0})
    base = original.open_ledger(original.frozen.REFERENCE, data)
    sources_dev, provenance = original.development_sources(data, weights)
    updated = base.copy()
    for t, candidate in enumerate(choices):
        if candidate is not None:
            config = candidate['config']
            p = proposals(train, sources, truth, t, (base, sources_dev), parent['selection'][t])
            updated[..., t] = adjust(base[..., t], p, np.quantile(train[..., t], config[1]), config)
    ledger = OUTPUT / 'locked-predictions.csv'
    original.save_predictions(ledger, data, updated, data.val)
    np.testing.assert_array_equal(original.open_ledger(ledger, data), updated)
    response = {'lock_sha256': sha256(lock), 'selected_training_recipe': choices, 'development_sources': provenance,
                'development': original.metrics(data, updated, data.val), 'base': original.metrics(data, base, data.val),
                'paired': original.paired(data, base, updated), 'ledger_sha256': sha256(ledger),
                'groups': [original.quantify(updated[..., t], base[..., t], data.targets[data.val, t:t+1].astype(np.float64),
                                             original.bins(data, data.train, data.val, t)) for t in (0, 1)],
                'historical_test_evaluations': 0}
    print('Tail veto:', response, flush=True)
    atomic_json(OUTPUT / 'results.json', response)


if __name__ == '__main__':
    run()
