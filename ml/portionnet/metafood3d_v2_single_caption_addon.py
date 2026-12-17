"""Test whether a local visual caption adds a complementary energy correction to the ensemble."""

from itertools import product

import numpy as np

from . import metafood3d_v2_single_consensus_gain as gain
from . import metafood3d_v2_single_joint_retest as ensemble
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = ensemble.ROOT / 'portionnet-single-caption-addon-v1'
CAPTION = ensemble.ROOT / 'portionnet-caption-consensus-v1'
STEPS = (0., .25, .5, 1.)
MODES = ('all', 'same-direction', 'missing', 'keep-largest', 'confidence')


def adjustment(base, anchor, caption, mode, weight, cutoff):
    initial = np.log1p(base)
    original = np.log1p(anchor)
    delta = np.log1p(caption) - original
    bank = initial - original
    # The caption and the earlier estimators all see exactly the same source RGB.
    active = {'all': np.ones_like(delta, dtype=bool),
              'same-direction': (bank*delta) > 0.,
              'missing': abs(bank)<.025,
              'keep-largest': (base < cutoff) | (delta >= 0.),
              'confidence': ((bank*delta)>0.) | (abs(bank)<.025)}[mode]
    return np.expm1((initial + weight*active*delta).clip(0., 11.))


def run():
    dataset = Development.load(PREPARED)
    baseline, sources, track = ensemble.training(dataset)
    lock_file = CAPTION / 'training-lock.json'
    archive = CAPTION / 'training-oof.npz'
    caption_lock = read_json(lock_file)
    result = read_json(CAPTION/'results.json')
    if caption_lock['training_oof_sha256'] != sha256(archive) or result['lock_sha256'] != sha256(lock_file):
        raise ValueError('Caption grouped reports do not match.')
    with np.load(archive, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], dataset.train)
        np.testing.assert_array_equal(z['base'], baseline)
        delta_caption = z['selected'][..., 1]
    panel = (baseline[..., 1], *gain.evidence(baseline, sources, 1))
    parent_lock = read_json(gain.OUTPUT / 'training-lock.json')
    config = parent_lock['decisions']['unit-cap'][1]['config']
    y = dataset.targets[dataset.train, 1].astype(np.float64)
    folds = [(np.searchsorted(dataset.train, f), np.searchsorted(dataset.train, h))
             for f, h in dataset.folds(7)]
    parent = np.empty_like(delta_caption)
    cutoff = np.empty((len(parent), 1))
    for fit, held in folds:
        parent[held] = gain.estimate(tuple(v[fit] for v in panel), tuple(v[held] for v in panel), y[fit], *config)
        cutoff[held] = np.quantile(panel[0][fit], .75)
    trials = []
    for name, strength in product(MODES, STEPS):
        estimate = adjustment(parent, panel[0], delta_caption, name, strength, cutoff)
        change = (abs(estimate-y[:, None]) - abs(parent-y[:, None])).mean(1)
        if strength == 0:
            change[:] = 0.
        scores = [float(change[h].mean()) for _, h in folds]
        large = float(change[y>=np.quantile(y,.75)].mean())
        mape = float(100.*(change/y).mean())
        passed = (sum(x<0 for x in scores) >= 4 and change.mean()<0 and large<=0. and mape<=0.)
        trials.append({'mode': name, 'strength': strength, 'eligible': bool(passed or strength==0.),
                       'mean_change_kcal': float(change.mean()), 'folds_kcal': scores, 'large_change_kcal': large,
                       'mape_change_pp': mape})
    chosen = {'locked': min((v for v in trials if v['eligible']), key=lambda v: v['mean_change_kcal']),
              'forced': min((v for v in trials if v['strength'] != 0.), key=lambda v: v['mean_change_kcal'])}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock, {'source_sha256': sha256(__file__), 'caption_lock_sha256': sha256(lock_file),
                       'parent_lock_sha256': sha256(gain.OUTPUT / 'training-lock.json'), 'other_sources': track,
                       'dataset': dataset.fingerprint, 'choices': chosen, 'trials': trials,
                       'historical_test_evaluations': 0, 'development_scored_during_choice': 0})
    old, _ = ensemble.dev(dataset)
    parent = open_ledger(gain.OUTPUT/'unit-cap-predictions.csv', dataset)
    ledger = CAPTION/'all-predictions.csv'
    if sha256(ledger) != result['arms']['all']['ledger_sha256']:
        raise ValueError('Caption prediction file does not match original report.')
    dev_caption = open_ledger(ledger, dataset)
    summary = {}
    for role, rule in chosen.items():
        pred = parent.copy()
        if rule['strength']:
            pred[..., 1] = adjustment(parent[..., 1], old[..., 1], dev_caption[..., 1], rule['mode'],
                                       rule['strength'], np.quantile(panel[0], .75))
        path = OUTPUT/(role+'-predictions.csv')
        save_predictions(path, dataset, pred, dataset.val)
        np.testing.assert_array_equal(pred, open_ledger(path, dataset))
        summary[role] = {'metrics': metrics(dataset, pred, dataset.val), 'paired': paired(dataset,parent,pred),
                         'ledger_sha256': sha256(path),
                         'edited_images': int((abs(pred[...,1]-parent[...,1])>1.e-8).sum())}
    atomic_json(OUTPUT/'results.json', {'lock_sha256': sha256(lock), 'baseline': metrics(dataset,parent,dataset.val),
                'results': summary, 'historical_test_evaluations': 0})
    print(chosen, {k: v['metrics']['selection_score'] for k,v in summary.items()}, flush=True)


if __name__ == '__main__':
    run()
