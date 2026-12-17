"""Evaluate category density adjustments only within large-estimate regions."""

import numpy as np

from . import metafood3d_v2_paper_transfer as base
from . import metafood3d_v2_paper_transfer_category as category
from .common import atomic_json, read_json, sha256


OUTPUT = base.kernels.ROOT / 'portionnet-deep-transfer-category-tail-v1'
QUANTILES = (.50, .65, .75, .85)
ENDPOINTS = ('volume', 'energy')


def read_options(path):
    with np.load(path, allow_pickle=False) as archive:
        return archive['ids'], {method: {name: archive[f'{method}-{name}'] for name in
                                        (*category.ESTIMATES, 'confidence', 'class')} for method in category.METHODS}


def region(options, anchor, mask):
    return {method: {name: np.where(mask, values, anchor) if name in category.ESTIMATES else values
                     for name, values in arms.items()} for method, arms in options.items()}


def run():
    data = base.Development.load(base.kernels.PREPARED)
    root = category.OUTPUT
    source = read_json(root / 'results.json')
    plan = root / 'plan.json'
    lock = root / 'training-lock.json'
    training, development = root / 'train-oof.npz', root / 'dev-predictions.npz'
    receipt = read_json(lock)
    if (sha256(plan) != receipt['plan_sha256'] or sha256(training) != receipt['oof_sha256']
            or sha256(lock) != source['training_lock_sha256'] or sha256(development) != source['dev_archive_sha256']
            or sha256(base.PARENT) != read_json(plan)['phase6_ledger_sha256']):
        raise ValueError('The original classifier estimates, training lock or anchor changed.')
    train_anchor, _ = base.incumbent_train(data)
    train_ids, train_options = read_options(training)
    np.testing.assert_array_equal(train_ids, data.train)
    folds = data.folds(7)
    rows = [np.searchsorted(data.train, held) for _, held in folds]
    OUTPUT.mkdir(parents=True, exist_ok=False)
    lock_path = OUTPUT / 'training-lock.json'
    trials = []
    for dimension, endpoint in enumerate(ENDPOINTS):
        for percentile in QUANTILES:
            mask = np.full(train_anchor.shape[:2], False)
            for row, (fit, _) in zip(rows, folds, strict=True):
                threshold = np.quantile(data.targets[fit, dimension], percentile)
                mask[row] = train_anchor[row, :, dimension] >= threshold
            estimates = region(train_options, train_anchor[..., 1], mask)
            _, rules = category.select(data, folds, train_anchor[..., 1], estimates)
            trials.extend({**rule, 'dimension': dimension, 'gating_quantity': endpoint, 'quantile': percentile,
                           'eligible_images': int(mask.sum())} for rule in rules if rule['strength'])
    choice = min((row for row in trials if row['eligible']), key=lambda row: row['mean_change'],
                 default={'strength': 0., 'eligible': True, 'mean_change': 0.})
    atomic_json(lock_path, {'source_sha256': sha256(__file__), 'upstream_train_oof_sha256': sha256(training),
                            'upstream_training_lock_sha256': sha256(lock), 'trials': trials, 'choice': choice,
                            'training_only_selection': True, 'dev_informed_design': True,
                            'development_evaluations': 0, 'test_evaluations': 0})
    print('Lock', choice, flush=True)

    anchor = base.open_ledger(base.PARENT, data)
    if choice['strength']:
        ids, dev_options = read_options(development)
        np.testing.assert_array_equal(ids, data.val)
        dim = choice['dimension']
        threshold = float(np.quantile(data.targets[data.train, dim], choice['quantile']))
        mask = anchor[..., dim] >= threshold
        estimates = region(dev_options, anchor[..., 1], mask)
        energy = category.modify(anchor[..., 1], estimates, choice)
    else:
        threshold = None
        energy = anchor[..., 1].copy()
    prediction = np.stack((anchor[..., 0], energy), axis=-1)
    ledger = OUTPUT / 'locked-predictions.csv'
    base.save_predictions(ledger, data, prediction, data.val)
    np.testing.assert_array_equal(base.open_ledger(ledger, data), prediction)
    observed_energy = data.targets[data.val, 1].astype(np.float64)
    masks = base.scoring_masks(data)
    report = {'dataset': data.fingerprint, 'choice': choice, 'threshold': threshold,
              'dev_score': base.metrics(data, prediction, data.val), 'paired': base.paired(data, anchor, prediction),
              'energy': base.energy_scores(observed_energy, energy, masks),
              'phase6_energy': base.energy_scores(observed_energy, anchor[..., 1], masks),
              'changed_energy_images': int(np.count_nonzero(energy != anchor[..., 1])),
              'training_lock_sha256': sha256(lock_path), 'ledger_sha256': sha256(ledger),
              'development_evaluations': int(bool(choice['strength'])), 'test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', report)
    print(report['dev_score'], report['changed_energy_images'], flush=True)


if __name__ == '__main__':
    run()
