"""Test cross-category donor ranges while retaining the query's category-specific estimate."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase6_tail as transport
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase6-borrow-range-v1')
ARMS = ('all-neighbors', 'larger-donors-only', 'larger-donors-keep-energy-density')
STRENGTHS = (.125, .25, .5, 1.)


def donor_weights(raw, mask):
    w = raw * mask
    return w / w.sum(axis=-1, keepdims=True).clip(1e-15)


def weighted_median(values, weights):
    order = values.argsort(axis=-1)
    sorted_weight = np.take_along_axis(np.broadcast_to(weights, values.shape), order, axis=-1)
    position = (sorted_weight.cumsum(axis=-1) < .5).sum(axis=-1, keepdims=True)
    return np.take_along_axis(np.take_along_axis(values, order, axis=-1), position, axis=-1)[..., 0]


def proposals(data, fit, held, known, query, baseline):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('Donation is limited to original, disjoint training objects.')
    truth = data.targets[fit].astype(np.float64)
    classes, encoded = np.unique(data.classes[fit], return_inverse=True)
    membership = np.eye(len(classes), dtype=np.float64)[encoded]
    maximums = np.stack([truth[encoded == i].max(0) for i in range(len(classes))])
    log_targets = np.log1p(truth.T)
    for pose_weight, score, difference in transport.matched_pairs(known, query):
        if pose_weight == .25:
            break
    raw = np.exp(14. * (score - score.max(1, keepdims=True))).astype(np.float64)
    inferred = (raw @ membership).argmax(1)
    same = inferred[:, None] == encoded
    same_weights = donor_weights(raw, same)
    all_weights = donor_weights(raw, np.ones_like(same))
    power = transport.fit_exponents(data, fit, known[-1])[:2]
    scaled = log_targets[None] + np.median(difference[..., :2, None].clip(-1.5, 1.5) * power, axis=-2).transpose(0, 2, 1)
    within = weighted_median(scaled, same_weights[:, None])
    broad = weighted_median(scaled, all_weights[:, None])
    amount = baseline.reshape(-1, 2)
    current_support = maximums[inferred]
    above = (~same[:, None]) & (truth.T[None] > current_support[:, :, None])
    donors = donor_weights(raw[:, None], above)
    has_donor = above.any(-1)
    combined = np.where(has_donor[:, :, None], .7 * same_weights[:, None] + .3 * donors, same_weights[:, None])
    upper = weighted_median(scaled, combined)
    # A larger donor is only relevant if the current estimate is near its class limit
    # and borrowing actually pushes the shape estimate above that limit.
    near_limit = amount >= .75 * current_support
    higher = ((upper - within).clip(0., .45) * near_limit * (upper > np.log1p(current_support)))
    size_only = np.repeat(higher[:, :1], 2, axis=1)
    return {name: delta.reshape(baseline.shape) for name, delta in zip(
        ARMS, ((broad - within).clip(-.45, .45), higher, size_only), strict=True)}


def training_rules(data, base, bank, folds):
    absolute = data.targets[data.train, None]
    groups = []
    above = np.zeros((len(data.train), 2), dtype=bool)
    candidates = {name: np.full_like(base, np.nan) for name in ARMS}
    for fit, held in folds:
        f, h = (np.searchsorted(data.train, part) for part in (fit, held))
        groups.append(h)
        above[h] = transport.tail_masks(data, fit, held)['above_class_training_max']
        for name, shift in proposals(data, fit, held, [x[f] for x in bank], [x[h] for x in bank], base[h]).items():
            candidates[name][h] = shift
    if not all(np.isfinite(x).all() for x in candidates.values()):
        raise ValueError('Training shifts do not cover all aligned original images.')
    trials = {name: [] for name in ARMS}
    for name, shift in candidates.items():
        for strength in STRENGTHS:
            result = transport.apply(base, shift, strength)
            error = (np.abs(result - absolute) - np.abs(base - absolute)).mean(1)
            panel = np.stack([error[h].mean(0) for h in groups])
            trials[name].append([{'arm': name, 'strength': strength, 'mae_change': float(error[:, j].mean()),
                                  'above_class_max_change': float(error[above[:, j], j].mean()),
                                  'fold_wins': int((panel[:, j] < 0.).sum()), 'fold_changes': panel[:, j].tolist()}
                                 for j in (0, 1)])

    def is_eligible(record):
        return record['mae_change'] < 0 and record['above_class_max_change'] < 0 and record['fold_wins'] >= 4

    choices = []
    observed = {}
    for arm in ARMS:
        observed[arm] = [min((pair[j] for pair in trials[arm]), key=lambda r: r['mae_change']) for j in (0, 1)]
    for j in (0, 1):
        available = [pair[j] for group in trials.values() for pair in group if is_eligible(pair[j])]
        choices.append(min(available, key=lambda r: r['mae_change']) if available else None)
    return {'choices': choices, 'best_nonzero_by_arm': observed, 'trials': trials}


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(transport.features.common.PREPARED)
    all_view, slots, energy = transport.incumbent.updated_reference(data)
    anchor = all_view[np.arange(len(slots))[:, None], slots].copy()
    anchor[..., 1] = energy
    bank, inputs = transport.features.inputs(data)
    depth, evidence = transport.features.read_features(data, 'train', data.train, slots)
    train = transport.gather(bank, data.train, slots, depth)
    prior = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'features': inputs,
             'anchor_sha256': sha256(transport.incumbent.ANCHOR), 'train_depth_sha256': evidence['archive_sha256'],
             'images_per_prediction': 1, 'test_evaluations': 0}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        rules = training_rules(data, anchor, train, data.folds(7))
        atomic_json(lock_path, {**prior, **rules, 'development_evaluations': 0})
        print('Selected', rules['choices'], 'Best nonzero', rules['best_nonzero_by_arm'], flush=True)
        return
    lock = read_json(lock_path)
    if any(lock[k] != value for k, value in prior.items()):
        raise ValueError('Training lock and current inputs differ.')
    base = open_ledger(transport.incumbent.ANCHOR, data)
    dev_slots = np.broadcast_to(np.arange(VIEWS), base.shape[:2])
    depth_dev, _ = transport.features.read_features(data, 'dev', data.val, dev_slots)
    dev = transport.gather(bank, data.val, dev_slots, depth_dev)
    predicted = proposals(data, data.train, data.val, train, dev, base)
    panels = {'training-approved': lock['choices'], **lock['best_nonzero_by_arm']}
    outputs = {}
    for name, rows in panels.items():
        if not any(rows):
            continue
        result = base.copy()
        for j, rule in enumerate(rows):
            if rule:
                result[..., j] = transport.apply(base[..., j], predicted[rule['arm']][..., j], rule['strength'])
        ledger = OUTPUT / f'{name}-predictions.csv'
        if ledger.exists():
            raise FileExistsError(ledger)
        save_predictions(ledger, data, result, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), result)
        outputs[name] = {'metrics': metrics(data, result, data.val), 'paired': paired(data, base, result),
                         'tail': transport.stress_score(data, base, result), 'choices': rows,
                         'changed_images_by_endpoint': np.count_nonzero(result != base, axis=(0, 1)).tolist(),
                         'ledger_sha256': sha256(ledger), 'exploratory': name != 'training-approved'}
    atomic_json(OUTPUT / 'results.json', {'baseline': metrics(data, base, data.val), 'results': outputs,
                                         'training_lock_sha256': sha256(lock_path), 'development_evaluations': len(outputs),
                                         'test_evaluations': 0})
    print({key: row['metrics']['selection_score'] for key, row in outputs.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
