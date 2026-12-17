"""Limit upward kcal edits to RGBs with high independently estimated portions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase6_tail as transport
from . import metafood3d_v2_phase6_tail_guard as guard
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = transport.features.common.ROOT / 'metafood3d-v2-phase6-tail-portion-gate-v1'
QUANTILES = (.5, .65, .75, .85)


def eligible_range(reference, threshold):
    volume, energy = np.moveaxis(reference >= threshold, -1, 0)
    return {'volume': volume, 'energy': energy, 'both': volume & energy, 'either': volume | energy}


def select(data, anchor, models, folds):
    upper = {f'{p:g}/{gate}': np.zeros(anchor.shape[:-1], dtype=bool)
             for p in QUANTILES for gate in ('volume', 'energy', 'both', 'either')}
    groups = []
    outside = np.zeros(len(data.train), dtype=bool)
    for fit, query in folds:
        rows = np.searchsorted(data.train, query)
        groups.append(rows)
        outside[rows] = transport.tail_masks(data, fit, query)['above_class_training_max'][:, 1]
        for p in QUANTILES:
            thresholds = np.quantile(data.targets[fit].astype(np.float64), p, axis=0)
            for gate, values in eligible_range(anchor[rows], thresholds).items():
                upper[f'{p:g}/{gate}'][rows] = values
    truth = data.targets[data.train, None, 1]
    trials = [{'strength': 0., 'eligible': True, 'model': None, 'arm': None, 'gate': None,
               'tail_change': 0., 'pooled_change': 0.}]
    for name, model in models.items():
        for arm in ('upward', 'positive_geometry', 'positive_consensus'):
            shift = guard.shifts(anchor, model)[arm][..., 1]
            for gate, active in upper.items():
                for strength in transport.STRENGTHS:
                    candidate = transport.apply(anchor[..., 1], shift * active, strength)
                    delta = (np.abs(candidate - truth) - np.abs(anchor[..., 1] - truth)).mean(1)
                    fold = [float(delta[rows].mean()) for rows in groups]
                    wins = sum(change < 0. for change in fold)
                    pooled, tail = float(delta.mean()), float(delta[outside].mean())
                    low_change = float(delta[~outside].mean())
                    accept = wins >= 4 and pooled < 0. and tail < 0.
                    trials.append({'strength': strength, 'eligible': accept, 'arm': arm, 'model': name, 'gate': gate,
                                   'tail_change': tail, 'pooled_change': pooled, 'other_change': low_change,
                                   'fold_change': fold, 'wins': wins, 'edited_views': int(np.count_nonzero(shift * active))})
    return min((r for r in trials if r['eligible']), key=lambda x: x['pooled_change']), trials


def run(stage, output):
    torch.set_num_threads(2)
    data = Development.load(transport.features.common.PREPARED)
    anchor, slots, energy = transport.incumbent.updated_reference(data)
    anchor = anchor[np.arange(len(slots))[:, None], slots].copy()
    anchor[..., 1] = energy
    folds = data.folds(transport.features.common.SEED)
    prior = transport.OUTPUT / 'training-lock.json'
    parent = guard.OUTPUT / 'training-lock.json'
    archive = transport.OUTPUT / 'training-oof.npz'
    previous = read_json(parent)
    if (read_json(prior)['oof_sha256'] != sha256(archive) or previous['parent_oof_sha256'] != sha256(archive)
            or previous['parent_training_lock_sha256'] != sha256(prior)
            or previous['source_sha256'] != sha256(guard.__file__)):
        raise ValueError('Prior training evidence differs from the inherited lock.')
    with np.load(archive, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['ids'], data.train)
        np.testing.assert_array_equal(stored['slots'], slots)
        models = {name: stored[name] for name in stored.files if '/' in name}
    choice, trials = select(data, anchor, models, folds)
    volume = previous['choices'][0]
    lock = output / 'training-lock.json'
    decision = {'source_sha256': sha256(__file__), 'parent_lock_sha256': sha256(parent),
                'upstream_oof_sha256': sha256(archive), 'calorie_choice': choice, 'trials': trials, 'volume_choice': volume,
                'images_per_prediction': 1, 'test_evaluations': 0, 'development_evaluations': 0,
                'design': 'Round three followed the second-round dev aggregate result. Use fit quantiles of physical '
                          'targets to restrict the one-sided correction; choose cutoffs on training objects.'}
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(lock, decision)
        print('Locked', choice, flush=True)
        return
    if read_json(lock) != decision:
        raise ValueError('The held-object cutoff selection did not replay.')
    bank, _ = transport.features.inputs(data)
    query_slots = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    tr, _ = transport.features.read_features(data, 'train', data.train, slots)
    dv, _ = transport.features.read_features(data, 'dev', data.val, query_slots)
    selected = {r['model'] for r in (choice, volume) if r['strength']}
    estimates = transport.forecast(data, data.train, data.val, transport.gather(bank, data.train, slots, tr),
                                   transport.gather(bank, data.val, query_slots, dv), selected)
    base = open_ledger(transport.incumbent.ANCHOR, data)
    result = base.copy()
    if volume['strength']:
        shift = guard.shifts(base, estimates[volume['model']])[volume['arm']][..., 0]
        result[..., 0] = transport.apply(base[..., 0], shift, volume['strength'])
    only_volume = result.copy()
    if choice['strength']:
        quantile, endpoint = choice['gate'].split('/')
        threshold = np.quantile(data.targets[data.train].astype(np.float64), float(quantile), axis=0)
        enabled = eligible_range(base, threshold)[endpoint]
        shift = guard.shifts(base, estimates[choice['model']])[choice['arm']][..., 1]
        result[..., 1] = transport.apply(base[..., 1], shift * enabled, choice['strength'])
    scores = {}
    for label, estimate in (('volume-only', only_volume), ('gated', result)):
        ledger = output / f'{label}-predictions.csv'
        save_predictions(ledger, data, estimate, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), estimate)
        scores[label] = {'metrics': metrics(data, estimate, data.val), 'paired': paired(data, base, estimate),
                         'tail': transport.stress_score(data, base, estimate), 'ledger_sha256': sha256(ledger),
                         'adjusted_frames': np.count_nonzero(estimate != base, axis=(0, 1)).tolist()}
    atomic_json(output / 'results.json', {'baseline': metrics(data, base, data.val), 'choices': [volume, choice],
                                        'variants': scores, 'training_lock_sha256': sha256(lock),
                                        'learning_round': 3, 'development_evaluations': 1, 'test_evaluations': 0})
    print({key: data['metrics']['selection_score'] for key, data in scores.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    options = parser.parse_args()
    run(options.stage, options.output)
