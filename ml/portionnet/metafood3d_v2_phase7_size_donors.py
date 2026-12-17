"""Test conservative volume transfer from known large specimens of the inferred class."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_phase6_tail_guard as guard
from . import metafood3d_v2_phase6_tail_portion_gate as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase7-size-donors-v1')
ANCHOR = prior.OUTPUT / 'volume-only-predictions.csv'
STRENGTHS = (.0625, .125, .25, .5, 1.)
ARMS = ('all-same-class', 'upper-physical', 'upper-fitted', 'upper-two-depth', 'upper-visual-confidence')


def inferred_category(data, rgb, fit, held, slots):
    gram, cross = tail.features.common.visual_kernel(rgb, fit, held)
    classes, labels = np.unique(data.classes[fit], return_inverse=True)
    coefficient = np.linalg.solve(gram.astype(float) + .14 * np.eye(len(fit)), np.eye(len(classes))[labels])
    scores = (cross @ coefficient).reshape(len(held), VIEWS, -1)
    scores = scores[np.arange(len(held))[:, None], slots].reshape(-1, len(classes))
    predicted = scores.argmax(1)
    margin = scores[np.arange(len(scores)), predicted] - np.partition(scores, -2, axis=-1)[:, -2]
    return classes, labels, predicted, margin


def weighted_percentile(values, logits, allow, percentile):
    weights = np.exp(np.where(allow, logits, -np.inf) - np.where(allow, logits, -np.inf).max(1, keepdims=True))
    order = values.argsort(1)
    sorted_weights = np.take_along_axis(weights, order, axis=1)
    count = (sorted_weights.cumsum(1) < percentile * sorted_weights.sum(1, keepdims=True)).sum(1)
    return values[np.arange(len(count)), order[np.arange(len(count)), count]]


def volume_moves(data, rgb, fit, held, slots, known, query, anchor):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Only disjoint original training specimens can act as volume donors.')
    _, member, predicted, margin = inferred_category(data, rgb, fit, held, slots)
    volume = data.targets[fit, 0].astype(float)
    log_volume = np.log1p(volume)
    n = len(np.unique(member))
    cutoff = np.array([np.quantile(volume[member == i], .65) for i in range(n)])
    counts = np.bincount(member, minlength=n)
    own = predicted[:, None] == member
    larger = own & (volume[None] >= cutoff[predicted, None])
    base = anchor.reshape(-1)
    log_base = np.log1p(base)
    upper = (base >= .75 * cutoff[predicted]) & (counts[predicted] >= 2)
    for pose, score, difference in tail.matched_pairs(known, query):
        if pose == .25:
            break
    geometry = difference.clip(-1.25, 1.25)
    power = tail.fit_exponents(data, fit, known[-1])[:, 0]
    votes = {'all-same-class': (geometry[:, :, :2].min(2), own, np.ones_like(upper)),
             'upper-physical': (geometry[:, :, :2].min(2), larger, upper),
             'upper-fitted': ((geometry[:, :, :2] * power[:2]).min(2), larger, upper),
             'upper-two-depth': (np.sort(geometry, axis=2)[:, :, 1], larger, upper),
             'upper-visual-confidence': (geometry[:, :, :2].min(2), larger, upper & (margin >= .16))}
    result = {}
    for name, (geometry_shift, donors, active) in votes.items():
        support = weighted_percentile(log_volume[None] + geometry_shift, 18. * score, donors, .5)
        supported = active & (np.exp(support) - 1 >= .85 * cutoff[predicted])
        result[name] = np.where(supported, (support - log_base).clip(0., .65), 0.).reshape(anchor.shape)
    return result, predicted.reshape(anchor.shape), margin.reshape(anchor.shape)


def current_oof(data, slots, base):
    lock_path = prior.OUTPUT / 'training-lock.json'
    current = read_json(lock_path)
    selection = current['volume_choice']
    original = tail.OUTPUT / 'training-oof.npz'
    results = read_json(prior.OUTPUT / 'results.json')
    if (current['upstream_oof_sha256'] != sha256(original) or results['variants']['volume-only']['ledger_sha256'] != sha256(ANCHOR)
            or results['training_lock_sha256'] != sha256(lock_path)):
        raise ValueError('The incumbent volume-only rule or aligned OOF cache changed.')
    with np.load(original, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        np.testing.assert_array_equal(archive['slots'], slots)
        shift = guard.shifts(base, archive[selection['model']])[selection['arm']][..., 0]
    return tail.apply(base[..., 0], shift, selection['strength']), sha256(lock_path)


def choose(data, current, shifts, groups, above):
    actual = data.targets[data.train, None, 0]
    usual = actual[:, 0] < np.quantile(actual, .75)
    choices = []
    for label, shift in shifts.items():
        for w in STRENGTHS:
            candidate = tail.apply(current, shift, w)
            change = (np.abs(candidate - actual) - np.abs(current - actual)).mean(1)
            folds = [float(change[group].mean()) for group in groups]
            tail_change = float(change[above].mean())
            total_change = float(change.mean())
            usual_change = float(change[usual].mean())
            wins = sum(x < 0. for x in folds)
            choices.append({'arm': label, 'strength': w, 'all_delta_ml': total_change,
                            'above_class_delta_ml': tail_change, 'below_global_q75_delta_ml': usual_change,
                            'fold_delta_ml': folds, 'fold_wins': wins,
                            'passes': total_change < 0 and tail_change < 0 and wins >= 4})
    selected = min((x for x in choices if x['passes']), key=lambda x: x['all_delta_ml'], default=None)
    exploratory = {name: min((x for x in choices if x['arm'] == name), key=lambda x: x['all_delta_ml']) for name in ARMS}
    return {'qualified': selected, 'exploratory': exploratory, 'trials': choices}


def run(stage, output):
    torch.set_num_threads(2)
    data = Development.load(tail.features.common.PREPARED)
    bank, hashes = tail.features.inputs(data)
    base_all, slots, energy = tail.incumbent.updated_reference(data)
    base = base_all[np.arange(len(slots))[:, None], slots].copy()
    base[..., 1] = energy
    current, upstream_lock = current_oof(data, slots, base)
    depth, depth_hash = tail.features.read_features(data, 'train', data.train, slots)
    training = tail.gather(bank, data.train, slots, depth)
    protocol = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': hashes,
                'incumbent_sha256': sha256(ANCHOR), 'incumbent_lock_sha256': upstream_lock,
                'training_depth_sha256': depth_hash['archive_sha256'], 'images_per_prediction': 1,
                'test_evaluations': 0}
    lock_path = output / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        shifts = {name: np.full_like(current, np.nan) for name in ARMS}
        above = np.zeros(len(data.train), dtype=bool)
        groups = []
        for fit, held in data.folds(7):
            f, h = (np.searchsorted(data.train, ids) for ids in (fit, held))
            predictions, _, _ = volume_moves(data, bank[0], fit, held, slots[h], [x[f] for x in training],
                                              [x[h] for x in training], current[h])
            for name, shift in predictions.items():
                shifts[name][h] = shift
            above[h] = tail.tail_masks(data, fit, held)['above_class_training_max'][:, 0]
            groups.append(h)
        if not all(np.isfinite(shift).all() for shift in shifts.values()):
            raise ValueError('Fold transfers must cover every aligned training view.')
        decision = choose(data, current, shifts, groups, above)
        atomic_json(lock_path, {**protocol, **decision, 'development_evaluations': 0})
        print(decision['qualified'], {k: (v['strength'], v['all_delta_ml'], v['above_class_delta_ml']) for k, v in decision['exploratory'].items()}, flush=True)
        return
    lock = read_json(lock_path)
    if any(lock[key] != val for key, val in protocol.items()):
        raise ValueError('Development must replay the original training lock.')
    incumbent = open_ledger(ANCHOR, data)
    dev_slots = np.broadcast_to(np.arange(VIEWS), incumbent.shape[:2])
    dev_depth, _ = tail.features.read_features(data, 'dev', data.val, dev_slots)
    query = tail.gather(bank, data.val, dev_slots, dev_depth)
    deviations, classification, _ = volume_moves(data, bank[0], data.train, data.val, dev_slots, training, query, incumbent[..., 0])
    inferred_classes = np.unique(data.classes[data.train])[classification]
    outputs = {}
    for name, option in lock['exploratory'].items():
        after = incumbent.copy()
        after[..., 0] = tail.apply(incumbent[..., 0], deviations[name], option['strength'])
        ledger = output / f'{name}-predictions.csv'
        if ledger.exists():
            raise FileExistsError(ledger)
        save_predictions(ledger, data, after, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), after)
        outputs[name] = {'candidate': metrics(data, after, data.val), 'paired': paired(data, incumbent, after),
                         'tail': tail.stress_score(data, incumbent, after), 'rule': option,
                         'changed_images': int(np.count_nonzero(after[..., 0] != incumbent[..., 0])),
                         'ledger_sha256': sha256(ledger)}
    atomic_json(output / 'results.json', {'baseline': metrics(data, incumbent, data.val), 'variants': outputs,
                                         'qualified': lock['qualified'], 'training_lock_sha256': sha256(lock_path),
                                         'dev_class_accuracy': float((inferred_classes == data.classes[data.val, None]).mean()),
                                         'development_evaluations': 1, 'test_evaluations': 0})
    print({k: v['candidate']['selection_score'] for k, v in outputs.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
