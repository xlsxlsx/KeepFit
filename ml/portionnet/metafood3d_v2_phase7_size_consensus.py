"""Require independent single-image class and scale hypotheses before correcting large volumes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase7_size_donors as donors
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase7-size-consensus-v1')
ARMS = ('cross-appearance-consensus', 'large-up', 'large-signed', 'same-class-upper-donor')


def shifts(data, rgb, fit, held, slots, known, query, anchor):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Fitting categories and donors must exclude every held original specimen.')
    _, member, crop_class, _ = donors.inferred_category(data, [rgb[0]] * 3, fit, held, slots)
    _, _, part_class, _ = donors.inferred_category(data, [rgb[2]] * 3, fit, held, slots)
    volume = data.targets[fit, 0].astype(float)
    base = anchor.reshape(-1)
    same_a = crop_class[:, None] == member
    same_b = part_class[:, None] == member
    log_volume = np.log1p(volume)
    cutoff = np.array([np.quantile(volume[member == c], .65) for c in range(int(member.max()) + 1)])
    upper = same_a & (volume[None] >= cutoff[crop_class, None])
    for pose, similarity, relative in donors.tail.matched_pairs(known, query):
        if pose == .25:
            break
    learned = relative[..., :2].clip(-1.25, 1.25) * donors.tail.fit_exponents(data, fit, known[-1])[:2, 0]
    midpoint = np.log1p(base)
    signs = np.stack([donors.weighted_percentile(log_volume[None] + scale, 18. * similarity, mask, .5) - midpoint
                      for scale in np.moveaxis(learned, -1, 0) for mask in (same_a, same_b)])
    positive = signs.min(0).clip(0., .65)
    negative = signs.max(0).clip(-.5, 0.)
    large = base >= np.quantile(volume, .75)
    same = crop_class == part_class
    high = donors.weighted_percentile(log_volume[None] + learned.min(-1), 18. * similarity, upper, .5) - midpoint
    return {'cross-appearance-consensus': positive.reshape(anchor.shape),
            'large-up': (large * positive).reshape(anchor.shape),
            'large-signed': (large * (positive + negative)).reshape(anchor.shape),
            'same-class-upper-donor': (same * large * high.clip(0., .65)).reshape(anchor.shape)}, same.reshape(anchor.shape)


def select(data, anchor, shifts_by_arm, above, groups):
    truth = data.targets[data.train, None, 0]
    rules = {}
    for arm, shift in shifts_by_arm.items():
        trials = []
        for weight in donors.STRENGTHS:
            result = donors.tail.apply(anchor, shift, weight)
            delta = (np.abs(result - truth) - np.abs(anchor - truth)).mean(1)
            by_fold = [float(delta[i].mean()) for i in groups]
            change, tail_change = float(delta.mean()), float(delta[above].mean())
            wins = sum(x < 0. for x in by_fold)
            trials.append({'arm': arm, 'strength': weight, 'delta_ml': change, 'above_class_delta_ml': tail_change,
                           'fold_delta_ml': by_fold, 'fold_wins': wins, 'passes': change < 0 and tail_change < 0 and wins >= 4})
        rules[arm] = trials
    options = [item for trials in rules.values() for item in trials if item['passes']]
    chosen = min(options, key=lambda x: x['delta_ml'], default=None)
    return {'chosen': chosen, 'trials': rules, 'comparison': {k: min(v, key=lambda r: r['delta_ml']) for k, v in rules.items()}}


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(donors.tail.features.common.PREPARED)
    bank, receipt = donors.tail.features.inputs(data)
    base_all, slots, energy = donors.tail.incumbent.updated_reference(data)
    base = base_all[np.arange(len(slots))[:, None], slots].copy()
    base[..., 1] = energy
    current, upstream_lock = donors.current_oof(data, slots, base)
    tr, tr_hash = donors.tail.features.read_features(data, 'train', data.train, slots)
    training = donors.tail.gather(bank, data.train, slots, tr)
    protocol = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'inputs': receipt,
                'shared_donor_helpers_sha256': sha256(donors.__file__), 'incumbent_sha256': sha256(donors.ANCHOR),
                'train_depth_sha256': tr_hash['archive_sha256'], 'incumbent_lock_sha256': upstream_lock,
                'images_per_prediction': 1, 'test_evaluations': 0}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        proposed = {arm: np.full_like(current, np.nan) for arm in ARMS}
        above = np.zeros(len(data.train), dtype=bool)
        groups = []
        for fit, held in data.folds(7):
            f, h = (np.searchsorted(data.train, i) for i in (fit, held))
            changes, _ = shifts(data, bank[0], fit, held, slots[h], [x[f] for x in training], [x[h] for x in training], current[h])
            for arm, delta in changes.items():
                proposed[arm][h] = delta
            above[h] = donors.tail.tail_masks(data, fit, held)['above_class_training_max'][:, 0]
            groups.append(h)
        if not all(np.isfinite(x).all() for x in proposed.values()):
            raise ValueError('Held specimens are missing from the training comparison.')
        decision = select(data, current, proposed, above, groups)
        atomic_json(lock_path, {**protocol, **decision, 'development_evaluations': 0})
        print(decision['chosen'], decision['comparison'], flush=True)
        return
    decision = read_json(lock_path)
    if any(decision[key] != value for key, value in protocol.items()):
        raise ValueError('Development must replay the original training decision.')
    incumbent = open_ledger(donors.ANCHOR, data)
    dev_slots = np.broadcast_to(np.arange(VIEWS), incumbent.shape[:2])
    dv, _ = donors.tail.features.read_features(data, 'dev', data.val, dev_slots)
    proposed, agreed = shifts(data, bank[0], data.train, data.val, dev_slots, training,
                              donors.tail.gather(bank, data.val, dev_slots, dv), incumbent[..., 0])
    options = dict(decision['comparison'])
    if decision['chosen']:
        options['qualified'] = decision['chosen']
    records = {}
    for name, rule in options.items():
        result = incumbent.copy()
        result[..., 0] = donors.tail.apply(incumbent[..., 0], proposed[rule['arm']], rule['strength'])
        ledger = OUTPUT / f'{name}-predictions.csv'
        if ledger.exists():
            raise FileExistsError(ledger)
        save_predictions(ledger, data, result, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), result)
        records[name] = {'candidate': metrics(data, result, data.val), 'paired': paired(data, incumbent, result),
                         'tail': donors.tail.stress_score(data, incumbent, result), 'rule': rule,
                         'changed_images': int(np.count_nonzero(result[..., 0] != incumbent[..., 0])),
                         'ledger_sha256': sha256(ledger)}
    atomic_json(OUTPUT / 'results.json', {'baseline': metrics(data, incumbent, data.val), 'variants': records,
                                         'training_lock_sha256': sha256(lock_path), 'chosen': decision['chosen'],
                                         'same_class_votes': int(agreed.sum()), 'development_evaluations': 1, 'test_evaluations': 0})
    print({name: round(100 * r['candidate']['selection_score'], 7) for name, r in records.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
