"""Test a conservative volume lift on large estimates missed by the Phase 6 gate."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase7_gate as parent
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase7-gate-extension-v1')
ARMS = ('agreement', 'agreement-near-support', 'relative-support-control', 'above-quantity-control')
VOLUME_QUANTILES = (.65, .75, .85, .9)
STRENGTHS = (.0625, .125, .25, .5)


def amplitude(reference, primary, alternate, volume_limit):
    anchor = reference[..., 0]
    log_anchor = np.log1p(anchor)
    plain, scaled, _, support = np.moveaxis(primary[..., 0, :], -1, 0)
    plain2, scaled2, _, _ = np.moveaxis(alternate[..., 0, :], -1, 0)
    # The old guard also requires the neighbor-transported absolute estimate to
    # exceed the incumbent, which can fail even if two relative cues are positive.
    agreed = np.minimum(scaled - plain, scaled2 - plain2).clip(0., .6)
    near_support = log_anchor >= support - .18
    relative = (log_anchor - support).clip(0., .6)
    above = anchor >= volume_limit
    missed = parent.volume_shift(reference, primary) == 0.
    active = above & missed
    return dict(zip(ARMS, (agreed * active, agreed * active * near_support,
                           relative * active, (log_anchor - np.log1p(volume_limit)).clip(0., .6) * active), strict=True))


def slices(data, folds, reference, model, alt):
    variants = {(rule, q): np.full(reference.shape[:2], np.nan) for rule in ARMS for q in VOLUME_QUANTILES}
    upper, within = np.zeros((2, len(reference)), dtype=bool)
    groups = []
    for fit, held in folds:
        h = np.searchsorted(data.train, held)
        groups.append(h)
        upper[h], within[h] = parent.split_masks(data, fit, held)
        for q in VOLUME_QUANTILES:
            limit = np.quantile(data.targets[fit, 0].astype(np.float64), q)
            for arm, values in amplitude(reference[h], model[h], alt[h], limit).items():
                variants[arm, q][h] = values
    if not all(np.isfinite(x).all() for x in variants.values()):
        raise ValueError('Every image must appear in its own validation fold.')
    return variants, upper, within, groups


def select(data, folds, reference, p6, model, alternate):
    volume = reference[..., 0]
    v6 = parent.transport.apply(volume, parent.volume_shift(reference, model), p6['strength'])
    truth = data.targets[data.train, None, 0]
    signals, upper, within, groups = slices(data, folds, reference, model, alternate)
    trials = []
    for (arm, q), shift in signals.items():
        for strength in STRENGTHS:
            prediction = parent.transport.apply(v6, shift, strength)
            r = parent.trial_metrics(prediction, v6, truth, upper, within, groups)
            eligible = (r['fold_wins'] >= 4 and r['mae_change_ml'] < 0. and r['upper_mae_change_ml'] < 0.
                        and r['mape_change_pp'] <= 0. and r['within_mae_change_ml'] <= 0.)
            trials.append({'arm': arm, 'q': q, 'strength': strength, **r, 'eligible': eligible})

    def best(rows):
        return min(rows, key=lambda r: (r['mae_change_ml'], r['upper_mae_change_ml']), default=None)

    choices = {'jointly-protected': best(x for x in trials if x['eligible']),
               'scale-rescue': best(x for x in trials if x['arm'].startswith('agreement') and x['edited_training_views']),
               'high-primary-control': best(x for x in trials if x['arm'].endswith('control') and x['edited_training_views'])}
    return choices, trials


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(parent.transport.features.common.PREPARED)
    folds = data.folds(parent.transport.features.common.SEED)
    ref, slots, energy = parent.transport.incumbent.updated_reference(data)
    ref = ref[np.arange(len(slots))[:, None], slots].copy()
    ref[..., 1] = energy
    preregistration = parent.OUTPUT / 'training-lock.json'
    signature = read_json(preregistration)
    p6 = read_json(parent.phase6.OUTPUT / 'training-lock.json')['volume_choice']
    names = (signature['primary_model'], signature['second_model'])
    if (sha256(parent.ARCHIVE) != signature['archive_sha256'] or signature['primary_model'] != p6['model']
            or signature['phase6_sha256'] != sha256(parent.PARENT_LEDGER) or signature['dataset'] != data.fingerprint):
        raise ValueError('The previous gate inputs changed.')
    with np.load(parent.ARCHIVE, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        np.testing.assert_array_equal(archive['slots'], slots)
        model, alt = (archive[x] for x in names)
    anchor = {'input_manifest': data.fingerprint, 'source_sha256': sha256(__file__),
              'prior_lock_sha256': sha256(preregistration), 'phase6_sha256': sha256(parent.PARENT_LEDGER),
              'test_evaluations': 0, 'images_per_prediction': 1}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        choices, trials = select(data, folds, ref, p6, model, alt)
        atomic_json(lock_path, {**anchor, 'choices': choices, 'trials': trials, 'development_evaluations': 0})
        print('Locked', choices, flush=True)
        return
    lock = read_json(lock_path)
    if any(lock[k] != v for k, v in anchor.items()):
        raise ValueError('The rule changed after its training lock.')
    phase5 = open_ledger(parent.transport.incumbent.ANCHOR, data)
    incumbent = open_ledger(parent.PARENT_LEDGER, data)
    cache = parent.transport.features
    bank, _ = cache.inputs(data)
    td, _ = cache.read_features(data, 'train', data.train, slots)
    sd = np.broadcast_to(np.arange(VIEWS), phase5.shape[:2])
    dd, _ = cache.read_features(data, 'dev', data.val, sd)
    known = parent.transport.gather(bank, data.train, slots, td)
    query = parent.transport.gather(bank, data.val, sd, dd)
    estimates = parent.transport.forecast(data, data.train, data.val, known, query, set(names))
    m, n = (estimates[x] for x in names)
    np.testing.assert_array_equal(phase5[..., 1], incumbent[..., 1])
    np.testing.assert_array_equal(parent.transport.apply(phase5[..., 0], parent.volume_shift(phase5, m), p6['strength']), incumbent[..., 0])
    results = {}
    for name, choice in lock['choices'].items():
        if not choice:
            continue
        limit = np.quantile(data.targets[data.train, 0].astype(np.float64), choice['q'])
        delta = amplitude(phase5, m, n, limit)[choice['arm']]
        prediction = incumbent.copy()
        prediction[..., 0] = parent.transport.apply(incumbent[..., 0], delta, choice['strength'])
        path = OUTPUT / f'{name}-predictions.csv'
        if path.exists():
            raise FileExistsError(path)
        save_predictions(path, data, prediction, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), prediction)
        results[name] = {'metrics': metrics(data, prediction, data.val), 'delta_vs_phase6': paired(data, incumbent, prediction),
                         'subgroups': parent.subgroup(data, prediction, incumbent), 'training_choice': choice, 'volume_limit_ml': float(limit),
                         'added_volume_corrections': int(np.count_nonzero(prediction[..., 0] != incumbent[..., 0])),
                         'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', {'phase5': metrics(data, phase5, data.val),
                                         'phase6': metrics(data, incumbent, data.val), 'results': results,
                                         'training_lock_sha256': sha256(lock_path), 'development_evaluations': len(results),
                                         'test_evaluations': 0})
    print({key: value['metrics']['selection_score'] for key, value in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
