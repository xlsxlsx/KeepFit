"""Test whether the trained digital and physical amount contrasts improve the strong reference."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_phase7_scale_pairs as phase7
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-phase9-physical-transfer-v1'
STUDENT = ROOT / 'metafood3d-v2-phase9-physical-contrast-v1'
ARMS = ('physical-ratio', 'digital-invariance', 'joint')
WEIGHTS = (.03125, .0625, .125, .25, .5)


def rules(data, reference, slots, raw, proxy):
    target = data.targets[data.train, None].astype(np.float64)
    match = np.arange(len(slots))[:, None], slots
    groups = [[np.searchsorted(data.train, np.setdiff1d(data.train, row)) for row in proxy['fit_folds']],
              [np.searchsorted(data.train, held) for _, held in data.folds(7)]]
    for fold in groups:
        np.testing.assert_array_equal(np.sort(np.concatenate(fold)), np.arange(len(data.train)))
    choices, best_per_arm, grid = [], {name: [] for name in ARMS}, []
    for j in (0, 1):
        prior = reference[..., j]
        tests = []
        for name in ARMS:
            correction = (np.log1p(raw[name][..., j]) - np.log1p(raw['original-only'][..., j])).clip(-.5, .5)
            for strength in WEIGHTS:
                estimate = tail.apply(prior, correction, strength)
                delta = np.abs(estimate - target[..., j]) - np.abs(prior - target[..., j])
                all_check, exact_check = (np.stack([[float(sample[ix].mean()) for ix in fold] for fold in groups])
                                          for sample in (delta, delta[match]))
                mean, aligned = float(delta.mean()), float(delta[match].mean())
                winner = (mean < 0 and aligned < 0 and (np.sum(all_check < 0, axis=1) >= 4).all()
                          and (np.sum(exact_check < 0, axis=1) >= 4).all())
                tests.append({'arm': name, 'strength': strength, 'proxy_all_views_change': mean, 'aligned_change': aligned,
                              'all_views_by_folds': all_check.tolist(), 'aligned_by_folds': exact_check.tolist(),
                              'eligible': bool(winner), 'worst': max(mean, aligned)})
        choices.append(min((x for x in tests if x['eligible']), key=lambda x: x['worst'], default=None))
        for name in ARMS:
            best_per_arm[name].append(min((x for x in tests if x['arm'] == name), key=lambda x: x['worst']))
        grid.append(tests)
    return choices, best_per_arm, grid


def run(stage):
    data = Development.load(PREPARED)
    ref, slots, energy = tail.incumbent.updated_reference(data)
    phase6_oof = phase7.OUTPUT / 'training-oof.npz'
    training = read_json(phase7.OUTPUT / 'training-lock.json')
    if training['oof_sha256'] != sha256(phase6_oof) or training['phase6_sha256'] != sha256(phase7.PARENT):
        raise ValueError('The strong Phase 6 reference has changed.')
    match = np.arange(len(slots))[:, None], slots
    with np.load(phase6_oof, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], data.train)
        np.testing.assert_array_equal(z['slots'], slots)
        ref[..., 0] = tail.apply(ref[..., 0], z['phase6'], phase7.PARENT_STRENGTH)
    ref[(*match, 1)] = energy
    archive = STUDENT / 'training-oof.npz'
    recipe = read_json(STUDENT / 'training-lock.json')
    if recipe['training_oof_sha256'] != sha256(archive) or recipe['dataset'] != data.fingerprint or recipe['test_evaluations'] != 0:
        raise ValueError('The fit and held amounts from the student do not match their signed recipe.')
    evidence = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'parent_sha256': sha256(phase7.PARENT),
                'parent_oof_sha256': sha256(phase6_oof), 'student_oof_sha256': sha256(archive),
                'student_training_lock_sha256': sha256(STUDENT / 'training-lock.json'), 'test_evaluations': 0,
                'limitation': 'Archived original fits approximate the strong reference and use a slightly different fold division.'}
    lock = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        with np.load(archive, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['fit_dataset_ids'], data.train)
            original = {name: z[f'real-{name}'] for name in ('original-only', *ARMS)}
        selected, exploratory, grid = rules(data, ref, slots, original, recipe)
        atomic_json(lock, {**evidence, 'selected': selected, 'exploratory': exploratory, 'grid': grid,
                           'development_evaluations': 0})
        print('Selected physical corrections:', selected, flush=True)
        return
    signed = read_json(lock)
    if any(signed[k] != v for k, v in evidence.items()):
        raise ValueError('Training-only transfer protocol changed.')
    incumbent = open_ledger(phase7.PARENT, data)
    scores = read_json(STUDENT / 'results.json')
    if scores['training_lock_sha256'] != evidence['student_training_lock_sha256'] or scores['test_evaluations'] != 0:
        raise ValueError('The student development evaluation no longer matches its source.')
    inputs = {}
    for name in ('original-only', *ARMS):
        path = STUDENT / f'{name}-predictions.csv'
        if scores['variants'][name]['ledger_sha256'] != sha256(path):
            raise ValueError(f'The original RGB predictions for {name} changed.')
        inputs[name] = open_ledger(path, data)
    outcomes = {}
    for name, choices in {'training-qualified': signed['selected'], **signed['exploratory']}.items():
        points = incumbent.copy()
        for j, rule in enumerate(choices):
            if rule:
                right, left = (inputs[arm][..., j] for arm in (rule['arm'], 'original-only'))
                change = (np.log1p(right) - np.log1p(left)).clip(-.5, .5)
                points[..., j] = tail.apply(incumbent[..., j], change, rule['strength'])
        ledger = OUTPUT / f'{name}.csv'
        if ledger.exists():
            raise FileExistsError(ledger)
        save_predictions(ledger, data, points, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), points)
        outcomes[name] = {'metrics': metrics(data, points, data.val), 'paired': paired(data, incumbent, points),
                          'choices': choices, 'ledger_sha256': sha256(ledger)}
    atomic_json(OUTPUT / 'results.json', {'baseline': metrics(data, incumbent, data.val), 'results': outcomes,
                                         'training_lock_sha256': sha256(lock), 'test_evaluations': 0})
    print({name: f'{x["metrics"]["selection_score"]:.6%}' for name, x in outcomes.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
