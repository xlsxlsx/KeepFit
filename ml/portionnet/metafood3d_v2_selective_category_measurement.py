"""Separate the contributions of confirmed food category and observed weight."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_measurement as prior
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, save_predictions


OUTPUT = Path('research/portionnet/portionnet-selective-category-measurement-v1')
BUDGETS = (.1, .2, .3)
STEPS = (0., .25, .5, .75, 1.)
ACTIONS = ('confirmed-category', 'confirmed-category-and-mass')
NOISE = ('exact', 'minus10pct', 'plus10pct', 'rounded10')


def density(data, fit, held, known_mass):
    position = np.searchsorted(data.train, fit)
    grams = known_mass[position]
    volume, energy = data.targets[fit].astype(np.float64).T
    ratios = np.column_stack((volume / grams, energy / grams, energy / volume))
    fallback = np.median(ratios, axis=0)
    labels = data.classes[fit]
    options = {key: np.median(ratios[labels == key], axis=0) for key in np.unique(labels)}
    return np.vstack([options.get(i, fallback) for i in data.classes[held]])


def after(anchor, dims, weight, arm, steps):
    if arm == 'confirmed-category':
        values = np.stack((anchor[..., 0], anchor[..., 0] * dims[:, None, 2]), axis=-1)
    else:
        values = weight[:, None, None] * dims[:, None, :2]
    return anchor + np.asarray(steps) * (values - anchor)


def select(data, anchor, risk, mass, density_oof, folds):
    truth = data.targets[data.train, None].astype(np.float64)
    scale = truth.mean((0, 1))
    original = np.abs(anchor - truth)
    records = {}
    for budget in BUDGETS:
        flag = np.zeros(risk.shape, bool)
        for _, b in folds:
            flag[b] = prior.triage.top(risk[b], budget)
        choices = {}
        for action in ACTIONS:
            options = []
            measured = [prior.measurements(mass, kind) for kind in (NOISE if action.endswith('-mass') else ('exact',))]
            for v in ((0.,) if action == 'confirmed-category' else STEPS):
                for e in STEPS:
                    shifts = np.stack([np.abs(after(anchor, density_oof, grams, action, (v, e)) - truth) - original
                                      for grams in measured])
                    shifts *= flag[None, ..., None]
                    conditions = (shifts / scale).mean(axis=(0, -1)) * 100
                    deltas = [float(conditions[b].mean()) for _, b in folds]
                    options.append({'steps': [v, e], 'fold_gains_pp': deltas, 'noise_average_delta_pp': float(conditions.mean()),
                                    'folds_improved': sum(a < 0. for a in deltas),
                                    'eligible': bool((not (v or e)) or (np.all(shifts[0].mean((0, 1)) <= 0.) and sum(a < 0. for a in deltas) >= 4))})
            choices[action] = min((r for r in options if r['eligible']), key=lambda r: r['noise_average_delta_pp'])
        records[f'{budget:g}'] = choices
    return records


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    train, _, _, risk, mass, old, evidence = prior.freeze(data)
    folds, _, _ = prior.fold_locations(data)
    bank = np.full((len(data.train), 3), np.nan)
    for known, held in folds:
        bank[held] = density(data, data.train[known], data.train[held], mass)
    choices = select(data, train, risk, mass, bank, folds)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'upstream': evidence, 'selection': choices,
                      'policy_before_any_measurement': 'signed, previous, RGB-only depth-risk ranking, same photo requests for every action',
                      'historical_test_evaluations': 0})
    a, record, risk, mass_val, proof = prior.observed(data, evidence)
    calibrated = density(data, data.train, data.val, mass)
    true = data.targets[data.val].astype(np.float64)
    groups = dict(zip(('above_class_max', 'within_class_range'), prior.size_groups.split_masks(data, data.train, data.val), strict=True))
    result = {}
    for budget in BUDGETS:
        kind = f'{budget:g}'
        active = prior.triage.top(risk, budget)
        result[kind] = {}
        options = {**choices[kind], 'previous-mass-only': {'steps': None}}
        for label, entry in options.items():
            rules = prior.recipe('mass', old)[prior.DEFAULT] if label == 'previous-mass-only' else None
            results = {}
            for stress in NOISE:
                reading = prior.measurements(mass_val, stress)
                mixed = (prior.condition('mass', a, reading, record, rules) if label == 'previous-mass-only'
                         else after(a, calibrated, reading, label, entry['steps']))
                final = np.where(active[..., None], mixed, a)
                details = prior.describe(data, a, final, active, true, groups, budget == .2)
                if stress == 'exact' and budget == .2:
                    path = OUTPUT / f'{label}-20pct-predictions.csv'
                    save_predictions(path, data, final, data.val)
                    np.testing.assert_array_equal(prior.open_ledger(path, data), final)
                    details['ledger_sha256'] = sha256(path)
                results[stress] = details
            result[kind][label] = results
            print(kind, label, results['exact']['metrics'], flush=True)
    atomic_json(OUTPUT / 'results.json', {'lock_sha256': sha256(lock), 'dev_inputs': proof, 'rows': result,
                'note': 'Category confirmation was simulated with held specimen categories and exact grams with its annotated weight, after ranking.',
                'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
