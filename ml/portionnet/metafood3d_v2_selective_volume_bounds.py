"""Fuse an approximate volume only as far as its stated measurement interval requires."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_measurement as prior
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, save_predictions


OUTPUT = Path('research/portionnet/portionnet-selective-volume-bounds-v1')
BUDGET = .20
TOLERANCES = (.10, .20)
ENERGY_STRENGTHS = (0., .125, .25, .5)
OFFSETS = (0., -.05, .05, -.10, .10, -.20, .20, -.30, .30)


def projection(previous, volume_reading, error_limit):
    lower = volume_reading[:, None] / (1. + error_limit)
    upper = volume_reading[:, None] / (1. - error_limit)
    return np.clip(previous, lower, upper)


def adjusted(anchor, read, active, tolerance, energy_part, mode):
    previous = anchor[..., 0]
    if mode == 'measured':
        volume = np.broadcast_to(read[:, None], previous.shape)
    elif mode == 'half':
        volume = (previous + read[:, None]) / 2.
    else:
        volume = projection(previous, read, tolerance)
    energy = anchor[..., 1]
    if energy_part:
        ratio = (volume / previous.clip(1.)).clip(.15, 6.)
        energy = energy * (1. + energy_part * (ratio - 1.))
    result = np.stack((volume, energy), axis=-1)
    return np.where(active[..., None], result, anchor)


def fit_energy(data, anchor, active, tolerance, folds):
    truth = data.targets[data.train].astype(np.float64)
    norms = truth.mean(0)
    shift = [x for x in OFFSETS if abs(x) <= tolerance]
    absolute = np.abs(anchor - truth[:, None])
    entries = []
    for fraction in ENERGY_STRENGTHS:
        noise_errors = []
        for factor in shift:
            observation = truth[:, 0] * (1. + factor)
            change = np.abs(adjusted(anchor, observation, active, tolerance, fraction, 'interval') - truth[:, None]) - absolute
            if np.any(change[..., 0] > 1.e-9):
                raise ValueError('A bounded measurement could not make the physical volume estimate worse.')
            noise_errors.append(change)
        difference = np.stack(noise_errors)
        scores = 100 * (difference / norms).mean(-1)
        fold_wins = int(sum(scores[:, h].mean() < 0. for _, h in folds))
        energy_worst = float(difference[..., 1].mean((1, 2)).max())
        entries.append({'energy_part': fraction, 'training_worst_composite_delta_pp': float(scores.mean((1, 2)).max()),
                        'training_mean_composite_delta_pp': float(scores.mean()), 'training_noise_fold_wins': fold_wins,
                        'training_worst_energy_delta_kcal': energy_worst,
                        'eligible': bool(fraction == 0. or (fold_wins >= 4 and energy_worst <= 0.))})
    chosen = min((r for r in entries if r['eligible']), key=lambda row: row['training_worst_composite_delta_pp'])
    return {'selected': chosen, 'trialed': entries}


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    anchor, _, _, risk, _, _, inputs = prior.freeze(data)
    folds, _, _ = prior.fold_locations(data)
    chosen_views = np.zeros(risk.shape, bool)
    for _, h in folds:
        chosen_views[h] = prior.triage.top(risk[h], BUDGET)
    selected = {f'{m:g}': fit_energy(data, anchor, chosen_views, m, folds) for m in TOLERANCES}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': inputs,
                       'budget': BUDGET, 'tolerances_are_external_maximum_relative_errors': TOLERANCES,
                       'train_only_selection': selected, 'historical_test_evaluations': 0})
    phase6, _, risk, _, dev_inputs = prior.observed(data, inputs)
    active = prior.triage.top(risk, BUDGET)
    truth = data.targets[data.val].astype(np.float64)
    groups = dict(zip(('above_class_max', 'within_class_range'), prior.size_groups.split_masks(data, data.train, data.val), strict=True))
    outputs = {}
    for tolerance in TOLERANCES:
        frac = selected[f'{tolerance:g}']['selected']['energy_part']
        options = {'exact-reading-and-half-energy': ('measured', .5), 'half-blend': ('half', 0.),
                   'project-volume-keep-energy': ('interval', 0.), 'project-volume-with-locked-energy': ('interval', frac)}
        results = {}
        for name, (mode, energy) in options.items():
            card = {}
            for offset in OFFSETS:
                read = truth[:, 0] * (1. + offset)
                out = adjusted(phase6, read, active, tolerance, energy, mode)
                label = f'{offset:+.0%}'
                row = prior.describe(data, phase6, out, active, truth, groups, True)
                change = np.abs(out[..., 0] - truth[:, None, 0]) - np.abs(phase6[..., 0] - truth[:, None, 0])
                row['views_worsened_volume'] = int(np.count_nonzero(change > 1.e-9))
                if mode == 'interval' and abs(offset) <= tolerance and row['views_worsened_volume']:
                    raise ValueError('The signed interval is inconsistent with an in-bound reading.')
                if mode == 'interval' and name == 'project-volume-with-locked-energy' and abs(offset) in (0., tolerance):
                    ledger = OUTPUT / f'bound-{tolerance:.0%}-bias-{label}.csv'
                    save_predictions(ledger, data, out, data.val)
                    np.testing.assert_array_equal(prior.open_ledger(ledger, data), out)
                    row['ledger_sha256'] = sha256(ledger)
                card[label] = row
            results[name] = {'mode': mode, 'energy_part': energy, 'reading_bias': card}
            print(tolerance, name, {bias: round(100 * row['metrics']['selection_score'], 4) for bias, row in card.items()}, flush=True)
        outputs[f'{tolerance:g}'] = results
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock),
                'dev_inputs': dev_inputs, 'budget_count': int(active.sum()), 'development': outputs,
                'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
