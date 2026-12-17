"""Estimate the smallest optional volume-reading budget that can meet the target."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_volume_bounds as bounds
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/portionnet-target-minimum-measurement-v1')
BUDGETS = (.05, .075, .10, .125, .15, .175, .20, .225, .25, .30, .35, .40, .50)
TARGET = 25.
N = 401


def scores(anchor, gold, norms, flags, tolerance, kcal):
    draw = np.linspace(-tolerance, tolerance, N)
    previous = np.abs(anchor - gold[:, None])
    # Readings are hypothetical. Their relative error is perturbed jointly for all views of each food.
    loss = []
    for bias in draw:
        proposed = bounds.adjusted(anchor, gold[:, 0] * (1. + bias), flags, tolerance, kcal, 'interval')
        loss.append(np.abs(proposed - gold[:, None]))
    error = np.asarray(loss)
    if np.any(error[..., 0] - previous[None, ..., 0] > 1.e-9):
        raise ValueError('A declared in-bound reading must not worsen any physical volume estimate.')
    score = 100 * (error / norms).mean((2, 3))
    if not np.isfinite(score).all():
        raise ValueError('The measurement stress scores are incomplete.')
    group = score.max(0)
    random_score = np.random.default_rng(2023).integers(N, size=(1000, len(gold)))
    trials = score[random_score, np.arange(len(gold))[None]].mean(1)
    exact_mean = error[N // 2].mean((0, 1))
    worst_kcal = error[..., 1].mean(2).max(0).mean()
    return {'aided_views': int(flags.sum()), 'coverage_pct': float(flags.mean() * 100),
            'distinct_foods': int(flags.any(1).sum()), 'exact_mae_ml_kcal': exact_mean.tolist(),
            'exact_composite_pct': float(score[N // 2].mean()), 'worst_common_bias_pct': float(score.mean(1).max()),
            'worst_independent_by_food_pct': float(group.mean()), 'mean_random_bias_pct': float(trials.mean()),
            'worst_possible_heat_mae_kcal_on_grid': float(worst_kcal)}


def evaluate(anchor, labels, cutoff_risk, portions, norms, training_groups, weights):
    results = {}
    for key, rank in {'depth-risk': cutoff_risk, 'estimated-volume': anchor[..., 0]}.items():
        results[key] = {}
        for tolerance, kcal in weights.items():
            tolerance = float(tolerance)
            table = {}
            for part in portions:
                if training_groups:
                    flags = np.zeros(rank.shape, bool)
                    for _, h in training_groups:
                        flags[h] = bounds.prior.triage.top(rank[h], part)
                else:
                    flags = bounds.prior.triage.top(rank, part)
                index = f'{part:g}'
                table[index] = scores(anchor, labels, norms, flags, tolerance, kcal)
                table[index]['training_rank_cutoff'] = float(np.quantile(rank, 1. - part, method='higher'))
            first = next((index for index, metric in table.items() if metric['worst_independent_by_food_pct'] <= TARGET), None)
            results[key][f'{tolerance:g}'] = {'fixed_energy_fraction': kcal, 'risk_budgets': table,
                                               'lowest_grid_budget_meeting_target': first}
    return results


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    anchor, _, _, risk, _, _, source = bounds.prior.freeze(data)
    folds, _, _ = bounds.prior.fold_locations(data)
    archive = bounds.OUTPUT / 'training-lock.json'
    recipe = read_json(archive)
    if recipe['inputs'] != source or recipe['dataset'] != data.fingerprint:
        raise ValueError('The signed volume interval must use exactly the same training inputs.')
    weights = {key: row['selected']['energy_part'] for key, row in recipe['train_only_selection'].items()}
    norm = data.targets[data.train].mean(0, dtype=np.float64)
    choice = evaluate(anchor, data.targets[data.train].astype(np.float64), risk, BUDGETS, norm, folds, weights)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'upstream': source,
                'bounds_lock_sha256': sha256(archive), 'chosen_using_worst_per_food': choice, 'goal_composite_pct': TARGET,
                'historical_test_evaluations': 0})
    reference, _, dev_risk, _, cert = bounds.prior.observed(data, source)
    y = data.targets[data.val].astype(np.float64)
    fixed = evaluate(reference, y, dev_risk, BUDGETS, norm, None, weights)
    for name, block in choice.items():
        for key, table in block.items():
            take = table['lowest_grid_budget_meeting_target']
            report = fixed[name][key]
            report['budget_frozen_on_training'] = take
            if take is not None:
                cutoff = table['risk_budgets'][take]['training_rank_cutoff']
                score = dev_risk if name == 'depth-risk' else reference[..., 0]
                report['fixed_threshold_development'] = scores(reference, y, norm, score >= cutoff, float(key), weights[key])
            print(name, key, 'training', take, 'dev grid', report['lowest_grid_budget_meeting_target'],
                  'at old 20%:', report['risk_budgets']['0.2']['worst_independent_by_food_pct'], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock), 'dev_data': cert,
                'typical_baseline_composite_pct': float(100 * (np.abs(reference - y[:, None]) / norm).mean()),
                'development': fixed, 'measurement_source': 'Hypothetical readings from registered specimen volume and added error.',
                'bias_grid_steps': N, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
