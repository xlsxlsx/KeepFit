"""Test whether a reported weight can choose better visual density references."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_measurement as upstream
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, save_predictions


OUTPUT = Path('research/portionnet/portionnet-selective-mass-neighbors-v1')
MASS_MATCH = (0., .35, 1., 2.)
STRENGTHS = (0., .125, .25, .5, .75)
LIMITS = (.35, .70, None)
SCOPE = ('largest-volume', 'highest-energy', 'largest-composite', 'old-depth-risk')
STRESS = ('exact', 'minus10pct', 'plus10pct', 'rounded10')


def density_inputs(visual, data, fit, query, slots, grams):
    rank = np.zeros((len(query), slots.shape[1], len(fit)), dtype=np.float32)
    for features, weight in zip(visual, (.5, .25, .25), strict=True):
        center = features[fit].mean((0, 1))
        named = upstream.prior.common.unit(features[fit].mean(1) - center)
        query_features = upstream.prior.common.unit(features[query[:, None], slots] - center)
        rank += weight * (query_features @ named.T)
    width = 24
    idx = np.argsort(rank, axis=-1, kind='stable')[..., -width:]
    candidate = fit[idx]
    fit_pos = np.searchsorted(data.train, candidate)
    fitted_mass = grams[fit_pos]
    targets = data.targets[candidate].astype(np.float64)
    score = np.take_along_axis(rank, idx, axis=-1)
    return {'visual': score, 'weights': fitted_mass, 'density': targets / fitted_mass[..., None]}


def quantities(inputs, measured, factor):
    source = inputs['density'].clip(1.e-3)
    ref_score = inputs['visual'].astype(np.float64)
    log_difference = np.abs(np.log(inputs['weights']) - np.log(measured[:, None, None]))
    weights = 12. * ref_score - factor * log_difference
    weights = np.exp(weights - weights.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    logs = (np.log(source) * weights[..., None]).sum(-2)
    return measured[:, None, None] * np.exp(logs)


def adjust(anchor, values, strength, limit):
    delta = values - anchor
    if limit is not None:
        scale = np.maximum(anchor, (10., 15.))
        delta = np.clip(delta, -limit * scale, limit * scale)
    return anchor + np.asarray(strength) * delta


def nested(visual, data, slots, grams, folds):
    banks = {}
    for fit, held in folds:
        bank = density_inputs(visual, data, data.train[fit], data.train[held], slots[held], grams)
        for key, table in bank.items():
            banks.setdefault(key, np.zeros((len(data.train), *table.shape[1:]), dtype=table.dtype))[held] = table
    return banks


def selections(data, anchor, masks, candidates, grams, groups, scale):
    folds, upper, within = groups
    truth = data.targets[data.train, None].astype(np.float64)
    errors = np.abs(anchor - truth)
    values = {name: {factor: quantities(candidates, upstream.measurements(grams, name), factor) for factor in MASS_MATCH}
              for name in STRESS}
    options = {(rule, budget): np.zeros(anchor.shape[:2], bool) for rule in masks for budget in upstream.BUDGETS}
    for _, held in folds:
        for (rule, budget), flag in options.items():
            flag[held] = upstream.triage.top(masks[rule][held], budget)
    results = {}
    for rule, budget in options:
        flag = options[rule, budget]
        baseline = errors[flag].mean(0).tolist()
        table = results.setdefault(f'{budget:g}', [])
        for alpha in MASS_MATCH:
            proposed = [by_factor[alpha] for by_factor in values.values()]
            for limit in LIMITS:
                for a in STRENGTHS:
                    for b in STRENGTHS:
                        if not (a or b):
                            continue
                        shifts = np.stack([np.abs(adjust(anchor, item, (a, b), limit) - truth) - errors for item in proposed])
                        shifts *= flag[None, ..., None]
                        total_noise = shifts.mean(0)
                        score = (total_noise / scale).mean(-1)
                        per_fold = [float(score[held].mean() * 100) for _, held in folds]
                        mape_delta = np.array([100 * (shifts[0, truth[:, 0, i] > 0, :, i] / truth[truth[:, 0, i] > 0, :, i]).mean()
                                               for i in (0, 1)])
                        changes = shifts[0].mean((0, 1))
                        ordinary = shifts[0, within].mean((0, 1))
                        tail = shifts[0, upper].mean((0, 1))
                        valuable = (sum(x < 0. for x in per_fold) >= 4 and float(score.mean()) < 0. and
                                     np.all(changes <= 0.) and np.all(ordinary <= 0.) and np.all(tail <= 0.) and np.all(mape_delta <= 0.))
                        table.append({'policy': rule, 'budget': budget, 'mass_proximity': alpha, 'step_size': [a, b],
                                      'max_step_fraction': limit, 'eligible': bool(valuable), 'train_noise_average_delta_pp': float(score.mean() * 100),
                                      'fold_delta_pp': per_fold, 'train_exact_mae_delta': changes.tolist(),
                                      'within_ordinary_mae_delta': ordinary.tolist(), 'tail_mae_delta': tail.tolist(),
                                      'train_exact_mape_delta_pp': mape_delta.tolist(), 'training_selected_mae_before': baseline,
                                      'threshold': float(np.quantile(masks[rule], 1. - budget, method='higher'))})
    choices = {}
    for budget, table in results.items():
        table.sort(key=lambda x: x['train_noise_average_delta_pp'])
        choices[budget] = {'unconditional_candidate': next((r for r in table if r['eligible'] and r['mass_proximity'] == 0.), None),
                           'mass_matched_candidate': next((r for r in table if r['eligible'] and r['mass_proximity'] > 0.), None),
                           'unrestricted_lowest': table[0], 'evaluated_candidates': len(table),
                           'eligible_candidates': sum(r['eligible'] for r in table)}
    return choices


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    baseline, slots, _, risk, grams, reference, proof = upstream.freeze(data)
    del reference
    visual, _, visual_sha = upstream.prior.common.rgb_inputs(data)
    scale = data.targets[data.train].mean(0, dtype=np.float64)
    train_groups = upstream.fold_locations(data)
    evidence = nested(visual, data, slots, grams, train_groups[0])
    selected = selections(data, baseline, upstream.priority(baseline, risk, scale), evidence, grams, train_groups, scale)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUT / 'training-lock.json'
    atomic_json(lock_path, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': proof,
                            'rgb_sha256': visual_sha, 'candidate_policy': SCOPE, 'threshold_and_density_fit_training_only': True,
                            'stresses_for_model_selection': STRESS, 'choices': selected, 'historical_test_evaluations': 0})
    previous, _, risk, truth_mass, dev_receipt = upstream.observed(data, proof)
    truth = data.targets[data.val].astype(np.float64)
    groups = dict(zip(('above_class_max', 'within_class_range'), upstream.size_groups.split_masks(data, data.train, data.val), strict=True))
    slots = np.broadcast_to(np.arange(VIEWS), previous.shape[:2])
    similar = density_inputs(visual, data, data.train, data.val, slots, grams)
    priority = upstream.priority(previous, risk, scale)
    evaluation = {}
    for budget, plans in selected.items():
        result = {}
        for label in ('unconditional_candidate', 'mass_matched_candidate'):
            plan = plans[label]
            if not plan:
                continue
            rank = priority[plan['policy']]
            flag = upstream.triage.top(rank, float(budget))
            by_condition = {}
            for condition in (*STRESS, 'minus20pct', 'plus20pct'):
                measured = upstream.measurements(truth_mass, condition)
                candidate = quantities(similar, measured, plan['mass_proximity'])
                forecast = adjust(previous, candidate, plan['step_size'], plan['max_step_fraction'])
                p = np.where(flag[..., None], forecast, previous)
                summary = upstream.describe(data, previous, p, flag, truth, groups, float(budget) == .2)
                if condition == 'exact' and float(budget) == .2:
                    ledger = OUTPUT / f'{label}-20pct-predictions.csv'
                    save_predictions(ledger, data, p, data.val)
                    np.testing.assert_array_equal(upstream.open_ledger(ledger, data), p)
                    summary['ledger_sha256'] = sha256(ledger)
                by_condition[condition] = summary
            at_locked_cutoff = rank >= plan['threshold']
            with_measured = quantities(similar, truth_mass, plan['mass_proximity'])
            derived = np.where(at_locked_cutoff[..., None], adjust(previous, with_measured, plan['step_size'], plan['max_step_fraction']), previous)
            result[label] = {'fixed_budget': by_condition,
                             'training_locked_threshold': upstream.describe(data, previous, derived, at_locked_cutoff, truth, groups, True)}
        evaluation[budget] = result
        print(budget, {label: value['fixed_budget']['exact']['metrics'] for label, value in result.items()}, flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock_path),
                'development_inputs': dev_receipt, 'development': evaluation, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
