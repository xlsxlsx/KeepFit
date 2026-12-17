"""Compare optional measurements and second angles under a common response budget."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_category_measurement as confirmed
from . import metafood3d_v2_selective_measurement as prior
from . import metafood3d_v2_selective_view_next as second
from . import metafood3d_v2_selective_volume_bounds as bounds
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, save_predictions


OUTPUT = Path('research/portionnet/portionnet-selective-action-route-v1')
ACTIONS = ('second-angle', 'rough-volume', 'confirmed-class-and-mass')
METHODS = {'risk-angle': (0,), 'risk-volume': (1,), 'risk-mass': (2,), 'simple-mass-first': (0, 1, 2),
           'gain-angle': (0,), 'gain-volume': (1,), 'gain-mass': (2,), 'gain-mix': (0, 1, 2),
           'conservative-mix': (0, 1, 2)}
BIASES = {'exact': (0., 0.), 'volume-low': (-.2, 0.), 'volume-high': (.2, 0.), 'mass-low': (0., -.1),
          'mass-high': (0., .1), 'both-low': (-.2, -.1), 'both-high': (.2, .1)}
COSTS = {'one-each': (1, 1, 1), 'view-cheaper': (1, 2, 3)}
BUDGETS = (.1, .2, .3)
PROFILES = {'all': (1., 1., 1.), 'mixed': (.75, .55, .40), 'without-confirmed-weighing': (1., .55, 0.)}
AVAILABILITY_REPLICATES = 12


def physical_outcomes(anchor, other_angle, truth, weights, ratios, energy_weight, steps):
    active = np.ones(anchor.shape[:2], bool)
    outcomes = []
    for volume_bias, mass_bias in BIASES.values():
        volume = truth[:, 0] * (1. + volume_bias)
        mass = weights * (1. + mass_bias)
        outcomes.append(np.stack((other_angle,
                                  bounds.adjusted(anchor, volume, active, .20, energy_weight, 'interval'),
                                  confirmed.after(anchor, ratios, mass, 'confirmed-category-and-mass', steps)), axis=2))
    return np.stack(outcomes)


def bank(data):
    anchor, slots, density, risk, grams, _, evidence = prior.freeze(data)
    pair_anchor, pair_options, _, contour, view_info = second.load(data)
    np.testing.assert_allclose(anchor, pair_anchor, rtol=2.e-7, atol=3.e-5)
    approx_second = 2. * pair_options[..., second.CORE, :] - pair_anchor
    training_pair = (anchor + approx_second) / 2.
    category_lock = confirmed.OUTPUT / 'training-lock.json'
    bounds_lock = bounds.OUTPUT / 'training-lock.json'
    info_cat, info_vol = read_json(category_lock), read_json(bounds_lock)
    if (info_cat['upstream'] != evidence or info_vol['inputs'] != evidence
            or info_cat['dataset'] != data.fingerprint or info_vol['dataset'] != data.fingerprint):
        raise ValueError('The available measurement heads require the same original training split.')
    energy_weight = info_vol['train_only_selection']['0.2']['selected']['energy_part']
    steps = info_cat['selection']['0.2']['confirmed-category-and-mass']['steps']
    norms = data.targets[data.train].mean(0, dtype=np.float64)
    folds, _, _ = prior.fold_locations(data)
    held_ratios = np.full((len(data.train), 3), np.nan)
    for k, h in folds:
        held_ratios[h] = confirmed.density(data, data.train[k], data.train[h], grams)
    features = make_features(anchor, density, risk, contour[data.train[:, None], slots])
    training = physical_outcomes(anchor, training_pair, data.targets[data.train].astype(np.float64), grams, held_ratios,
                                 energy_weight, steps)
    recipe = {'prior_inputs': evidence, 'angle_inputs': view_info, 'category_lock_sha256': sha256(category_lock),
              'bounds_lock_sha256': sha256(bounds_lock), 'volume_energy_weight': energy_weight, 'mass_steps': steps}
    return anchor, risk, grams, features, training, norms, folds, contour, recipe


def make_features(anchor, density, risk, contour):
    standard = prior.feature_blocks(anchor, density, risk)
    return {'amount': standard['amount'], 'full': np.concatenate((standard['amount-density-and-risk'], contour), -1)}


def target_gains(anchor, candidates, truth, norms):
    error = np.abs(anchor - truth[:, None]) / norms
    alt = np.abs(candidates - truth[None, :, None, None]) / norms
    return 100. * (error[None, :, :, None] - alt).mean(-1)


def learned(fit, query, target, penalty, conservatism):
    expected = target.mean(0)
    downside = target.min(0)
    utility = (1. - conservatism) * expected + conservatism * downside
    cap = np.quantile(np.abs(utility), .97, axis=(0, 1))
    return second.regression(fit, np.clip(utility, -cap, cap), query, penalty)


def fill_risks(features, gains, folds):
    forecast = {(label, ridge, reserve): np.full(gains.shape[1:], np.nan) for label in features
                for ridge in (.12, .45) for reserve in (0., .35)}
    for (label, ridge, reserve), scores in forecast.items():
        view = features[label]
        for fit, held in folds:
            scores[held] = learned(view[fit], view[held], gains[:, fit], ridge, reserve)
    if not all(np.isfinite(x).all() for x in forecast.values()):
        raise ValueError('All action benefits must be predicted out-of-fold.')
    return forecast


def collection(size, profile, seed):
    rates = np.asarray(PROFILES[profile])
    if profile == 'all':
        return [np.ones((size, len(ACTIONS)), bool)]
    generator = np.random.default_rng(seed)
    return [generator.random((size, len(ACTIONS))) < rates for _ in range(AVAILABILITY_REPLICATES)]


def allocate(score, allow, costs, budget):
    """Spend a fixed integer budget with at most one action per first image."""
    block = np.broadcast_to(allow[:, None], score.shape)
    valid = block & np.isfinite(score) & (score > 0.)
    priority = np.where(valid, score / costs, -np.inf)
    n = np.prod(score.shape[:-1])
    allocation = np.full(n, -1, dtype=int)
    spent = 0
    for flat in np.argsort(-priority.ravel(), kind='stable'):
        i, j = divmod(int(flat), len(ACTIONS))
        if spent >= budget or not np.isfinite(priority.ravel()[flat]):
            break
        if allocation[i] >= 0 or spent + costs[j] > budget:
            continue
        allocation[i] = j
        spent += costs[j]
    return allocation.reshape(score.shape[:2])


def make_scores(method, risk, prediction):
    chosen = METHODS[method]
    if method == 'simple-mass-first':
        # Rank by first-image risk, then choose the most direct available measurement.
        normalized = risk - risk.min() + 1.e-3
        return normalized[..., None] * np.array([1., 1.7, 2.5])
    if method.startswith('risk-'):
        values = np.repeat((risk - risk.min() + 1.e-3)[..., None], len(ACTIONS), axis=-1)
    else:
        values = prediction.copy()
    mask = np.ones(len(ACTIONS), bool)
    mask[list(chosen)] = False
    values[..., mask] = -np.inf
    return values


def picked_scores(gains, route):
    a, b = np.indices(route.shape)
    return gains[:, a, b, np.maximum(route, 0)] * (route >= 0)[None]


def training_selection(data, risks, features, gains, folds):
    predictions = fill_risks(features, gains, folds)
    variants = [(tag, None) for tag in METHODS if tag.startswith('risk-') or tag == 'simple-mass-first']
    for name in ('gain-angle', 'gain-volume', 'gain-mass', 'gain-mix', 'conservative-mix'):
        variants.extend((name, config) for config in predictions if (config[2] == .35) == (name == 'conservative-mix'))
    fold_sets = [h for _, h in folds]
    tables = {}
    for profile in PROFILES:
        masks = collection(len(data.train), profile, 571)
        # Limit the model search to three independently generated mixed availability panels.
        masks = masks[:3]
        for cost_name, arr in COSTS.items():
            cost = np.array(arr)
            for budget in BUDGETS:
                trials = []
                for name, config in variants:
                    score = make_scores(name, risks, None if config is None else predictions[config])
                    areas = []
                    for available in masks:
                        areas.append([picked_scores(gains[:, h], allocate(score[h], available[h], cost, round(budget * score[h].shape[0] * score[h].shape[1])))
                                      .mean((1, 2)) for h in fold_sets])
                    values = np.asarray(areas).mean(0)
                    average = float(values.mean())
                    trials.append({'method': name, 'config': config, 'average_gain_pp': average,
                                   'worst_bias_gain_pp': float(values.mean(0).min()),
                                   'fold_wins': int((values.mean(1) > 0).sum())})
                trials.sort(key=lambda t: (min(t['fold_wins'], 4), t['average_gain_pp']), reverse=True)
                strongest = next(x for x in trials if len(METHODS[x['method']]) == 1)
                learned_mix = next(x for x in trials if x['method'] in ('gain-mix', 'conservative-mix'))
                simple = next(x for x in trials if x['method'] == 'simple-mass-first')
                arms = {'selected': trials[0], 'best_fixed_action': strongest, 'learned_mix': learned_mix, 'simple_mixed': simple}
                tables[f'{profile}/{cost_name}/{budget:g}'] = {'locked': arms, 'training_trials': trials}
    return tables


def applied(anchor, options, route):
    a, b = np.indices(route.shape)
    return np.where((route >= 0)[..., None], options[a, b, route.clip(0)], anchor)


def judge(data, policy, anchor, choices, costs, budget, profile, truth, norms, masks, info, plans):
    upper, within = second.ranges(data, data.train, data.val)
    large = truth >= np.quantile(data.targets[data.train], .75, axis=0)
    partitions = {'above-class-max': upper, 'within-class-range': within, 'highest-quartile': large}
    result = []
    for allow in masks:
        route = allocate(policy, allow, costs, round(budget * anchor.shape[0] * anchor.shape[1]))
        estimates = np.stack([applied(anchor, condition, route) for condition in choices])
        error = np.abs(estimates - truth[None, :, None])
        n = np.bincount(route[route >= 0], minlength=len(ACTIONS))
        composite = 100 * (error / norms).mean((1, 2, 3))
        mape = [100 * (error[..., i][:, truth[:, i] > 0] / truth[truth[:, i] > 0, i][None, :, None]).mean((1, 2))
                for i in (0, 1)]
        by_group = {label: np.stack([error[..., i][:, mask[:, i]].mean((1, 2)) for i in (0, 1)], -1)
                    for label, mask in partitions.items()}
        result.append({'mae': error.mean((1, 2)), 'composite': composite, 'actions': n, 'cost': n @ costs,
                       'mape': np.stack(mape, -1), 'groups': by_group, 'specimen_loss_pp': 100 * (error[0] / norms).mean((1, 2)),
                       'first': estimates[0], 'route': route})
    mae, composite, acted, spent = [np.stack([x[field] for x in result]) for field in ('mae', 'composite', 'actions', 'cost')]
    row = {'mean_requested_views': float(acted.sum(1).mean()), 'mean_action_counts': dict(zip(ACTIONS, acted.mean(0).tolist(), strict=True)),
           'mean_units_spent': float(spent.mean()), 'mean_exact_composite_pct': float(composite[:, 0].mean()),
           'mean_composite_across_biases_pct': float(composite.mean()), 'worst_bias_mean_composite_pct': float(composite.mean(0).max()),
           'scenarios': {name: {'mean_mae_ml_kcal': mae[:, i].mean(0).tolist(), 'mean_composite_pct': float(composite[:, i].mean()),
                        'mean_mape_pct': np.mean([r['mape'][i] for r in result], axis=0).tolist(),
                        'group_mae_ml_kcal': {tag: np.mean([r['groups'][tag][i] for r in result], axis=0).tolist() for tag in partitions}}
                         for i, name in enumerate(BIASES)}}
    if profile == 'all' and budget == .2:
        first = result[0]['first']
        selected = result[0]['route'] >= 0
        np.testing.assert_array_equal(first[~selected], anchor[~selected])
        file = OUTPUT / f'{info}-{plans}-20pct.csv'
        save_predictions(file, data, first, data.val)
        np.testing.assert_array_equal(prior.open_ledger(file, data), first)
        row['exact_ledger_sha256'] = sha256(file)
        row['paired_vs_phase6'] = prior.paired(data, anchor, first)
    return row, result


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    anchor, risks, known, features, train_options, norms, folds, contour, recipe = bank(data)
    truth = data.targets[data.train].astype(np.float64)
    gains = target_gains(anchor, train_options, truth, norms)
    choices = training_selection(data, risks, features, gains, folds)
    lock = OUTPUT / 'training-lock.json'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': recipe, 'cost_units': COSTS,
                       'availability_probabilities': PROFILES, 'training_selection': choices, 'historical_test_evaluations': 0})
    baseline, density, risk_dev, observed_mass, dev_receipt = prior.observed(data, recipe['prior_inputs'])
    ratios = confirmed.density(data, data.train, data.val, known)
    y = data.targets[data.val].astype(np.float64)
    options = physical_outcomes(baseline, (baseline + np.roll(baseline, -10, axis=1)) / 2., y, observed_mass,
                                ratios, recipe['volume_energy_weight'], recipe['mass_steps'])
    query = make_features(baseline, density, risk_dev, contour[data.val])
    results = {}
    cached = {}
    for label, specs in choices.items():
        profile, cost_name, limit = label.split('/')
        budget = float(limit)
        costs = np.array(COSTS[cost_name])
        endpoints = collection(len(data.val), profile, 718)
        rows, forecasts = {}, {}
        for key, rule in specs['locked'].items():
            config = rule['config']
            if config is not None:
                group, penalty, reserve = config
                if config not in cached:
                    cached[config] = learned(features[group], query[group], gains, penalty, reserve)
            policy = make_scores(rule['method'], risk_dev, None if config is None else cached[config])
            rows[key], forecasts[key] = judge(data, policy, baseline, options, costs, budget, profile, y, norms, endpoints, cost_name, key)
            rows[key]['training_rule'] = rule
        if budget == .2:
            paired_loss = np.mean([mx['specimen_loss_pp'] - fx['specimen_loss_pp'] for mx, fx in
                                   zip(forecasts['learned_mix'], forecasts['best_fixed_action'], strict=True)], axis=0)
            indices = np.random.default_rng(7).integers(0, len(paired_loss), (10000, len(paired_loss)))
            rows['mix_minus_fixed_paired'] = {'composite_percentage_points': {'change': float(paired_loss.mean()),
                            'ci95': np.quantile(paired_loss[indices].mean(1), (.025, .975)).tolist()},
                            'availability_draws': len(endpoints)}
        results[label] = rows
        print(label, {key: (round(row['mean_exact_composite_pct'], 4), round(row['mean_units_spent'], 1))
                      for key, row in rows.items() if 'mean_exact_composite_pct' in row}, flush=True)
    atomic_json(OUTPUT / 'results.json', {'lock_sha256': sha256(lock), 'development_source': dev_receipt, 'dataset': data.fingerprint,
                'scenarios': results, 'historical_test_evaluations': 0, 'mixed_availability_replicates': AVAILABILITY_REPLICATES,
                'source_of_extra_inputs': 'Second original render or simulated optional reading/category based on same specimen labels.'})


if __name__ == '__main__':
    run()
