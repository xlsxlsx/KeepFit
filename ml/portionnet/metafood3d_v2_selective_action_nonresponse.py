"""Test a fixed request budget when availability is discovered after the request."""

import numpy as np
import torch

from . import metafood3d_v2_selective_action_route as route
from .common import atomic_json, fingerprint, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    anchor, _, mass, features, choices, norms, _, contour, recipe = route.bank(data)
    lock = route.OUTPUT / 'training-lock.json'
    signed = read_json(lock)
    if (signed['dataset'] != data.fingerprint or signed['source_sha256'] != sha256(route.__file__)
            or fingerprint(signed['inputs']) != fingerprint(recipe)):
        raise ValueError('Incomplete measurement routing protocol.')
    learned_on = route.target_gains(anchor, choices, data.targets[data.train].astype(np.float64), norms)
    phase6, density, risk, grams, dev_inputs = route.prior.observed(data, recipe['prior_inputs'])
    true = data.targets[data.val].astype(np.float64)
    ratios = route.confirmed.density(data, data.train, data.val, mass)
    candidates = route.physical_outcomes(phase6, (phase6 + np.roll(phase6, -10, axis=1)) / 2., true, grams, ratios,
                                         recipe['volume_energy_weight'], recipe['mass_steps'])
    gains = route.target_gains(phase6, candidates, true, norms)
    original_score = float(100. * (np.abs(phase6 - true[:, None]) / norms).mean())
    query = route.make_features(phase6, density, risk, contour[data.val])
    budget = round(.2 * phase6.shape[0] * phase6.shape[1])
    all_available = np.ones((len(true), len(route.ACTIONS)), bool)
    obj = np.arange(len(true))[:, None]
    result = {}
    for case in ('mixed', 'without-confirmed-weighing'):
        probabilities = np.asarray(route.PROFILES[case])
        profiles = route.collection(len(true), case, 718)
        for units, costs in route.COSTS.items():
            price = np.asarray(costs)
            policy = signed['training_selection'][f'{case}/{units}/0.2']['locked']['learned_mix']
            signal, penalty, reserve = policy['config']
            forecast = route.learned(features[signal], query[signal], learned_on, penalty, reserve)
            scoring = route.make_scores(policy['method'], risk, forecast)
            allowed_types = all_available & (probabilities > 0.)
            proposals = {'no-advance-availability': route.allocate(scoring, allowed_types, price, budget),
                         'rank-by-gain-times-response-rate': route.allocate(np.where(probabilities > 0., scoring, 0.)
                                                                          * probabilities, allowed_types, price, budget)}
            records = {}
            for mode in (*proposals, 'availability-known-before-request'):
                rows = []
                for available in profiles:
                    plan = (route.allocate(scoring, available, price, budget) if mode == 'availability-known-before-request'
                            else proposals[mode])
                    paid = np.bincount(plan[plan >= 0], minlength=len(price))
                    used = np.where((plan >= 0) & available[obj, np.maximum(0, plan)], plan, -1)
                    completed = np.bincount(used[used >= 0], minlength=len(price))
                    paid_cost = int(paid @ price)
                    if paid_cost > budget:
                        raise ValueError('Unavailable requests count against the budget.')
                    result_pct = original_score - route.picked_scores(gains, used).mean((1, 2))
                    rows.append((paid, completed, paid_cost, result_pct))
                paid, completed, spent, pct = [np.stack(v) for v in zip(*rows, strict=True)]
                records[mode] = {'mean_composite_exact_pct': float(pct[:, 0].mean()),
                                 'worst_bias_average_composite_pct': float(pct.mean(0).max()),
                                 'mean_paid_requests': float(paid.sum(1).mean()), 'mean_paid_units': float(spent.mean()),
                                 'mean_completed_requests': float(completed.sum(1).mean()),
                                 'paid_requests_by_action': dict(zip(route.ACTIONS, paid.mean(0).tolist(), strict=True)),
                                 'completed_requests_by_action': dict(zip(route.ACTIONS, completed.mean(0).tolist(), strict=True))}
            name = f'{case}/{units}'
            result[name] = records
            print(name, {key: (round(row['mean_composite_exact_pct'], 4), round(row['mean_completed_requests'], 1))
                         for key, row in records.items()}, flush=True)
    atomic_json(route.OUTPUT / 'nonresponse-results.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                'trained_route_lock_sha256': sha256(lock), 'development_sources': dev_inputs, 'budget_units': budget,
                'probabilities_are_simulated': route.PROFILES, 'no_retry_after_unavailable_request': True, 'results': result,
                'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
