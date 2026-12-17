"""Replay optional-input policies at a fixed budget of independent food requests."""

import numpy as np
import torch

from . import metafood3d_v2_selective_action_route as route
from .common import atomic_json, fingerprint, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    train, _, known, features, train_options, norms, _, contour, recipe = route.bank(data)
    lock = route.OUTPUT / 'training-lock.json'
    signed = read_json(lock)
    if (signed['dataset'] != data.fingerprint or signed['source_sha256'] != sha256(route.__file__)
            or fingerprint(signed['inputs']) != fingerprint(recipe)):
        raise ValueError('Episode replay requires the exact signed route selection.')
    fit_gains = route.target_gains(train, train_options, data.targets[data.train].astype(np.float64), norms)
    base, density, risk, grams, evidence = route.prior.observed(data, recipe['prior_inputs'])
    truth = data.targets[data.val].astype(np.float64)
    ratios = route.confirmed.density(data, data.train, data.val, known)
    observed = route.physical_outcomes(base, (base + np.roll(base, -10, axis=1)) / 2., truth, grams, ratios,
                                       recipe['volume_energy_weight'], recipe['mass_steps'])
    query = route.make_features(base, density, risk, contour[data.val])
    gains = route.target_gains(base, observed, truth, norms)
    baseline_loss = np.abs(base - truth[:, None]) / norms
    control = 100 * baseline_loss.mean((0, 2))
    outcomes = {}
    count = round(.2 * len(truth))
    cache = {}
    for profile in route.PROFILES:
        availability = route.collection(len(data.val), profile, 718)
        for cost_name, raw in route.COSTS.items():
            tag = f'{profile}/{cost_name}/0.2'
            cost = np.asarray(raw)
            table = {}
            for role, fit in signed['training_selection'][tag]['locked'].items():
                cfg = fit['config']
                if cfg is not None:
                    signal, penalty, reserve = cfg
                    if tuple(cfg) not in cache:
                        cache[tuple(cfg)] = route.learned(features[signal], query[signal], fit_gains, penalty, reserve)
                score = route.make_scores(fit['method'], risk, None if cfg is None else cache[tuple(cfg)])
                composite, allocations = [], []
                for available in availability:
                    for i in range(VIEWS):
                        single = route.allocate(score[:, i:i + 1], available, cost, count)
                        counts = np.bincount(single[single >= 0], minlength=len(cost))
                        if counts @ cost > count:
                            raise ValueError('Episode exceeded the declared budget.')
                        value = control[i] - route.picked_scores(gains[:, :, i:i + 1], single).mean((1, 2))
                        composite.append(value)
                        allocations.append(counts)
                measures = np.array(composite).reshape(len(availability), VIEWS, len(route.BIASES))
                costs = np.asarray(allocations)
                table[role] = {'method_frozen_on_OOF': fit['method'], 'mean_composite_pct': float(measures[..., 0].mean()),
                               'worst_bias_mean_composite_pct': float(measures.mean((0, 1)).max()),
                               'variation_across_first_angles': [float(a) for a in np.quantile(measures[..., 0].mean(0), (0., 1.))],
                               'mean_action_counts': dict(zip(route.ACTIONS, costs.mean(0).tolist(), strict=True)),
                               'mean_units_used': float((costs @ cost).mean())}
            outcomes[tag] = table
            print(tag, {k: v['mean_composite_pct'] for k, v in table.items()}, flush=True)
    atomic_json(route.OUTPUT / 'episode-results.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                'training_lock_sha256': sha256(lock), 'inputs': evidence, 'amount_per_starting_angle': len(truth),
                'total_starting_angles': VIEWS, 'fixed_budget_units_per_episode': count,
                'results': outcomes, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
