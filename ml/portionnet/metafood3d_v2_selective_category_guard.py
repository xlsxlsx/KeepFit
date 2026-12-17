"""Stress selective weighed portions with ambiguous or mistaken category confirmations."""

import csv
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_category_measurement as exact
from . import metafood3d_v2_selective_measurement as base
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-selective-category-guard-v1')
BUDGET = .2
WRONG_RATES = (0., .1, .25, .5, 1.)
FIT_WRONG_RATES = (0., .25, .5)
FAMILIES = {
    'nuts': ('Almond(bowl)', 'Almonds', 'Peanuts'),
    'fruit': ('Apple', 'Applesauce', 'Avocado', 'Banana', 'Blueberries', 'Blueberry(bowl)', 'Grapes', 'Guacamole', 'Kiwi', 'Mango',
              'Melons', 'Papaya', 'Peach', 'Pineapple', 'Strawberry'),
    'vegetables': ('Asparagus', 'Bell Pepper', 'Broccoli', 'Cabbage', 'Carrot', 'Cauliflower', 'Coleslaw', 'Corn(bowl)',
                   'Cucumber', 'Fried mushrooms', 'Green_Bean', 'Green_beans', 'Onion', 'Tomato', 'Tomato_slice'),
    'legumes-and-preparations': ('Beans', 'Edamame', 'Falafel', 'Tofu'),
    'potatoes': ('Baked_Potato', 'French_Fry', 'Hashbrown', 'Mashed_Potato', 'Sweet Potato'),
    'sweet-snack-or-dessert': ('Brownies', 'Cake', 'Cereal bars', 'Chocolate', 'Cinnamon_Roll', 'Cookies', 'Doughnut',
                               'Muffin', 'Nutrition bars', 'Pie'),
    'bread-breakfast': ('Bagel', 'Biscuits', 'Corn_Stick', 'Croissant', 'French_toast', 'Pancake', 'Quickbread', 'Waffle', 'Yeast_bread'),
    'dairy': ('Cottage cheese', 'Ice_cream', 'Pudding', 'Yogurt'),
    'fish-and-shellfish': ('Breaded_Fish', 'Crab', 'Crab cake', 'Lobster', 'Salmon_Grill', 'Shrimp', 'Sushi', 'Tuna_salad'),
    'poultry': ('Chicken_breast', 'Chicken_Nugget', 'Chicken_tender', 'Chicken_thighs', 'Chicken_wings', 'Whole_Chicken'),
    'meat': ('Bacon', 'Meatloaf', 'Pork_Chop', 'Pork_Rib', 'Sausages', 'Steak', 'Stew_Beef'),
    'egg': ('Egg', 'Fried_egg', 'Omelet'),
    'sandwich-and-wrap': ('Burger', 'Burrito', 'Corn dog', 'Frankfurter_Sandwich', 'Nachos',
                          'Peanut butter and jelly sandwiches', 'Quesadilla', 'Sandwich', 'Taco', 'Tortilla', 'Tortilla_Chips'),
    'prepared-grains': ('Fried_rice', 'Gyoza', 'Lasagna', 'Mac', 'Pasta_mixed_dishes', 'Pizza', 'Rice', 'Soup'),
}


def family_ids(labels):
    groups = {name: group for group, members in enumerate(FAMILIES.values()) for name in members}
    if len(groups) != sum(map(len, FAMILIES.values())):
        raise ValueError('Explicit family map has duplicate labels.')
    absent = sorted(set(labels) - set(groups))
    groups.update({name: len(FAMILIES) + i for i, name in enumerate(absent)})
    return np.array([groups[name] for name in labels]), absent


def fit_inputs(data, visual, fit, query, slots, anchor, mass_training, mass_observed):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, query).size:
        raise ValueError('Category and density estimation requires disjoint training specimens.')
    fit_mass = mass_training[np.searchsorted(data.train, fit)]
    positives = data.targets[fit].astype(np.float64)
    rho = positives / fit_mass[:, None]
    categories, membership = np.unique(data.classes[fit], return_inverse=True)
    pool = np.stack([np.median(rho[membership == j], axis=0) for j in range(len(categories))])
    if not np.isfinite(pool).all() or (pool <= 0.).any():
        raise ValueError('Observed grams and per-class densities must be positive and finite.')
    gram, cross = base.prior.common.visual_kernel(visual, fit, query)
    selected = (np.arange(len(query))[:, None] * VIEWS + slots).ravel()
    encoded = np.eye(len(categories))[membership]
    score = cross[selected] @ np.linalg.solve(gram.astype(np.float64) + .14 * np.eye(len(fit)), encoded)
    score = (12. * score).reshape(*slots.shape, len(categories))
    true_class = np.searchsorted(categories, data.classes[query])
    if (true_class >= len(categories)).any() or not np.array_equal(categories[true_class], data.classes[query]):
        raise ValueError('A held category is absent from its fit partition.')
    reported = np.broadcast_to(true_class[:, None], slots.shape)
    which = np.arange(len(categories))
    alternative = np.where(which != reported[..., None], score, -np.inf).argmax(-1)
    groups, _ = family_ids(data.labels)
    class_families = groups[categories]
    group_member = class_families[reported][..., None] == class_families
    group_alternative = np.where(group_member & (which != reported[..., None]), score, -np.inf).argmax(-1)
    group_alternative = np.where(group_member.sum(-1) > 1, group_alternative, alternative)
    other_family = np.where(~group_member, score, -np.inf).argmax(-1)
    other_group_member = class_families[other_family][..., None] == class_families
    measured_density = np.log(np.maximum(anchor, 1.) / mass_observed[:, None, None])
    difference = (measured_density[..., None, :] - np.log(pool)) / np.array([.55, .75])
    compatibility = np.minimum(np.square(difference).mean(-1), 9.)
    return {'categories': categories, 'rho': pool, 'score': score, 'compatibility': compatibility,
            'family': group_member, 'wrong-family': other_group_member, 'correct': reported, 'confusable': alternative,
            'family-neighbor': group_alternative, 'different-family-neighbor': other_family,
            'auto': score.argmax(-1), 'mass': mass_observed}


def supported_density(inputs, scenario, arm, trust=0., physical=0.):
    score, bank = inputs['score'], inputs['rho']
    if arm == 'hard':
        return bank[inputs[scenario]]
    candidate_group = inputs['wrong-family' if scenario == 'wrong-family' else 'family']
    if arm == 'family-median':
        return np.nanmedian(np.where(candidate_group[..., None], bank, np.nan), axis=-2)
    physical_score = score - physical * inputs['compatibility']
    if arm == 'family':
        physical_score = np.where(candidate_group, physical_score, -np.inf)
    if arm == 'family-guard':
        physical_score = physical_score + trust * candidate_group
    if arm == 'declared':
        physical_score = physical_score + trust * (np.arange(len(bank)) == inputs[scenario][..., None])
    weight = np.exp(physical_score - physical_score.max(-1, keepdims=True))
    weight /= weight.sum(-1, keepdims=True)
    return np.exp(weight @ np.log(bank))


def proposal(anchor, inputs, scenario, design, flags):
    arm, trust, physical, v, e = design
    rho = supported_density(inputs, scenario, arm, trust, physical)
    replacement = inputs['mass'][:, None, None] * rho
    return np.where(flags[..., None], anchor + np.array([v, e]) * (replacement - anchor), anchor)


def train_designs(data, anchor, pooled, steps):
    y = data.targets[data.train, None].astype(np.float64)
    base_error = np.abs(anchor - y)
    scale = y.mean((0, 1))
    blend = [(v, e) for v in (.25, .5) for e in (.5, .75, 1.)]
    candidates = {'exact': [('hard', 0., 0., *steps)], 'family': [('family', 0., p, v, e)
                    for p in (0., .25, .75, 1.5) for v, e in blend],
                  'family-median': [('family-median', 0., 0., v, e) for v, e in blend],
                  'family-guard': [('family-guard', trust, p, v, e)
                    for trust in (1.5, 3., 5., 7.) for p in (0., .25, .75, 1.5) for v, e in blend],
                  'declared': [('declared', trust, p, v, e)
                    for trust in (1.5, 3., 5., 7.) for p in (0., .25, .75, 1.5) for v, e in blend],
                  'visual': [('visual', 0., p, v, e)
                    for p in (0., .25, .75, 1.5) for v, e in blend]}
    record = {}
    for kind, designs in candidates.items():
        trials = []
        for config in designs:
            rates = FIT_WRONG_RATES if kind in ('exact', 'declared', 'family-guard') else (0.,)
            stress = 'wrong-family' if kind.startswith('family') else 'confusable'
            by_fold = []
            errors = np.zeros((len(rates), *anchor.shape))
            for ix, model, flags in pooled:
                correct = np.abs(proposal(anchor[ix], model, 'correct', config, flags) - y[ix])
                differing = np.abs(proposal(anchor[ix], model, stress, config, flags) - y[ix]) if len(rates) > 1 else correct
                for k, rate in enumerate(rates):
                    errors[k, ix] = (1. - rate) * correct + rate * differing - base_error[ix]
                by_fold.append(float(100 * (errors[len(rates) // 2, ix] / scale).mean()))
            changes = 100 * (errors / scale).mean(axis=(1, 2, 3))
            endpoint = errors.mean(axis=(1, 2))
            eligible = (sum(value < 0. for value in by_fold) >= 4 and (endpoint <= 1.e-10).all())
            trials.append({'parameters': list(config), 'fit_rates': list(rates), 'fit_composite_delta_pp': changes.tolist(),
                           'fit_mae_delta_ml_kcal': endpoint.tolist(), 'middle_rate_fold_delta_pp': by_fold,
                           'allowed': bool(eligible), 'maximum_delta_pp': float(changes.max())})
        eligible = [x for x in trials if x['allowed']]
        strongest = min(eligible, key=lambda r: (r['maximum_delta_pp'], np.mean(r['fit_composite_delta_pp'])), default=None)
        record[kind] = {'selected': strongest if kind != 'exact' else trials[0], 'trials': trials}
    return record


def summary(base_abs, error, truth, scale, flags):
    errors = error.reshape(-1, 2)
    truth = np.broadcast_to(truth, error.shape).reshape(-1, 2)
    mape = [float(100 * (errors[truth[:, j] > 0., j] / truth[truth[:, j] > 0., j]).mean()) for j in range(2)]
    delta = 100. * ((error - base_abs) / scale).mean((1, 2))
    rng = np.random.default_rng(7)
    boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(1)
    return {'mae_ml_kcal': errors.mean(0).tolist(), 'mape_pct': mape, 'composite_pct': float(100. * (errors / scale).mean()),
            'delta_vs_phase6_pp': float(delta.mean()), 'paired_delta_vs_phase6_ci95_pp': np.quantile(boot, [.025, .975]).tolist(),
            'selected_mae_ml_kcal': error[flags].mean(0).tolist()}


def classify(data, inputs, flags):
    categories = np.asarray(data.labels)[inputs['categories']]
    base_classes = categories[inputs['correct']]
    choices = {name: categories[inputs[name]] for name in ('auto', 'confusable', 'family-neighbor', 'different-family-neighbor')}
    counts = {}
    for key, predicted in choices.items():
        valid = flags & (predicted != base_classes)
        counts[key] = [{'correct_category': a, 'reported_category': b, 'images': int(n)} for (a, b), n in
                       zip(*np.unique(np.stack((base_classes[valid], predicted[valid]), axis=1), axis=0, return_counts=True))]
        counts[key].sort(key=lambda row: row['images'], reverse=True)
    return {'selected_rgb_top1_accuracy_pct': float(100. * (base_classes[flags] == choices['auto'][flags]).mean()),
            'selected_views_multiple_categories_in_family': int((flags & (inputs['family'].sum(-1) > 1)).sum()),
            'selected_confusions': counts}


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    anchor, slots, _, risk, measured, _, inputs = base.freeze(data)
    sources = exact.OUTPUT / 'training-lock.json'
    static = read_json(sources)
    if static['dataset'] != data.fingerprint or static['upstream'] != inputs or static['historical_test_evaluations'] != 0:
        raise ValueError('The confirmed-category benchmark must be from the exact same folds and input revisions.')
    steps = static['selection']['0.2']['confirmed-category-and-mass']['steps']
    visual, _, digest = base.prior.common.rgb_inputs(data)
    pooled = []
    for fit, held in data.folds(7):
        ix = np.searchsorted(data.train, held)
        row = fit_inputs(data, visual, fit, held, slots[ix], anchor[ix], measured, measured[ix])
        pooled.append((ix, row, base.triage.top(risk[ix], BUDGET)))
    training = train_designs(data, anchor, pooled, steps)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUT / 'training-lock.json'
    _, absent = family_ids(data.labels)
    atomic_json(lock_path, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': inputs,
                            'category_measurement_lock_sha256': sha256(sources), 'fixed_burden': BUDGET,
                            'family_groups': FAMILIES, 'singletons': absent, 'dino_sha256': digest,
                            'selection': training, 'historical_test_evaluations': 0})
    print('Training-locked choices', {name: value['selected'] for name, value in training.items()}, flush=True)
    a, _, rd, mass, proof = base.observed(data, inputs)
    if proof['dino_sha256'] != digest:
        raise ValueError('The development RGB registry differs from training.')
    flags = base.triage.top(rd, BUDGET)
    bank = fit_inputs(data, visual, data.train, data.val, np.broadcast_to(np.arange(VIEWS), a.shape[:2]), a, measured, mass)
    truth = data.targets[data.val, None].astype(np.float64)
    scale = data.targets[data.train].astype(np.float64).mean(0)
    before = np.abs(a - truth)
    unchanged = summary(before, before, truth, scale, flags)
    policies = {name: value['selected']['parameters'] for name, value in training.items() if value['selected']}
    policies['visual-top1'] = ('hard', 0., 0., *steps)
    result = {}
    direct = None
    for arm, rule in policies.items():
        if arm == 'visual-top1':
            scenarios = ('auto',)
        elif arm == 'visual':
            scenarios = ('correct',)
        elif arm.startswith('family'):
            scenarios = ('correct', 'wrong-family')
        else:
            scenarios = ('correct', 'confusable', 'family-neighbor', 'different-family-neighbor')
        predictions = {case: proposal(a, bank, case, rule, flags) for case in scenarios}
        if arm == 'exact':
            file = exact.OUTPUT / 'confirmed-category-and-mass-20pct-predictions.csv'
            signed = read_json(exact.OUTPUT / 'results.json')['rows']['0.2']['confirmed-category-and-mass']['exact']
            if sha256(file) != signed['ledger_sha256']:
                raise ValueError('The prior exact-category ledger has changed.')
            direct = base.open_ledger(file, data)
            np.testing.assert_allclose(predictions['correct'], direct, rtol=1.e-13, atol=1.e-10)
            if not np.array_equal(np.any(direct != a, axis=-1), flags):
                raise ValueError('The original and replayed prompts must target exactly the same photos.')
        ledger = OUTPUT / f'{arm}-selected-predictions.npz'
        np.savez_compressed(ledger, flags=flags, val_ids=data.val, **predictions)
        cell = {case: summary(before, np.abs(prediction - truth), truth, scale, flags) for case, prediction in predictions.items()}
        if len(scenarios) > 1:
            good = np.abs(predictions['correct'] - truth)
            for variation in scenarios[1:]:
                bad = np.abs(predictions[variation] - truth)
                cell[f'expected_mixture-{variation}'] = {f'{rate:g}': summary(before, (1 - rate) * good + rate * bad,
                                                                              truth, scale, flags) for rate in WRONG_RATES}
        result[arm] = {'scores': cell, 'parameters': rule, 'ledger_sha256': sha256(ledger)}
        print(arm, {case: row['composite_pct'] for case, row in cell.items() if 'composite_pct' in row}, flush=True)
    if direct is None:
        raise ValueError('No exact-category benchmark was replayed.')
    report = {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock_path), 'development_inputs': proof,
              'selected_views': int(flags.sum()), 'selected_specimens': int(flags.any(1).sum()), 'phase6': unchanged,
              'density_guard': result, **classify(data, bank, flags), 'historical_test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', report)


if __name__ == '__main__':
    run()
