"""Transport held-out gram errors jointly with continuous nutrient concentrations."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from . import metafood3d_v2_composition_mixture as mix
from . import metafood3d_v2_phase4_member as state
from .common import atomic_json, sha256


OUTPUT = Path('research/portionnet/portionnet-composition-portion-posterior-v1')
METHODS = ('point-density', 'matched-gram-error', 'shuffled-gram-error', 'direct-energy')
READOUTS = ('chemical-distribution', 'visual-only')
STRENGTHS = (.125, .25, .5, 1.)
POLICIES = ('all', 'protect-large-decreases', 'up', 'down')


def simplex(a):
    order = np.sort(a, axis=1)[:, ::-1]
    adjust = (order.cumsum(1) - 1.) / np.arange(1, a.shape[1] + 1)
    idx = (order > adjust).sum(1) - 1
    return np.maximum(a - adjust[np.arange(len(a)), idx, None], 0.)


def chemical_probabilities(training, representer):
    centers = KMeans(n_clusters=24, n_init=6, random_state=17).fit(training).cluster_centers_
    kernel = lambda a, b: np.exp(-cdist(a, b, 'sqeuclidean') / 2.)
    dictionary = kernel(training, centers)
    target = dictionary.mean(0) + representer @ (dictionary - dictionary.mean(0))
    gram = kernel(centers, centers) + .07 * np.eye(len(centers))
    rate = 1. / np.linalg.eigvalsh(gram)[-1]
    estimate = np.full_like(target, 1. / len(centers))
    for _ in range(40):
        estimate = simplex(estimate - rate * (estimate @ gram - target))
    smoother = np.exp(-cdist(centers, training, 'sqeuclidean') / .65)
    smoother /= smoother.sum(1, keepdims=True).clip(1.e-15)
    weights = estimate @ smoother
    np.testing.assert_allclose(weights.sum(1), 1., atol=1.e-8)
    return weights


def forecast(data, fit, held, fslots, hslots, fit_anchor, query, bank, mass, chem):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Each supervised fitting specimen must be disjoint from the held photographs.')
    rgb, recipe, shape = bank
    f = np.searchsorted(data.train, fit)
    ingredients = chem[f]
    ingredients = (ingredients - ingredients.mean(0)) / ingredients.std(0).clip(.10)
    density = (data.targets[fit, 1] / mass[f]).clip(.01)
    groups = (np.arange(len(held))[:, None] * mix.VIEWS + hslots).ravel()
    g, q = [np.mean(parts, axis=0).astype(np.float64) for parts in
            zip(*(mix.common.visual_kernel(encoder, fit, held) for encoder in (rgb, recipe)), strict=True)]
    q = q[groups]
    representer = np.linalg.solve(g + .22 * np.eye(len(fit)), q.T).T
    prob = chemical_probabilities(ingredients, representer)
    visual = np.exp(8. * (q - q.max(1, keepdims=True)))
    visual /= visual.sum(1, keepdims=True)
    fit_cues = mix.design(fit_anchor, shape[fit[:, None], fslots])
    query_cues = mix.design(query, shape[held[:, None], hslots])
    center, spread = fit_cues.mean((0, 1)), fit_cues.std((0, 1)).clip(.1)
    x = ((fit_cues - center) / spread).clip(-4., 4.).mean(1)
    z = ((query_cues - center) / spread).clip(-4., 4.).reshape(-1, x.shape[1])
    kernel = lambda a, b: np.exp(-cdist(a, b, 'sqeuclidean') / (2. * x.shape[1]))
    # One training row per physical portion allows exact leave-one-specimen-out errors.
    logmass = np.log(mass[f])
    fitted = np.log(fit_anchor.clip(.01)).mean(1)
    observed = np.log(query.reshape(-1, 2).clip(.01))
    energies = np.log(data.targets[fit, 1].clip(.01))
    target = np.column_stack((logmass-fitted[:, 0], energies-fitted[:, 1]))
    estim, residual = state.mass_and_bias(g + .60 * kernel(x, x), q + .60 * kernel(z, x), target)
    grams = observed[:, 0] + estim[:, 0]
    direct = observed[:, 1] + estim[:, 1]
    per_view_shape = query.shape[:2]
    outputs, ingredients_out = {}, {}
    for name, weights in zip(READOUTS, (prob, visual), strict=True):
        median_density = mix.weighted_median(np.log(density), weights)
        random_error = np.random.default_rng(77).permutation(residual[:, 0])
        joined = mix.weighted_median(np.log(density) + residual[:, 0], weights)
        unmatched = mix.weighted_median(np.log(density) + random_error, weights)
        for key, candidate in zip(METHODS, (grams + median_density, grams + joined, grams + unmatched, direct), strict=True):
            outputs[name, key] = np.exp(candidate.clip(-4., 8.5)).reshape(per_view_shape)
        ingredients_out[name] = np.exp(median_density).reshape(per_view_shape)
    return outputs, np.exp(grams.clip(-4., 8.5)).reshape(per_view_shape), ingredients_out


def edit(base, alternative, strength, policy, high):
    direction = {'up': 'raise', 'down': 'lower'}.get(policy, 'both')
    result = mix.apply(base, alternative, strength, direction)
    if policy == 'protect-large-decreases':
        result = np.where(base >= high, np.maximum(base, result), result)
    return result


def run():
    torch.set_num_threads(2)
    data = mix.Development.load(mix.PREPARED)
    initial, slots, src, _, rule, veto, proof = mix.joint.sources(data)
    y = data.targets[data.train].astype(np.float64)
    folds, parent, nested = mix.joint.nested_bases(data, initial, src, y, rule, veto)
    rgb, shape, dino_hash = mix.common.rgb_inputs(data)
    recipe, info = mix.irclip.verify_features(data, mix.irclip.IR_FEATURES, 768, ['recipe_crop', 'recipe_full', 'recipe_parts'])
    mass, chem, work_hash = mix.mixture_data(data)
    bank = rgb, recipe, shape
    oof = {k: np.full(slots.shape, np.nan) for k in product(READOUTS, METHODS)}
    mass_est = np.full(slots.shape, np.nan)
    densities = {k: np.full(slots.shape, np.nan) for k in READOUTS}
    cut = np.full((len(parent), 1), np.nan)
    masks = {k: np.zeros(len(parent), bool) for k in mix.joint.stack.bins(data, data.train, data.train, 1)}
    for (f, h), prev in zip(folds, nested, strict=True):
        candidates, grams, d = forecast(data, data.train[f], data.train[h], slots[f], slots[h], prev[f], parent[h], bank, mass, chem)
        mass_est[h] = grams
        cut[h] = np.quantile(prev[f, :, 1], .75)
        for k, p in candidates.items():
            oof[k][h] = p
        for k, den in d.items():
            densities[k][h] = den
        for k, flag in mix.joint.stack.bins(data, data.train[f], data.train[h], 1).items():
            masks[k][h] = flag
    if not all(np.isfinite(a).all() for a in (mass_est, cut, *densities.values(), *oof.values())):
        raise ValueError('OOF account incomplete.')
    base = parent[..., 1]
    actual = y[:, 1:2]
    composition = densities['chemical-distribution']
    grams_true = mass[:, None]
    density_true = actual / grams_true
    account = {k: float(np.abs(a-actual).mean()) for k, a in
               (('incumbent', base), ('infer-both', mass_est*composition), ('supply-grams', grams_true*composition),
                ('supply-kcal-per-gram', mass_est*density_true))}
    account['density_predicted_mae_kcal_per_gram'] = float(np.abs(composition - density_true).mean())
    account['mass_predicted_mae_g'] = float(np.abs(mass_est - grams_true).mean())
    grid = []
    for method, weight, policy in product(METHODS[:2], STRENGTHS, POLICIES):
        new = edit(base, oof['chemical-distribution', method], weight, policy, cut)
        d = np.abs(new-actual) - np.abs(base-actual)
        per_fold = [float(d[h].mean()) for _, h in folds]
        group = mix.joint.stack.quantify(new, base, actual, masks)
        comparisons = {}
        for name, key in (('visual-only', ('visual-only', method)), ('direct', ('chemical-distribution','direct-energy')),
                          ('shuffled-error', ('chemical-distribution','shuffled-gram-error'))):
            alternative = edit(base, oof[key], weight, policy, cut)
            comparisons[name] = float((abs(new-actual)-abs(alternative-actual)).mean())
        qualifies = max(group[k] for k in ('overall', 'mape_pp', *masks)) <= 0 and sum(v < 0 for v in per_fold) >= 4
        qualifies &= comparisons['visual-only'] < 0 and comparisons['direct'] < 0
        if method == 'matched-gram-error':
            qualifies &= comparisons['shuffled-error'] < 0
        grid.append({'config': [method, weight, policy], 'eligible': bool(qualifies), 'folds': per_fold,
                     'versus_controls_kcal': comparisons, 'strata': group})
    grid.sort(key=lambda r: r['strata']['overall'])
    selected = {'protected': next((r for r in grid if r['eligible']), None), 'best-training': grid[0]}
    OUTPUT.mkdir(exist_ok=True, parents=True)
    archive = OUTPUT / 'training-oof.npz'
    np.savez_compressed(archive, ids=data.train, slots=slots, parent=parent, thresholds=cut, grams=mass_est,
                        **{'__'.join(k): v for k, v in oof.items()})
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__),
                'mixture_helpers_sha256': sha256(mix.__file__), 'workbook_sha256': work_hash, 'inputs': proof,
                'dino_sha256': dino_hash, 'irclip_sha256': info['sha256'], 'oof_sha256': sha256(archive),
                'oof_diagnosis': account, 'selected': selected, 'trials': grid, 'historical_test_evaluations': 0})
    reference = mix.joint.stack.open_ledger(mix.joint.tail.OUTPUT / 'locked-predictions.csv', data)
    vslots = np.broadcast_to(np.arange(mix.VIEWS), reference.shape[:2])
    candidates, _, _ = forecast(data, data.train, data.val, slots, vslots, parent, reference, bank, mass, chem)
    high = np.quantile(parent[..., 1], .75)
    results = {}
    for label, winner in selected.items():
        response = reference.copy()
        if winner:
            method, weight, policy = winner['config']
            response[..., 1] = edit(reference[..., 1], candidates['chemical-distribution', method], weight, policy, high)
        output = OUTPUT / f'{label}-predictions.csv'
        mix.save_predictions(output, data, response, data.val)
        np.testing.assert_array_equal(mix.joint.stack.open_ledger(output, data), response)
        np.testing.assert_array_equal(reference[..., 0], response[..., 0])
        results[label] = {'metrics': mix.metrics(data, response, data.val), 'paired': mix.joint.stack.paired(data, reference, response),
                         'ledger_sha256': sha256(output), 'strata': mix.joint.stack.quantify(
                             response[..., 1], reference[..., 1], data.targets[data.val, 1:2],
                             mix.joint.stack.bins(data, data.train, data.val, 1))}
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'selection_sha256': sha256(lock), 'outcomes': results,
                'baseline': mix.metrics(data, reference, data.val), 'historical_test_evaluations': 0})
    print(account, selected, results, flush=True)


if __name__ == '__main__':
    run()
