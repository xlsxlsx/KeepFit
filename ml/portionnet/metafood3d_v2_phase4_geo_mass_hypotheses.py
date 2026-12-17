"""Reconcile single-image quantities under joint measured mass-density states."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_geo_reference as incumbent
from . import metafood3d_v2_phase4_member as state
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase3_nested_readout import subfolds
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


COMMON = state.common
OUTPUT = COMMON.ROOT / 'metafood3d-v2-phase4-geo-mass-hypotheses-v1'
ARMS = ('dino-independent', 'dino-measured-joint', 'recipe-measured-joint', 'recipe-usda-joint')
STRENGTHS = (0., .125, .25, .5, .75, 1.)
CONTRAST = np.array([[1., 0., -1.], [0., 1., -1.]])


def independent_estimates(data, bank, mass, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Query specimens must not provide volume, mass, or energy labels.')
    rgb, _, outline, geometry = bank
    gram, cross = COMMON.visual_kernel(rgb, fit, held)
    for values, weight in ((outline, .4), (geometry, .3)):
        g, x = COMMON.physical_kernel(values, fit, held)
        gram += weight * g
        cross += weight * x
    actual = np.column_stack((data.targets[fit], mass[fit]))
    estimates, _ = COMMON.readout(gram, cross, np.log(actual.astype(np.float64).clip(.005)))
    return estimates.reshape(len(held), VIEWS, 3)


def fitted(data, bank, labels, fit, held):
    mass, food_codes, external_density = labels
    inner = np.full((len(fit), VIEWS, 3), np.nan)
    for i, o in subfolds(data, fit):
        inner[np.searchsorted(fit, o)] = independent_estimates(data, bank, mass, i, o)
    truth = np.log(np.column_stack((data.targets[fit], mass[fit])).astype(np.float64).clip(.005))
    error = (inner - truth[:, None]).reshape(-1, 3)
    if not np.isfinite(error).all():
        raise ValueError('Inner fold mass predictions are incomplete.')
    covariance = (error.T @ error / len(error)) + .04 * np.eye(3)
    inverse_contrasts = np.linalg.inv(CONTRAST @ covariance @ CONTRAST.T)
    latent_weight = np.linalg.solve(covariance, np.ones(3)).clip(0.)
    latent_weight /= latent_weight.sum()

    rgb, recipe, _, _ = bank
    objects = np.asarray([f'{data.classes[i]}:{food_codes[i]}' for i in fit])
    _, classes, _ = state.one_hot(data.classes[fit])
    _, states, support = state.one_hot(objects)
    distributions, _ = state.food_state_posteriors(rgb, recipe, fit, held, support, classes, states)
    morph = truth[:, 2] - truth[:, 0]
    nutrients = truth[:, 1] - truth[:, 2]
    fallback = np.where(np.isfinite(external_density[fit]), np.log(external_density[fit].clip(.005)), nutrients)
    quantity = independent_estimates(data, bank, mass, fit, held)
    return quantity, {'dino': distributions['dino'][2], 'recipe': distributions['irclip'][2]}, (
        morph, nutrients, fallback, latent_weight, inverse_contrasts)


def proposal(anchor, predicted_mass, posterior, support):
    morph, measured, usda, mass_weight, prec = support
    observed = np.log(anchor.clip(.005)).reshape(-1, 2)
    logmass = predicted_mass.ravel()
    candidates = {}
    for mode, belief, comp in (('dino-independent', posterior['dino'], measured),
                               ('dino-measured-joint', posterior['dino'], measured),
                               ('recipe-measured-joint', posterior['recipe'], measured),
                               ('recipe-usda-joint', posterior['recipe'], usda)):
        if mode == 'dino-independent':
            independent = np.column_stack((logmass - state.weighted_median(belief, morph),
                                            logmass + state.weighted_median(belief, comp)))
            candidates[mode] = independent
            continue

        # Every state asserts a jointly measured volume density and energy per gram.
        # Two predictions plus the independent mass readout imply three noisy log masses.
        from_volume = observed[:, :1] + morph
        from_energy = observed[:, 1:] - comp
        v_error, e_error = (part - logmass[:, None] for part in (from_volume, from_energy))
        quadratic = prec[0, 0] * v_error ** 2 + 2. * prec[0, 1] * v_error * e_error + prec[1, 1] * e_error ** 2
        confidence = np.exp(-.50 * (quadratic - quadratic.min(1, keepdims=True))) * belief
        confidence = confidence / confidence.sum(1, keepdims=True).clip(1.e-15)
        compatible = (mass_weight[0] * from_volume + mass_weight[1] * from_energy + mass_weight[2] * logmass[:, None])
        endpoints = (compatible - morph, compatible + comp)
        pred = []
        for outcome in endpoints:
            order = outcome.argsort(1)
            w = np.take_along_axis(confidence, order, axis=1)
            slots = (w.cumsum(1) < .50).sum(1).clip(0, w.shape[1] - 1)
            pred.append(outcome[np.arange(len(outcome)), order[np.arange(len(outcome)), slots]])
        candidates[mode] = np.column_stack(pred)
    return {name: (value - observed).clip(-.5, .5).reshape(anchor.shape) for name, value in candidates.items()}


def select(data, references, differences):
    truth = data.targets[data.train, None]
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    choices, trials = [], []
    for end in (0, 1):
        options = []
        for arm in ARMS:
            for strength in STRENGTHS:
                check = {}
                for name, anchor in references.items():
                    if name == 'exact-energy' and end == 0:
                        continue
                    base = anchor[..., end]
                    change = differences[name][arm][..., end]
                    estimate = base * np.exp(strength * change)
                    delta = (np.abs(estimate - truth[..., end]) - np.abs(base - truth[..., end])).mean(1)
                    batch = [float(delta[part].mean()) for part in folds]
                    check[name] = {'mae_change': float(delta.mean()), 'fold_wins': sum(x < 0. for x in batch), 'folds': batch}
                options.append({'arm': arm, 'strength': strength, 'evidence': check,
                                'eligible': not strength or all(v['mae_change'] < 0. and v['fold_wins'] >= 4 for v in check.values()),
                                'worst': max(v['mae_change'] for v in check.values())})
        choices.append(min((r for r in options if r['eligible']), key=lambda r: r['worst']))
        trials.append(options)
    return choices, trials


def run(stage, output):
    data = Development.load(COMMON.PREPARED)
    rgb, outline, rgb_hash = COMMON.rgb_inputs(data)
    recipe, recipe_record = state.irclip.verify_features(data, state.irclip.IR_FEATURES, 768,
                                                        ['recipe_crop', 'recipe_full', 'recipe_parts'])
    geom, record = COMMON.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = rgb, recipe, outline, geom
    mass = state.training_mass(data)
    records, category = state.usda.survey_foods()
    codes, _, density, _, _ = state.usda.matched_anchors(data, mass, records, category)
    padded_codes = np.full(len(data.objects), '', dtype=codes.dtype)
    padded_codes[data.train] = codes
    padded_density = np.full(len(data.objects), np.nan)
    padded_density[data.train] = density
    labels = mass, padded_codes, padded_density
    strong, slots, energy = incumbent.updated_reference(data)
    exact = strong[np.arange(len(slots))[:, None], slots].copy()
    exact[..., 1] = energy
    path, lock, archive = (output / filename for filename in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    plan = {'dataset': data.fingerprint, 'seed': 7, 'source_sha256': sha256(__file__), 'rgb_sha256': rgb_hash,
            'irclip_sha256': recipe_record['sha256'], 'moge_sha256': record['features_sha256'],
            'usda_sha256': sha256(state.usda.USDA), 'reference_sha256': sha256(incumbent.ANCHOR),
            'workbook_sha256': read_json(data.root / 'dataset.json')['audit']['workbook_sha256'],
            'images_per_prediction': 1, 'test_evaluations': 0}
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(path, plan)
        references = {'matched': np.full_like(strong, np.nan), 'strong': strong, 'exact-energy': exact}
        panels = {name: {arm: np.full_like(value, np.nan) for arm in ARMS} for name, value in references.items()}
        for n, (fit, held) in enumerate(data.folds(7), 1):
            rows = np.searchsorted(data.train, held)
            known = np.arange(len(rows))[:, None], slots[rows]
            quantities, prior, hypotheses = fitted(data, bank, labels, fit, held)
            references['matched'][rows] = np.exp(quantities[..., :2].clip(-5., 9.3))
            for name, anchor in references.items():
                m = quantities[..., 2]
                p = prior
                if name == 'exact-energy':
                    m = m[known]
                    p = {key: value.reshape(len(rows), VIEWS, -1)[known].reshape(m.size, -1) for key, value in prior.items()}
                for arm, shift in proposal(anchor[rows], m, p, hypotheses).items():
                    panels[name][arm][rows] = shift
            print(f'Joint mass hypotheses fold {n}/5.', flush=True)
        if not all(np.isfinite(x).all() for p in panels.values() for x in p.values()):
            raise ValueError('Held original RGB forecasts are incomplete.')
        choices, trials = select(data, references, panels)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], slots=slots,
                            **{f'{ref}-{name}': data for ref, block in panels.items() for name, data in block.items()})
        atomic_json(lock, {'plan_sha256': sha256(path), 'archive_sha256': sha256(archive), 'choices': choices,
                           'trials': trials, 'development_evaluations': 0, 'test_evaluations': 0})
        print([(x['arm'], x['strength']) for x in choices], flush=True)
        return
    signed = read_json(lock)
    if read_json(path) != plan or signed['plan_sha256'] != sha256(path) or signed['archive_sha256'] != sha256(archive):
        raise ValueError('Experiment plan no longer matches the training lock.')
    if not any(x['strength'] for x in signed['choices']):
        print('No nonzero strength passed the grouped training gate. Development skipped.', flush=True)
        return
    result_file = output / 'results.json'
    if result_file.exists():
        raise FileExistsError(result_file)
    quantities, priors, hypotheses = fitted(data, bank, labels, data.train, data.val)
    anchor = open_ledger(incumbent.ANCHOR, data)
    options = proposal(anchor, quantities[..., 2], priors, hypotheses)
    result = anchor.copy()
    for j, selected in enumerate(signed['choices']):
        if selected['strength']:
            result[..., j] *= np.exp(selected['strength'] * options[selected['arm']][..., j])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    final = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, result, data.val),
             'paired': paired(data, anchor, result), 'ledger_sha256': sha256(ledger),
             'training_lock_sha256': sha256(lock), 'images_per_prediction': 1, 'test_evaluations': 0}
    atomic_json(result_file, final)
    print(f"Locked development composite {final['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=Path, default=OUTPUT)
    args = p.parse_args()
    run(args.stage, args.output)
