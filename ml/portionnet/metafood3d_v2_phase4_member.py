"""Cross-fit a visual food-state posterior and its measured physical quantities."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase3_view_kernel as ref
from . import metafood3d_v2_seed7_depthpro_compare as bank_io
from . import metafood3d_v2_seed7_irclip_compare as irclip
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_usda_portions as usda
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-member-v1'
BASE = 'direct-dino'
ARMS = ('class-residual', 'food-state-residual', 'dino-state-energy', 'irclip-state-energy',
        'irclip-state-usda-energy', 'irclip-state-shift', 'irclip-state-usda-shift',
        'pooled-state-energy', 'pooled-state-usda-energy')
STRENGTHS = (0., .125, .25, .5, .75, 1.)


def posterior(scores, supported, temperature):
    logits = np.where(supported, temperature * scores, -np.inf)
    strength = np.exp(logits - logits.max(axis=1, keepdims=True))
    return strength / strength.sum(axis=1, keepdims=True)


def weighted_median(weight, values):
    order = np.argsort(values)
    idx = (np.cumsum(weight[:, order], axis=1) < .5).sum(1).clip(0, len(order) - 1)
    return values[order[idx]]


def mass_and_bias(kernel, query, labels):
    # Penalized fit with an unpenalized intercept. The centered inverse supplies
    # analytic fit-only LOO errors, leaving a complete training specimen out.
    system = kernel.astype(np.float64) + common.PENALTY * np.eye(len(kernel))
    inverse = np.linalg.solve(system, np.eye(len(system)))
    ones = inverse.sum(1)
    totals = np.outer(ones, ones) / ones.sum()
    adjusted = inverse - totals
    intercept = ones @ labels / ones.sum()
    coefficient = adjusted @ labels
    return query @ coefficient + intercept, coefficient / np.diag(adjusted)[:, None]


def one_hot(values):
    categories, pos, counts = np.unique(values, return_inverse=True, return_counts=True)
    return categories, np.eye(len(categories), dtype=np.float64)[pos], counts


def food_state_posteriors(rgb, recipe, fit, held, support, class_membership, state_membership):
    class_at_state = (state_membership.T @ class_membership).argmax(1)
    rows = np.arange(len(state_membership))
    source_state = state_membership[rows].argmax(1)
    design = np.column_stack((class_membership, state_membership))
    options = {}
    for key, bank in (('dino', rgb), ('irclip', recipe)):
        left, right = common.visual_kernel(bank, fit, held)
        raw = right @ np.linalg.solve(left.astype(np.float64) + .14 * np.eye(len(left)), design)
        classes = posterior(raw[:, :class_membership.shape[1]], True, 12.)
        state = raw[:, class_membership.shape[1]:]
        # Conditional softmax inside each visual class. This guarantees exactly
        # the class posterior mass while resolving analogous foods by state.
        state_weight = np.empty_like(state)
        for i in range(classes.shape[1]):
            members = class_at_state == i
            state_weight[:, members] = posterior(state[:, members], True, 7.) * classes[:, i, None]
        similarity = np.exp(5. * (right - right.max(1, keepdims=True)))
        weight = similarity * state_weight[:, source_state] / support[source_state]
        weight /= weight.sum(axis=1, keepdims=True)
        options[key] = classes, state_weight, weight
    return options, class_at_state


def predict(data, features, nutrition, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('A held specimen cannot provide visual, mass, state, or composition supervision.')
    rgb, recipe, outline, geometry = features
    mass, codes, external = nutrition
    phys = data.targets[fit].astype(np.float64)
    group_keys = np.asarray([f'{data.classes[i]}:{codes[i]}' for i in fit])
    _, classes, class_counts = one_hot(data.classes[fit])
    _, states, state_counts = one_hot(group_keys)
    weight, class_at_state = food_state_posteriors(rgb, recipe, fit, held, state_counts, classes, states)
    gram, cross = common.visual_kernel(rgb, fit, held)
    for array, amount in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        left, right = common.physical_kernel(array, fit, held)
        gram += amount * left
        cross += amount * right
    density = phys[:, 1] / mass[fit]
    outcomes = np.column_stack((np.log1p(phys), np.log(mass[fit]), np.log(density.clip(.001))))
    log_prediction, residual = mass_and_bias(gram, cross, outcomes)
    baseline = np.expm1(log_prediction[:, :2].clip(0., 9.3))
    grams = np.exp(log_prediction[:, 2].clip(-4., 9.))
    class_bias = (classes.T @ residual[:, :2].clip(-1.5, 1.5)) / (class_counts[:, None] + 6.)
    state_bias = ((states.T @ residual[:, :2].clip(-1.5, 1.5)) + 3. * class_bias[class_at_state]) / (state_counts[:, None] + 3.)
    class_weights, state_weights, exemplars = weight['irclip']
    out = {BASE: baseline, 'class-residual': np.expm1((log_prediction[:, :2] + class_weights @ class_bias).clip(0., 9.3)),
           'food-state-residual': np.expm1((log_prediction[:, :2] + state_weights @ state_bias).clip(0., 9.3))}
    source = np.where(np.isfinite(external[fit]), external[fit], density)
    local_density = np.exp(log_prediction[:, 3].clip(-6., 3.))
    all_exemplars = {'dino': weight['dino'][2], 'irclip': exemplars, 'pooled': .5 * (weight['dino'][2] + exemplars)}
    for key, exemplars in all_exemplars.items():
        for modifier, values in (('', density), ('-usda', source)):
            if key == 'dino' and modifier:
                continue
            robust = weighted_median(exemplars, values).clip(.002)
            candidate = baseline.copy()
            candidate[:, 1] = grams * robust
            out[f'{key}-state{modifier}-energy'] = candidate
            if key == 'irclip':
                corrected = baseline.copy()
                corrected[:, 1] = baseline[:, 1] * (robust / local_density).clip(.3, 3.3)
                out[f'{key}-state{modifier}-shift'] = corrected
    return {name: value.reshape(len(held), VIEWS, 2) for name, value in out.items()}


def select(data, oof, strong, slots, energy):
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    three = np.arange(len(data.train))[:, None], slots
    outcomes = data.targets[data.train, None]
    grid, chosen = [], []
    for endpoint in (0, 1):
        baseline = oof[BASE][..., endpoint]
        records = []
        for arm in (BASE, *ARMS):
            if endpoint == 0 and arm not in (BASE, 'class-residual', 'food-state-residual'):
                continue
            pred = oof[arm][..., endpoint]
            for strength in ((0.,) if arm == BASE else STRENGTHS[1:]):
                controls = [(baseline, baseline, pred), (strong[..., endpoint], baseline, pred)]
                if endpoint == 1:
                    controls.append((energy, baseline[three], pred[three]))
                reductions = []
                truth = outcomes[..., endpoint]
                for anchor, control, alternative in controls:
                    forecast = common.transfer(anchor, control, alternative, strength) if strength else anchor
                    delta = (np.abs(forecast - truth) - np.abs(anchor - truth)).mean(1)
                    by_fold = [float(delta[i].mean()) for i in groups]
                    reductions.append({'pool': float(delta.mean()), 'folds': by_fold,
                                       'wins': sum(v < 0. for v in by_fold)})
                worst = max(row['pool'] for row in reductions)
                eligible = strength == 0. or (worst < 0. and min(x['wins'] for x in reductions) >= 4)
                records.append({'arm': arm, 'strength': strength, 'worst_delta': worst, 'eligible': eligible,
                                'matched_strong_and_latest_energy': reductions})
        chosen.append(min((row for row in records if row['eligible']), key=lambda row: row['worst_delta']))
        grid.append(records)
    return chosen, grid


def run(stage, output):
    data = Development.load(common.PREPARED)
    (rgb, outline, geometry), features_note = bank_io.inputs(data)
    recipe, recipe_note = irclip.verify_features(data, irclip.IR_FEATURES, 768, ['recipe_crop', 'recipe_full', 'recipe_parts'])
    features = rgb, recipe, outline, geometry
    mass = training_mass(data)
    records, category = usda.survey_foods()
    code, _, density, _, _ = usda.matched_anchors(data, mass, records, category)
    codes, source = np.full(len(data.objects), '', dtype=code.dtype), np.full(len(data.objects), np.nan)
    codes[data.train], source[data.train] = code, density
    nutrition = mass, codes, source
    strong, slots, energy, ref_note = ref.strong_reference(data)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'code_sha256': sha256(Path(__file__)), 'features': features_note, 'recipe_features': recipe_note['sha256'],
            'strong_oof': ref_note, 'anchor_sha256': sha256(ref.ANCHOR), 'usda_sha256': sha256(usda.USDA),
            'state_definition': 'MetaFood3D class plus author FNDDS code from fitting objects; never read a query code',
            'states': len(set(zip(data.classes[data.train], code))), 'covered_usda': int(np.isfinite(density).sum()),
            'train_ids': data.train.tolist(), 'arms': list(ARMS)}
    output.mkdir(parents=True, exist_ok=True)
    plan_path, lock_path, oof_path = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        atomic_json(plan_path, plan)
        oof = {k: np.full((len(data.train), VIEWS, 2), np.nan) for k in (BASE, *ARMS)}
        for n, (fit, held) in enumerate(data.folds(common.SEED), 1):
            result = predict(data, features, nutrition, fit, held)
            for k, value in result.items():
                oof[k][np.searchsorted(data.train, held)] = value
            print(f'State model grouped training fold {n}/5.', flush=True)
        if not all(np.isfinite(value).all() for value in oof.values()):
            raise ValueError('Training OOF does not cover every original RGB.')
        chosen, grid = select(data, oof, strong, slots, energy)
        np.savez_compressed(oof_path, ids=data.train, frames=data.view_indices[data.train], **oof)
        atomic_json(lock_path, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(oof_path), 'chosen': chosen,
                               'trials': grid, 'train_metrics': {k: metrics(data, v, data.train) for k, v in oof.items()},
                               'test_evaluations': 0, 'development_evaluations': 0})
        print('State model train-only choice:', [(x['arm'], x['strength']) for x in chosen], flush=True)
        return

    lock = read_json(lock_path)
    if read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path) or lock['oof_sha256'] != sha256(oof_path):
        raise ValueError('Frozen fit plan or grouped predictions differ.')
    if (output / 'results.json').exists():
        raise FileExistsError(output / 'results.json')
    baseline = open_ledger(ref.ANCHOR, data)
    result = {'baseline': metrics(data, baseline, data.val), 'training_lock_sha256': sha256(lock_path),
              'test_evaluations': 0, 'development_evaluations': int(any(x['strength'] for x in lock['chosen']))}
    if result['development_evaluations']:
        raw = predict(data, features, nutrition, data.train, data.val)
        candidate = baseline.copy()
        for j, choice in enumerate(lock['chosen']):
            if choice['strength']:
                candidate[..., j] = common.transfer(baseline[..., j], raw[BASE][..., j],
                                                     raw[choice['arm']][..., j], choice['strength'])
        ledger = output / 'locked-state.csv'
        save_predictions(ledger, data, candidate, data.val)
        replay = open_ledger(ledger, data)
        np.testing.assert_array_equal(replay, candidate)
        result.update(candidate=metrics(data, replay, data.val), paired=paired(data, baseline, replay), ledger=sha256(ledger))
    atomic_json(output / 'results.json', result)
    print(f"State model composite {result.get('candidate', result['baseline'])['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.stage, args.output)
