"""Predict nutrition-defined mixture experts from one original food photograph."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.special import softmax
from sklearn.cluster import KMeans

from . import metafood3d_v2_target_joint as joint
from . import metafood3d_v2_seed7_irclip_compare as irclip
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, sha256
from .metafood3d_v2_under25_macros import workbook_macros
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/portionnet-composition-mixture-v1')
CLUSTERS = (4, 12, 28)
METHODS = ('energy-expert', 'mass-times-density', 'portion-residual-median')
CONTROLS = ('paired', 'shuffled', 'common')
WEIGHTS = (.125, .25, .5, 1.)
DIRECTIONS = ('both', 'raise', 'lower')


def mixture_data(data):
    grams = training_mass(data)[data.train].astype(np.float64)
    macro, checksum = workbook_macros(SimpleNamespace(data=data))
    y = data.targets[data.train].astype(np.float64)
    chemistry = np.column_stack((np.log1p(20 * macro.astype(np.float64) / grams[:, None]),
                                 np.log((y[:, 1] / grams).clip(.01))))
    return grams, chemistry, checksum


def design(anchors, outlines):
    v, e = np.moveaxis(np.log1p(anchors), -1, 0)
    area, height, width, fill, perimeter = np.moveaxis(outlines[..., :5], -1, 0)
    return np.stack((v, e, area, height - width, fill, perimeter), -1)


def amount_regression(x, y, w, shrink_to, penalty):
    # Each food has equal weight across its aligned views.
    weights = np.asarray(w) / x.shape[1]
    gram = np.einsum('ijk,ijl,i->kl', x, x, weights)
    target = np.einsum('ijk,ijt,i->kt', x, y, weights)
    return np.linalg.solve(gram + np.diag(penalty), target + penalty[:, None] * shrink_to)


def weighted_median(values, weights):
    if values.ndim == 1:
        order = np.argsort(values)
        return values[order][(weights[:, order].cumsum(1) < .5).sum(1).clip(0, len(order) - 1)]
    order = np.argsort(values, axis=1)
    weights = np.take_along_axis(weights, order, axis=1)
    index = (weights.cumsum(1) < .5).sum(1).clip(0, order.shape[1] - 1)
    return values[np.arange(len(values)), order[np.arange(len(values)), index]]


def experts(x, xq, anchors, query, labels, grams, groups, probabilities):
    loge = np.log(labels[:, 1].clip(.01))
    logmass = np.log(grams)
    density = loge - logmass
    base_train = np.log(anchors.clip(.01))
    base_query = np.log(query.reshape(-1, 2).clip(.01))
    y = np.stack((loge[:, None] - base_train[..., 1], logmass[:, None] - base_train[..., 0]), -1)
    avg = np.zeros((x.shape[-1], y.shape[-1]))
    shared = amount_regression(x, y, np.ones(len(x)), avg, np.r_[.1, np.full(x.shape[-1]-1, 36.)])
    local = []
    comp = []
    for i in range(probabilities.shape[-1]):
        member = groups == i
        local.append(amount_regression(x, y, member, shared, np.r_[7., np.full(x.shape[-1]-1, 20.)]))
        comp.append(np.median(density[member]))
    if len(local) == 1:
        local[0] = shared
    residuals = np.einsum('qd,kdt->qkt', xq, np.stack(local))
    energy = base_query[:, 1:2] + residuals[..., 0]
    mass_energy = base_query[:, :1] + residuals[..., 1] + np.asarray(comp)
    prior = probabilities[:, groups] / np.bincount(groups)[groups]
    prior /= prior.sum(1, keepdims=True)
    # Conditional median of the observed residual avoids fitting a separate slope to tiny recipe groups.
    median_residual = weighted_median(y[..., 0].mean(1), prior)
    outputs = (np.sum(probabilities * energy, axis=1), weighted_median(mass_energy, probabilities),
               base_query[:, 1] + median_residual)
    return {name: np.exp(output.clip(-4., 8.5)).reshape(query.shape[:2])
            for name, output in zip(METHODS, outputs, strict=True)}


def forecast(data, fit, held, fslots, hslots, train_anchor, query, bank, grams, chemistry):
    if len(np.intersect1d(fit, held)) or not np.isin(fit, data.train).all():
        raise ValueError('All calibration and nutrition annotation donors must be disjoint training food objects.')
    rgb, recipe, outline = bank
    pos = np.searchsorted(data.train, fit)
    fit_design = design(train_anchor, outline[fit[:, None], fslots])
    held_design = design(query, outline[held[:, None], hslots])
    center = fit_design.mean((0, 1))
    spread = fit_design.std((0, 1)).clip(.10)
    xx = ((fit_design - center) / spread).clip(-3., 3.)
    xq = ((held_design - center) / spread).clip(-3., 3.)
    xx, xq = (np.concatenate((np.ones_like(v[..., :1]), v), -1) for v in (xx, xq))
    xq = xq.reshape(-1, xx.shape[-1])
    g, q = [np.mean(arrays, axis=0).astype(np.float64)
            for arrays in zip(*(common.visual_kernel(r, fit, held) for r in (rgb, recipe)), strict=True)]
    proj = (np.arange(len(held))[:, None] * VIEWS + hslots).ravel()
    q = q[proj]
    weights = np.linalg.solve(g + .35 * np.eye(len(fit)), q.T).T
    chemicals = chemistry[pos]
    mu = chemicals.mean(axis=0)
    sd = chemicals.std(axis=0).clip(.1)
    chemical_features = (chemicals - mu) / sd
    results, diagnostic = {}, {}
    source_energy = data.targets[fit].astype(np.float64)
    for count in CLUSTERS:
        km = KMeans(n_clusters=count, n_init=6, random_state=35).fit(chemical_features)
        pieces = km.labels_
        training_center = np.stack([chemicals[pieces == k].mean(0) for k in range(count)])
        for control in CONTROLS:
            groups = pieces
            if control == 'shuffled':
                groups = np.random.default_rng(551).permutation(groups)
            elif control == 'common':
                groups = np.zeros_like(groups)
            onehot = np.eye(groups.max()+1)[groups]
            priors = onehot.mean(0)
            probabilities = softmax(10 * ((weights @ (onehot - priors)) + priors), axis=1)
            state = experts(xx, xq, train_anchor, query, source_energy, grams[pos], groups, probabilities)
            for method, p in state.items():
                results[count, control, method] = p
            if control == 'paired' and np.isin(held, data.train).all():
                idx = np.searchsorted(data.train, held)
                true_label = km.predict((chemistry[idx] - mu) / sd)
                most_common = int(priors.argmax())
                diagnostic[count] = {
                    'correct': int((probabilities.argmax(1).reshape(hslots.shape) == true_label[:, None]).sum()),
                    'prior_correct': int((true_label == most_common).sum() * hslots.shape[1]),
                    'views': hslots.size,
                    'kcal_per_g_absolute_error_sum': float(np.abs(
                        (probabilities @ np.exp(training_center[:, -1])).reshape(hslots.shape)
                        - np.exp(chemistry[idx, -1:])).sum()),
                    'median_density_prior_absolute_error_sum': float(np.abs(
                        np.median(np.exp(chemicals[:, -1])) - np.exp(chemistry[idx, -1:])).sum() * hslots.shape[1])}
    return results, diagnostic


def apply(base, alternative, weight, direction):
    delta = np.log(alternative.clip(.01) / base.clip(.01)).clip(-.60, .60)
    if direction == 'raise':
        delta = delta.clip(0.)
    if direction == 'lower':
        delta = delta.clip(max=0.)
    return base * np.exp(weight * delta)


def choose(data, y, folds, parent, oof):
    choices = []
    gold = y[:, 1:2]
    base = parent[..., 1]
    prior_error = np.abs(base-gold)
    masks = {name: np.zeros(len(gold), bool) for name in joint.stack.bins(data, data.train, data.train, 1)}
    for f, h in folds:
        for name, value in joint.stack.bins(data, data.train[f], data.train[h], 1).items():
            masks[name][h] = value
    for count, method, weight, direction in product(CLUSTERS, METHODS, WEIGHTS, DIRECTIONS):
        pred = {ctrl: apply(base, oof[count, ctrl, method], weight, direction) for ctrl in CONTROLS}
        error = np.abs(pred['paired'] - gold)
        delta = error - prior_error
        by_fold = [float(delta[h].mean()) for _, h in folds]
        vs = {c: float((error - abs(pred[c] - gold)).mean()) for c in CONTROLS[1:]}
        wins = sum(v < 0 for v in by_fold)
        protected = joint.stack.quantify(pred['paired'], base, gold, masks)
        ok = wins >= 4 and delta.mean() < 0 and max(vs.values()) < 0 and max(protected[g] for g in masks) <= 0 and protected['mape_pp'] <= 0
        choices.append({'config': [count, method, weight, direction], 'eligible': bool(ok), 'wins': wins,
                        'oof_kcal_delta': float(delta.mean()), 'fold_kcal_deltas': by_fold,
                        'versus_matched_controls': vs, 'strata': protected})
    choices.sort(key=lambda row: row['oof_kcal_delta'])
    return choices


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    initial, slots, sources, _, parent_rules, veto_rules, proof = joint.sources(data)
    train_targets = data.targets[data.train].astype(np.float64)
    folds, parent, nested = joint.nested_bases(data, initial, sources, train_targets, parent_rules, veto_rules)
    rgb, outline, rgb_hash = common.rgb_inputs(data)
    recipe, recipe_info = irclip.verify_features(data, irclip.IR_FEATURES, 768, ['recipe_crop', 'recipe_full', 'recipe_parts'])
    bank = rgb, recipe, outline
    mass, chemistry, work_hash = mixture_data(data)
    oof = {k: np.full(slots.shape, np.nan) for k in product(CLUSTERS, CONTROLS, METHODS)}
    recognition = []
    for (f, h), baseline in zip(folds, nested, strict=True):
        output, detail = forecast(data, data.train[f], data.train[h], slots[f], slots[h],
                                  baseline[f], parent[h], bank, mass, chemistry)
        for key, p in output.items():
            oof[key][h] = p
        recognition.append(detail)
    if not all(np.isfinite(v).all() for v in oof.values()):
        raise ValueError('Missing out-of-fold predictions.')
    choices = choose(data, train_targets, folds, parent, oof)
    selected = {'protected': next((c for c in choices if c['eligible']), None), 'best-training': choices[0]}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    oof_file = OUTPUT / 'training-oof.npz'
    def key_string(key):
        return '__'.join(map(str, key))
    np.savez_compressed(oof_file, ids=data.train, slots=slots, parent=parent,
                        **{key_string(k): v for k, v in oof.items()})
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': proof,
                       'rgb_sha256': rgb_hash, 'recipe_sha256': recipe_info['sha256'], 'workbook_sha256': work_hash,
                       'classes_and_names_used_as_features': False, 'oof_sha256': sha256(oof_file),
                       'baseline_training_mae_kcal': float(abs(parent[..., 1] - train_targets[:, 1:2]).mean()),
                       'oof_composition_recognition': recognition, 'choices': selected, 'trials': choices,
                       'historical_test_evaluations': 0})
    print('Training locked', selected, flush=True)
    reference = joint.stack.open_ledger(joint.tail.OUTPUT / 'locked-predictions.csv', data)
    hslots = np.broadcast_to(np.arange(VIEWS), reference.shape[:2])
    predictions, _ = forecast(data, data.train, data.val, slots, hslots, parent, reference, bank, mass, chemistry)
    result = {}
    for role, rule in selected.items():
        for ctrl in CONTROLS if rule else ('paired',):
            new = reference.copy()
            if rule:
                count, method, weight, direction = rule['config']
                new[..., 1] = apply(reference[..., 1], predictions[count, ctrl, method], weight, direction)
            ledger = OUTPUT / f'{role}-{ctrl}-predictions.csv'
            save_predictions(ledger, data, new, data.val)
            np.testing.assert_equal(joint.stack.open_ledger(ledger, data), new)
            np.testing.assert_equal(new[..., 0], reference[..., 0])
            quantity = metrics(data, new, data.val)
            result[f'{role}-{ctrl}'] = {'metrics': quantity, 'paired': joint.stack.paired(data, reference, new),
                'strata': joint.stack.quantify(new[..., 1], reference[..., 1], data.targets[data.val, 1:2],
                                              joint.stack.bins(data, data.train, data.val, 1)),
                'ledger_sha256': sha256(ledger)}
            print(role, ctrl, quantity, flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock),
                'baseline': metrics(data, reference, data.val), 'outcomes': result,
                'inference_photos_per_prediction': 1, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
