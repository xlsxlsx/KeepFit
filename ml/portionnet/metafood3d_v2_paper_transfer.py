"""Test physical energy factorization and grouped transfer onto the Phase 6 single-RGB ledger."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase6_tail as transport
from . import metafood3d_v2_phase6_tail_guard as guard
from . import metafood3d_v2_phase6_tail_portion_gate as phase6
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as kernels
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = kernels.ROOT / 'portionnet-deep-transfer-v1'
PARENT = phase6.OUTPUT / 'volume-only-predictions.csv'
SEEDS = (7, 13, 2023)
MODELS = ('direct', 'mass-density', 'volume-density', 'phase6-volume-density')
STRENGTHS = (.0625, .125, .25, .5, .75, 1.)
EPSILON = .005


def incumbent_train(data):
    archive = transport.OUTPUT / 'training-oof.npz'
    parent_lock = phase6.OUTPUT / 'training-lock.json'
    evidence = read_json(parent_lock)
    result = read_json(phase6.OUTPUT / 'results.json')
    if (evidence['source_sha256'] != sha256(phase6.__file__)
            or evidence['upstream_oof_sha256'] != sha256(archive)
            or result['training_lock_sha256'] != sha256(parent_lock)
            or result['variants']['volume-only']['ledger_sha256'] != sha256(PARENT)):
        raise ValueError('The original Phase 6 lock and ledger must match.')
    reference, slots, energy = transport.incumbent.updated_reference(data)
    anchor = reference[np.arange(len(slots))[:, None], slots].copy()
    anchor[..., 1] = energy
    choice = evidence['volume_choice']
    with np.load(archive, allow_pickle=False) as store:
        np.testing.assert_array_equal(store['ids'], data.train)
        np.testing.assert_array_equal(store['slots'], slots)
        shift = guard.shifts(anchor, store[choice['model']])[choice['arm']][..., 0]
    anchor[..., 0] = transport.apply(anchor[..., 0], shift, choice['strength'])
    return anchor, slots


def forecast(data, bank, log_mass, fit, query):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, query).size:
        raise ValueError('Quantity and density heads require disjoint training specimens.')
    visual, outline, depth = bank
    semantic = kernels.visual_kernel(visual, fit, query)
    outline_k = kernels.physical_kernel(outline, fit, query)
    depth_k = kernels.physical_kernel(depth, fit, query)
    amount = tuple(a + .4 * o + .3 * d for a, o, d in zip(semantic, outline_k, depth_k, strict=True))
    volume, energy = np.log(data.targets[fit].astype(np.float64).clip(EPSILON)).T
    mass = log_mass[fit]
    kcal_g = energy - mass
    kcal_ml = energy - volume
    joined, _ = kernels.readout(*amount, np.column_stack((energy, mass, volume, kcal_g, kcal_ml)))
    semantic_density, _ = kernels.readout(*semantic, np.column_stack((kcal_g, kcal_ml)))
    np.testing.assert_allclose(joined[:, 1] + joined[:, 3], joined[:, 0], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(joined[:, 2] + joined[:, 4], joined[:, 0], atol=1.e-10, rtol=0.)
    # Use the full single-RGB features for amount and appearance features for energy density.
    quantities = np.column_stack((joined[:, :3], semantic_density)).reshape(len(query), VIEWS, 5)
    return quantities


def predictions(quantities, phase6_volume):
    direct, mass, volume, kcal_g, kcal_ml = np.moveaxis(quantities, -1, 0)
    log_energy = {'direct': direct, 'mass-density': mass + kcal_g, 'volume-density': volume + kcal_ml,
                  'phase6-volume-density': np.log(phase6_volume.clip(EPSILON)) + kcal_ml}
    return {name: np.exp(value.clip(-5.3, 9.3)) for name, value in log_energy.items()}


def apply(anchor, estimates, option, threshold):
    if not option['strength']:
        return anchor[..., 1].copy()
    reference = anchor[..., 1] if option['route'] == 'mix' else estimates['direct']
    difference = (np.log1p(estimates[option['name']]) - np.log1p(reference)).clip(-.6, .6)
    if option['region'] == 'upper-estimated':
        difference = difference * (anchor[..., 1] >= threshold)
    return transport.apply(anchor[..., 1], difference, option['strength'])


def energy_scores(actual, prediction, masks):
    signed = prediction - actual[:, None]
    error = np.abs(signed)
    out = {'mae': float(error.mean()), 'bias': float(signed.mean()),
           'mape_pct': float(100 * (error[actual > 0.] / actual[actual > 0., None]).mean())}
    out['groups'] = {name: {'objects': int(mask.sum()), 'mae': float(error[mask].mean()),
                            'bias': float(signed[mask].mean())} for name, mask in masks.items() if mask.any()}
    return out


def selection(data, folds, exact, slots, current):
    truth = data.targets[data.train, 1].astype(np.float64)
    base = exact[..., 1]
    expected = truth[:, None]
    all_estimates = predictions(current[np.arange(len(slots))[:, None], slots], exact[..., 0])
    rows = [np.searchsorted(data.train, query) for _, query in folds]
    masks = {name: np.zeros(len(truth), dtype=bool) for name in transport.tail_masks(data, *folds[0])}
    thresholds = np.zeros((len(truth), 1))
    for (fit, query), row in zip(folds, rows, strict=True):
        for name, condition in transport.tail_masks(data, fit, query).items():
            masks[name][row] = condition[:, 1]
        thresholds[row] = np.quantile(data.targets[fit, 1], .75)
    masks['within_or_below_class_max'] = ~masks['above_class_training_max']
    options = [{'name': 'phase6', 'strength': 0., 'eligible': True, 'mean_change': 0.}]
    base_error = np.abs(base - expected)
    positive = truth > 0
    for name in MODELS:
        for route in ('mix', 'relative') if name != 'direct' else ('mix',):
            for region in ('all', 'upper-estimated'):
                for strength in STRENGTHS:
                    option = {'name': name, 'route': route, 'region': region, 'strength': strength}
                    estimate = apply(exact, all_estimates, option, thresholds)
                    change = (np.abs(estimate - expected) - base_error).mean(1)
                    by_fold = [float(change[row].mean()) for row in rows]
                    delta_groups = {k: float(change[mask].mean()) for k, mask in masks.items()}
                    mape = float(100 * (change[positive] / truth[positive]).mean())
                    wins = sum(delta < 0. for delta in by_fold)
                    pooled = float(change.mean())
                    eligible = wins >= 4 and pooled < 0. and max(delta_groups.values()) <= 0. and mape <= 0.
                    options.append({**option, 'eligible': eligible, 'mean_change': pooled, 'fold_wins': wins,
                                    'fold_change': by_fold, 'group_change': delta_groups, 'mape_change_pp': mape})
    chosen = min((row for row in options if row['eligible']), key=lambda row: row['mean_change'])
    return chosen, options, {name: int(mask.sum()) for name, mask in masks.items()}


def scoring_masks(data):
    masks = {name: values[:, 1] for name, values in transport.tail_masks(data, data.train, data.val).items()}
    masks['within_or_below_class_max'] = ~masks['above_class_training_max']
    masks['global_bottom_quartile'] = data.targets[data.val, 1] <= np.quantile(data.targets[data.train, 1], .25)
    return masks


def run(output):
    data = Development.load(kernels.PREPARED)
    visual, outline, visual_digest = kernels.rgb_inputs(data)
    depth, certificate = kernels.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = visual, outline, depth
    log_mass = np.log(training_mass(data).astype(np.float64))
    anchor_oof, slots = incumbent_train(data)
    output.mkdir(parents=True, exist_ok=False)
    plan_path = output / 'plan.json'
    plan = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'input_rgb_features_sha256': visual_digest,
            'feature_moge_sha256': certificate['features_sha256'], 'phase6_ledger_sha256': sha256(PARENT),
            'phase6_oof_sha256': sha256(transport.OUTPUT / 'training-oof.npz'), 'seeds': list(SEEDS),
            'models': list(MODELS), 'strengths': list(STRENGTHS), 'images_per_inference': 1,
            'training_views_per_specimen_placement': int(slots.shape[1]), 'threshold_quantile': .75,
            'minimum_fold_wins': 4, 'require_no_group_mae_or_mape_increase_in_oof': True}
    atomic_json(plan_path, plan)
    oof = {}
    reports = {}
    for seed in SEEDS:
        folds = data.folds(seed)
        collected = np.full((len(data.train), VIEWS, 5), np.nan)
        fold_changes = []
        for fit, query in folds:
            fitted = forecast(data, bank, log_mass, fit, query)
            collected[np.searchsorted(data.train, query)] = fitted
            values = predictions(fitted, np.exp(fitted[..., 2]))
            true = data.targets[query, 1, None]
            fold_changes.append({name: float((abs(values[name] - true) - abs(values['direct'] - true)).mean())
                                 for name in ('mass-density', 'volume-density')})
        if not np.isfinite(collected).all():
            raise ValueError('The grouped training predictions are incomplete.')
        oof[f'seed-{seed}'] = collected
        pk = predictions(collected, np.exp(collected[..., 2]))
        reports[str(seed)] = {'models': {k: energy_scores(data.targets[data.train, 1], v, {}) for k, v in pk.items()
                                        if k != 'phase6-volume-density'}, 'fold_mae_changes': fold_changes}
        print(seed, {name: round(result['mae'], 3) for name, result in reports[str(seed)]['models'].items()}, flush=True)

    threshold = np.quantile(data.targets[data.train, 1], .75)
    choice, candidates, counts = selection(data, data.folds(7), anchor_oof, slots, oof['seed-7'])
    fit_archive, lock = output / 'train-oof.npz', output / 'training-lock.json'
    np.savez_compressed(fit_archive, train_ids=data.train, slots=slots, incumbent=anchor_oof, **oof)
    atomic_json(lock, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(fit_archive), 'choice': choice,
                       'options': candidates, 'groups': counts, 'results': reports,
                       'estimated_energy_threshold_kcal': float(threshold), 'development_evaluations': 0})
    print('Locked transfer', choice, flush=True)

    anchor = open_ledger(PARENT, data)
    fitted = forecast(data, bank, log_mass, data.train, data.val)
    energy = predictions(fitted, anchor[..., 0])
    changed = anchor.copy()
    changed[..., 1] = apply(anchor, energy, choice, threshold)
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, changed, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), changed)
    np.testing.assert_array_equal(changed[..., 0], anchor[..., 0])
    query_archive = output / 'dev-components.npz'
    np.savez_compressed(query_archive, ids=data.val, fitted=fitted, locked=changed, **energy)

    # Measurement substitution after sealing the RGB-only predictions diagnoses which factor is limiting.
    dev_mass = training_mass(replace(data, train=data.val))[data.val].astype(np.float64)
    truth = data.targets[data.val].astype(np.float64)
    measured_kcal_g = truth[:, 1] / dev_mass
    measured_kcal_ml = truth[:, 1] / truth[:, 0].clip(EPSILON)
    _, mass, volume, kcal_g, kcal_ml = np.moveaxis(np.exp(fitted.clip(-9., 9.3)), -1, 0)
    substitutes = {'true-grams-predicted-kcal-per-gram': dev_mass[:, None] * kcal_g,
                   'predicted-grams-true-kcal-per-gram': mass * measured_kcal_g[:, None],
                   'true-volume-predicted-kcal-per-ml': truth[:, :1] * kcal_ml,
                   'predicted-volume-true-kcal-per-ml': volume * measured_kcal_ml[:, None],
                   'phase6-volume-true-kcal-per-ml': anchor[..., 0] * measured_kcal_ml[:, None]}
    masks = scoring_masks(data)
    values = {'phase6': anchor[..., 1], **energy, 'locked': changed[..., 1]}
    results = {name: energy_scores(truth[:, 1], value, masks) for name, value in values.items()}
    diagnostics = {name: energy_scores(truth[:, 1], value, masks) for name, value in substitutes.items()}
    result = {'training_lock_sha256': sha256(lock), 'dev_archive_sha256': sha256(query_archive),
              'locked_ledger_sha256': sha256(ledger), 'choice': choice, 'development_evaluations': 1,
              'test_evaluations': 0, 'locked_metrics': metrics(data, changed, data.val),
              'locked_paired': paired(data, anchor, changed), 'energy': results, 'measured_factor': diagnostics,
              'mass_mae_g': float(np.abs(mass - dev_mass[:, None]).mean()),
              'rgb_model_volume_mae_ml': float(np.abs(volume - truth[:, :1]).mean()),
              'changed_energy_images': int(np.count_nonzero(changed[..., 1] != anchor[..., 1]))}
    atomic_json(output / 'results.json', result)
    print('Development', {name: round(scores['mae'], 3) for name, scores in results.items()}, flush=True)
    print('Measured substitutes', {name: round(scores['mae'], 3) for name, scores in diagnostics.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
