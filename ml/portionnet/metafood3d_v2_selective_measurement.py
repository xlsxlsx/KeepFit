"""Measure the end-to-end value of requesting portion measurements for selected images."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_camera_triage as triage
from . import metafood3d_v2_phase11_reference_measurement as prior
from . import metafood3d_v2_phase7_gate as size_groups
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-selective-measurement-v1')
BUDGETS = (.1, .2, .3)
MAIN_BUDGET = .2
BIAS_SCENARIOS = {'exact': 0., 'minus5pct': -.05, 'plus5pct': .05, 'minus10pct': -.10, 'plus10pct': .10,
                  'minus20pct': -.20, 'plus20pct': .20}
DEVELOPMENT_SCENARIOS = (*BIAS_SCENARIOS, 'rounded5', 'rounded10', 'rounded25', 'drop20pct')
FIT_SCENARIOS = ('exact', 'minus5pct', 'plus5pct', 'minus10pct', 'plus10pct', 'rounded10')
DEFAULT = 'previous-all-photos'
RIDGE_OPTIONS = (.03, .15, .6)
CONTROLS = ('largest-volume', 'highest-energy', 'largest-composite', 'old-depth-risk')


def freeze(data):
    ref, slots, ledger = prior.fold_reference(data)
    measured, workbook = prior.weights(data, data.train)
    source = prior.OUTPUT / 'training-lock.json'
    signed = read_json(source)
    archive = prior.OUTPUT / 'training-density-oof.npz'
    phase_path = prior.phase7.PARENT
    if (signed['dataset'] != data.fingerprint or signed['base_oof_sha256'] != ledger
            or signed['archive_sha256'] != sha256(archive) or signed['baseline_sha256'] != sha256(phase_path)
            or signed['workbook_sha256'] != workbook):
        raise ValueError('The measurement readout cache differs from the Phase 11 study.')
    with np.load(archive, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['ids'], data.train)
        np.testing.assert_array_equal(arrays['slots'], slots)
        density = {name: arrays[name] for name in prior.FEATURE_MODELS[:3]}
    filepath = triage.OUTPUT / 'triage-oof.npz'
    receipt = read_json(triage.OUTPUT / 'training-lock.json')
    if receipt['dataset'] != data.fingerprint or receipt['oof_archive_sha256'] != sha256(filepath):
        raise ValueError('The camera diagnostic needs the same training images and recipe.')
    with np.load(filepath, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['train_ids'], data.train)
        np.testing.assert_allclose(arrays['volume'], ref[..., 0], rtol=0., atol=2e-5)
        ref[..., 0] = arrays['volume']
        risk = arrays[receipt['selected']]
    return ref, slots, density, risk, measured, signed, {'phase6_sha256': sha256(phase_path),
            'upstream_oof_sha256': ledger, 'density_sha256': sha256(archive), 'phase11_lock_sha256': sha256(source),
            'old_triage_sha256': sha256(filepath), 'workbook_sha256': workbook}


def recipe(kind, signed):
    previous = tuple((x['model'], x['weight']) for x in signed['records'][kind][0])
    result = {DEFAULT: previous}
    if kind == 'mass':
        volume = (('visual-learned-density', .25), ('visual-learned-density', .5), ('visual-learned-density', 0.))
        kcal = (('visual-class-density', .25), ('visual-class-density', .5), ('visual-class-density', .75),
                ('visual-learned-density', .5), ('visual-learned-rescale', .5))
    else:
        volume = tuple(('declared-volume', w) for w in (.5, .75, 1.))
        kcal = (('visual-learned-rescale', .25), ('visual-learned-rescale', .5), ('visual-learned-rescale', .75),
                ('visual-learned-density', .5), ('visual-class-density', .5))
    for v in volume:
        for e in kcal:
            if (v, e) != previous:
                result[f'{v[0]}-{v[1]:g}__{e[0]}-{e[1]:g}'] = (v, e)
    return result


def measurements(quantity, scenario):
    if scenario.startswith('rounded'):
        interval = float(scenario.removeprefix('rounded'))
        return (np.round(quantity / interval) * interval).clip(1.)
    return quantity * (1. + BIAS_SCENARIOS.get(scenario, 0.))


def condition(kind, ref, reading, branch, mix):
    alt = prior.conditional(kind, ref, reading, branch)
    adjusted = ref.copy()
    for endpoint, (name, weight) in enumerate(mix):
        if name == 'declared-volume':
            value = reading[:, None]
        else:
            value = alt[name][..., endpoint]
        if weight == 1.:
            adjusted[..., endpoint] = value
        elif weight:
            adjusted[..., endpoint] += weight * (value - ref[..., endpoint])
    return adjusted


def feature_blocks(ref, density, risk):
    log = np.log1p(ref)
    amount = np.concatenate((log, log ** 2, (log[..., 1] - log[..., 0])[..., None]), -1)
    relative = np.concatenate((density['visual-class-density'], density['visual-learned-density'],
                               density['visual-class-density'] - density['visual-learned-density']), -1)
    return {'amount': amount, 'amount-and-density': np.concatenate((amount, relative), -1),
            'amount-density-and-risk': np.concatenate((amount, relative, risk[..., None]), -1)}


def readout(features, outcome, query, penalty):
    points = features.reshape(-1, features.shape[-1])
    values = outcome.ravel()
    lo, center, hi = np.quantile(points, (.05, .5, .95), axis=0)
    spread = ((hi - lo) / 3.2897).clip(.025)
    fit, held = [((x - center) / spread).clip(-5., 5.) for x in (points, query)]
    mean = fit.mean(0)
    fit -= mean
    coeff = np.linalg.solve((fit.T @ fit) / len(fit) + penalty * np.eye(fit.shape[-1]), fit.T @ (values - values.mean()) / len(fit))
    return (held - mean) @ coeff + values.mean()


def priority(ref, risk, scale):
    return {'largest-volume': ref[..., 0], 'highest-energy': ref[..., 1],
            'largest-composite': (ref / scale).mean(-1), 'old-depth-risk': risk}


def best_for(training, ref, y, scale, ref_measurement, mix_options, learned, fixed, folds, upper, within, kind):
    errors = np.abs(ref - y[:, None])
    candidates = {}
    totals = {}
    for fusion, mix in mix_options.items():
        outcome = np.stack([condition(kind, ref, measurements(ref_measurement, noise), training, mix)
                            for noise in FIT_SCENARIOS])
        comparison = np.abs(outcome - y[None, :, None]) - errors
        reference_gain = -(comparison / scale).mean(axis=(0, -1))
        totals[fusion] = reference_gain
        scores = dict(fixed)
        for name, features in learned.items():
            for penalty in RIDGE_OPTIONS:
                score = np.full(ref.shape[:2], np.nan)
                for fit, held in folds:
                    score[held] = readout(features[fit], reference_gain[fit], features[held], penalty)
                scores[f'expected-gain/{name}/{penalty:g}'] = score
        for rule, score in scores.items():
            if not np.isfinite(score).all():
                raise ValueError('A grouped validation image has no pre-measurement decision.')
            for budget in BUDGETS:
                selected = np.zeros(score.shape, bool)
                fold_gains = []
                for _, held in folds:
                    selected[held] = triage.top(score[held], budget)
                    fold_gains.append(float((reference_gain[held] * selected[held]).mean() * 100.))
                amount = comparison * selected[None, ..., None]
                passed = float(np.mean(fold_gains)) > 0. and sum(x > 0. for x in fold_gains) >= 4
                row = {'fusion': fusion, 'policy': rule, 'budget': budget, 'fit_fold_gains_pp': fold_gains,
                       'fit_noise_average_gain_pp': float((reference_gain * selected).mean() * 100.),
                       'fit_exact_mae_delta': amount[0].mean((0, 1)).tolist(),
                       'fit_average_mae_delta': amount.mean((0, 1, 2)).tolist(),
                       'fit_exact_tail_volume_delta': float(amount[0, upper, :, 0].mean()),
                       'fit_exact_within_volume_delta': float(amount[0, within, :, 0].mean()),
                       'threshold': float(np.quantile(score, 1. - budget, method='higher')), 'passed': passed}
                candidates.setdefault(budget, []).append(row)
    for table in candidates.values():
        table.sort(key=lambda z: z['fit_noise_average_gain_pp'], reverse=True)
    return candidates, totals


def fold_locations(data):
    upper = np.zeros(len(data.train), bool)
    within = upper.copy()
    folds = []
    for fit, held in data.folds(7):
        a, b = np.searchsorted(data.train, fit), np.searchsorted(data.train, held)
        folds.append((a, b))
        upper[b], within[b] = size_groups.split_masks(data, fit, held)
    return folds, upper, within


def options(trials):
    result = {}
    for budget, table in trials.items():
        winner = next(row for row in table if row['passed'])
        reference = next(row for row in table if row['fusion'] == DEFAULT and row['policy'] == 'largest-volume')
        strongest_control = next(row for row in table if row['policy'] in CONTROLS and row['passed'])
        result[f'{budget:g}'] = {'selected': winner, 'best_simple': strongest_control, 'previous_fusion_largest_volume': reference}
    return result


def prepare(data):
    train, _, density, risk, mass, old, evidence = freeze(data)
    scale = data.targets[data.train].mean(0, dtype=np.float64)
    y = data.targets[data.train].astype(np.float64)
    features, baseline_scores = feature_blocks(train, density, risk), priority(train, risk, scale)
    folds, upper, within = fold_locations(data)
    choices, training = {}, {}
    for kind, measure in {'mass': mass, 'volume': y[:, 0]}.items():
        pool = recipe(kind, old)
        rows, gains = best_for(density, train, y, scale, measure, pool, features, baseline_scores, folds, upper, within, kind)
        choices[kind] = {'selections': options(rows), 'fusion_options': pool,
                         'training_candidates': {f'{budget:g}': table for budget, table in rows.items()}}
        training[kind] = gains
        print(kind, {budget: (value['selected']['policy'], value['selected']['fusion'],
                              value['selected']['fit_noise_average_gain_pp'])
                     for budget, value in choices[kind]['selections'].items()}, flush=True)
    return choices, training, evidence, features, scale


def observed(data, stamp):
    visual, _, dino = prior.common.rgb_inputs(data)
    base = open_ledger(prior.phase7.PARENT, data)
    grams, workbook = prior.weights(data, data.train)
    if workbook != stamp['workbook_sha256']:
        raise ValueError('The new measurement join differs from the training metadata.')
    views = np.broadcast_to(np.arange(VIEWS), base.shape[:2])
    density, _ = prior.density(data, visual, data.train, data.val, grams, views)
    reference = triage.OUTPUT / 'triage.csv'
    triage_cert = read_json(triage.OUTPUT / 'results.json')
    if triage_cert['ledger_sha256'] != sha256(reference) or sha256(prior.phase7.PARENT) != stamp['phase6_sha256']:
        raise ValueError('The depth risk and baseline ledgers do not match their previous locks.')
    with reference.open(encoding='utf-8', newline='') as stream:
        score = {(r['object_id'], r['rgb_member']): float(r['risk_score']) for r in csv.DictReader(stream)}
    risk = np.asarray([[score[data.objects[i]['object_id'], view] for view in data.objects[i]['views']] for i in data.val])
    true_mass, workcopy = prior.weights(data, data.val)
    if workcopy != stamp['workbook_sha256']:
        raise ValueError('The mass input must come from the audited measured-weight records.')
    return base, density, risk, true_mass, {'dino_sha256': dino, 'prior_dev_risk_sha256': sha256(reference)}


def chosen_score(plan, simple, fitted, held, gain):
    tag = plan['policy']
    if tag in simple:
        return simple[tag]
    _, label, coeff = tag.split('/')
    return readout(fitted[label], gain[plan['fusion']], held[label], float(coeff))


def describe(data, ref, updated, selected, truth, groups, with_ci=False):
    delta = np.abs(updated - truth[:, None]) - np.abs(ref - truth[:, None])
    record = {'metrics': metrics(data, updated, data.val), 'queried_views': int(selected.sum()),
              'individual_foods_requested': int(selected.any(1).sum()),
              'updated_views': int(np.any(updated != ref, -1).sum()),
              'mae_delta_for_range': {name: delta[mask].mean((0, 1)).tolist() for name, mask in groups.items()},
              'mae_selected_before': np.abs(ref - truth[:, None])[selected].mean(0).tolist() if selected.any() else None,
              'mae_selected_after': np.abs(updated - truth[:, None])[selected].mean(0).tolist() if selected.any() else None}
    if with_ci:
        record['paired_vs_unmodified'] = paired(data, ref, updated)
    return record


def score_development(data, lock, gain, fitted, scale):
    anchor, densities, risk, mass, provenance = observed(data, lock['inputs'])
    truth = data.targets[data.val].astype(np.float64)
    groups = dict(zip(('above_class_max', 'within_class_range'), size_groups.split_masks(data, data.train, data.val), strict=True))
    groups['largest_volume_quartile'] = truth[:, 0] >= np.quantile(data.targets[data.train, 0], .75)
    held = feature_blocks(anchor, densities, risk)
    simple = priority(anchor, risk, scale)
    subjects = {'mass': mass, 'volume': truth[:, 0]}
    gen = np.random.default_rng(71)
    dropout = gen.random(len(data.val)) >= .2
    records = {}
    for name, measure in subjects.items():
        testimony = lock['training'][name]
        design = testimony['fusion_options']
        records[name] = {}
        for budget, rules in testimony['selections'].items():
            note = {}
            for label, rule in rules.items():
                score = chosen_score(rule, simple, fitted, held, gain[name])
                rank = triage.top(score, float(budget))
                groups_result = {}
                for scenario in DEVELOPMENT_SCENARIOS:
                    measured = measurements(measure, scenario)
                    proposed = condition(name, anchor, measured, densities, design[rule['fusion']])
                    accepted = rank & dropout[:, None] if scenario == 'drop20pct' else rank
                    revised = np.where(accepted[..., None], proposed, anchor)
                    item = describe(data, anchor, revised, rank, truth, groups, float(budget) == MAIN_BUDGET)
                    if scenario == 'exact' and float(budget) == MAIN_BUDGET:
                        file = OUTPUT / f'{name}-{label}-20pct-predictions.csv'
                        save_predictions(file, data, revised, data.val)
                        np.testing.assert_array_equal(open_ledger(file, data), revised)
                        item['predictions_sha256'] = sha256(file)
                    groups_result[scenario] = item
                active = score >= rule['threshold']
                new = condition(name, anchor, measure, densities, design[rule['fusion']])
                derived = np.where(active[..., None], new, anchor)
                note[label] = {'rule': rule, 'fixed_budget': groups_result,
                               'training_locked_threshold': describe(data, anchor, derived, active, truth, groups, True)}
            records[name][budget] = note
        full_calibrated = condition(name, anchor, measure, densities, design[DEFAULT])
        signed_all = open_ledger(prior.OUTPUT / f'{name}-+0%.csv', data)
        recompute_difference = float(np.max(np.abs(full_calibrated - signed_all)))
        np.testing.assert_allclose(full_calibrated, signed_all, rtol=2e-7, atol=1e-4)
        full_calibrated = signed_all
        floor = np.minimum(np.abs(anchor - truth[:, None]), np.abs(full_calibrated - truth[:, None]))
        before = np.abs(anchor - truth[:, None])
        gain_bound = ((before - floor) / scale).mean(-1)
        records[name]['controls'] = {'all_photos_phase11_exact_measurement': metrics(data, full_calibrated, data.val),
                                     'component_favorable_upper_bound_20pct_gain_pp': float(100 * (gain_bound * triage.top(gain_bound, .2)).mean()),
                                     'phase11_recompute_max_abs_difference': recompute_difference}
    atomic_json(OUTPUT / 'results.json', {'lock_sha256': sha256(OUTPUT / 'training-lock.json'),
                'dataset': data.fingerprint, 'inputs': provenance, 'phase6': metrics(data, anchor, data.val),
                'development': records, 'historical_test_evaluations': 0})
    for kind in subjects:
        for budget in ('0.1', '0.2', '0.3'):
            for rule, details in records[kind][budget].items():
                exact = details['fixed_budget']['exact']['metrics']
                print(kind, budget, rule, exact['volume_mae_ml'], exact['energy_mae_kcal'], 100 * exact['selection_score'], flush=True)


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    choices, gains, evidence, features, scale = prepare(data)
    lock_path = OUTPUT / 'training-lock.json'
    freeze_recipe = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': evidence,
                     'training_objects': len(data.train), 'fit_noise_scenarios': FIT_SCENARIOS,
                     'evaluation_noise_scenarios': DEVELOPMENT_SCENARIOS, 'training': choices,
                     'held_thresholds_fit_without_target_measurement': True, 'development_evaluations': 0,
                     'historical_test_evaluations': 0}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if stage == 'train':
        atomic_json(lock_path, freeze_recipe)
        return
    locked = read_json(lock_path)
    if locked['dataset'] != data.fingerprint or locked['source_sha256'] != sha256(__file__) or locked['inputs'] != evidence:
        raise ValueError('The training results were obtained with a different input recipe.')
    score_development(data, locked, gains, features, scale)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    run(p.parse_args().stage)
