"""Test bounded rough-volume readings and real scale proxies on the held ECUSTFD cohort."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_camera_reference as marker
from . import metafood3d_v2_selective_external as existing
from . import metafood3d_v2_selective_external_category as rgb
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-selective-bounds-external-v1')
BUDGET = .20
ERR_GRID = np.linspace(-.35, .35, 701)
PROFILES = (-.35, -.25, -.20, -.10, 0., .10, .20, .25, .35)
MODES = ('direct', 'half', 'bound-10pct', 'bound-20pct', 'bound-30pct')
CALIBRATION = (.80, .90, .95)


def adapt(base, reading, active, technique, bound=None):
    if technique == 'direct':
        estimate = reading
    elif technique == 'half':
        estimate = (base + reading) / 2.
    else:
        if bound is None:
            bound = float(technique.split('-')[1].removesuffix('pct')) / 100.
        if np.any(np.asarray(bound) < 0.) or np.any(np.asarray(bound) >= 1.):
            raise ValueError('Relative error interval must be in [0, 1).')
        lower, upper = reading / (1. + bound), reading / (1. - bound)
        estimate = np.clip(base, lower, upper)
    return np.where(active, estimate, base)


def flag(reference, folds):
    keep = np.zeros(len(folds), dtype=bool)
    quotas = existing.quotas(folds, BUDGET)
    for h in np.unique(folds):
        held = np.flatnonzero(folds == h)
        keep[held] = existing.top(reference[held], quotas[h])
    if keep.sum() != 15:
        raise ValueError('The real-photo experiment uses exactly 15 prompts.')
    return keep


def quantile(errors, confidence):
    sorted_errors = np.sort(errors)
    idx = min(len(errors) - 1, int(np.ceil((len(errors) + 1) * confidence)) - 1)
    val = sorted_errors[idx]
    return float(val) if val < 1. else None


def report(prediction, expected, base, folds, tail, bootstrap):
    errors = np.abs(prediction - expected)
    changes = errors - np.abs(base - expected)
    return {'mae_ml': float(errors.mean()), 'delta_vs_baseline_ml': float(changes.mean()),
            'mape_pct': float(100. * (errors / expected).mean()),
            'paired_ci95_delta_ml': np.quantile(changes[bootstrap].mean(1), [.025, .975]).tolist(),
            'by_fold_delta_ml': [float(changes[folds == h].mean()) for h in np.unique(folds)],
            'tail_mae_ml': float(errors[tail].mean()), 'within_mae_ml': float(errors[~tail].mean()),
            'worsened': int((changes > 1.e-9).sum()), 'improved': int((changes < -1.e-9).sum())}


def simulated(expected, mask, baselines, folds, tail, draws):
    results, ledger = {}, []
    gen = np.random.default_rng(20261130)
    scenario_by_food = gen.uniform(-.20, .20, size=(5000, len(expected)))
    for context, base in baselines.items():
        result = {}
        active = mask[context]
        for technique in MODES:
            curves = adapt(base, expected * (1. + ERR_GRID[:, None]), active, technique)
            true_error = np.abs(curves - expected)
            standard_error = np.abs(base - expected)
            random = adapt(base, expected * (1. + scenario_by_food), active, technique)
            independent_mae = np.abs(random - expected).mean(1)
            in_range = np.abs(ERR_GRID) <= .20 + 1.e-10
            inside_error = true_error[in_range]
            increase = (inside_error - standard_error > 1.e-9).any(0)
            if technique == 'bound-20pct' and increase.any():
                raise ValueError('Bounded measurement must not worsen any volume prediction within the interval.')
            records = {}
            for offset in PROFILES:
                value = expected * (1. + offset)
                prediction = adapt(base, value, active, technique)
                np.testing.assert_array_equal(prediction[~active], base[~active])
                key = f'{offset:+.0%}'
                records[key] = report(prediction, expected, base, folds, tail[context], draws)
                ledger.extend((context, technique, key, p, v) for p, v in zip(prediction, value, strict=True))
            result[technique] = {'by_bias': records, 'grid_worst_common_bias_mae_ml': float(inside_error.mean(1).max()),
                                 'worst_allowed_bias_per_specimen_mae_ml': float(inside_error.max(0).mean()),
                                 'affected_specimens_worsened_by_any_in_bound_bias': int(increase.sum()),
                                 'random_independent_bias_mae_pctiles_ml': np.quantile(independent_mae, [.05, .50, .95]).tolist()}
        results[context] = result
    return results, ledger


def fold_proxy(rows, folds, target, signed_reference, rgb_feature):
    category = np.asarray([r['food_class'] for r in rows])
    classes, compact = np.unique(category, return_inverse=True)
    design = np.column_stack((np.eye(len(classes))[compact], [r['view'] == 'top' for r in rows]))
    areas = np.asarray([[np.prod(existing.source.box(row, key)[2:] - existing.source.box(row, key)[:2])
                         for key in ('food', 'coin')] for row in rows])
    scale = np.log(25. * np.sqrt(areas[:, 0] / areas[:, 1]))
    ratios = np.log(target[:, 0] / target[:, 1])

    def normalized_mass(fit, held, category_readout):
        peers = {name: np.median(ratios[fit[category[fit] == name]]) for name in np.unique(category[fit])}
        return target[held, 1] * np.exp([peers[name] for name in category_readout])

    def proxies(fit, held):
        return {'manual-coin-box': marker.predict(scale[fit], scale[held], target[fit], design[fit], design[held])[:, 0],
                'grams-known-class-density': normalized_mass(fit, held, category[held]),
                'grams-rgb-class-density': normalized_mass(fit, held, rgb.categorize(rgb_feature, category, fit, held))}

    out, tolerance, locked = {}, {}, {}
    for outer in np.unique(folds):
        fit = np.flatnonzero(folds != outer)
        held = np.flatnonzero(folds == outer)
        inner_values = {}
        for inner in np.unique(folds[fit]):
            trained = fit[folds[fit] != inner]
            evaluation = fit[folds[fit] == inner]
            if np.intersect1d(held, np.r_[trained, evaluation]).size:
                raise ValueError('The external calibration cannot consume an outer held specimen.')
            for key, result in proxies(trained, evaluation).items():
                inner_values.setdefault(key, []).extend(np.abs(result / target[evaluation, 0] - 1.))
        locked[str(outer)] = {}
        for key, result in proxies(fit, held).items():
            out.setdefault(key, np.full(len(rows), np.nan))[held] = result
            choices = {f'{level:.0%}': quantile(inner_values[key], level) for level in CALIBRATION}
            locked[str(outer)][key] = {'independently_calibrated_in_fold': len(inner_values[key]), 'relative_error_bounds': choices}
            for level, value in choices.items():
                tolerance.setdefault((key, level), np.full(len(rows), np.nan))[held] = np.nan if value is None else value
    np.testing.assert_allclose(out['manual-coin-box'], signed_reference, rtol=0., atol=1.e-10)
    return out, tolerance, locked


def real_data(folds, expected, baselines, mask, readings, bounds, tail, draws):
    results, ledger = {}, []
    for kind, values in readings.items():
        context = 'rgb-category' if kind.endswith('rgb-class-density') else 'known-category'
        active, base = mask[context], baselines[context]
        errors = np.abs(values - expected)
        stats = {'reference_source': kind, 'baseline': context, 'requested': int(active.sum()),
                 'unfused_reference_all_food_mae_ml': float(errors.mean()),
                 'absolute_relative_error_quantiles': np.quantile(errors / expected, [.5, .8, .9, .95]).tolist(),
                 'reference_at_most_20pct_absolute_bias': int((errors / expected <= .20).sum()),
                 'requested_at_most_20pct_absolute_bias': int((active & (errors / expected <= .20)).sum()),
                 'methods': {}}
        for name in (*MODES, *(f'calibrated-{level:.0%}' for level in CALIBRATION)):
            key = (kind, name.removeprefix('calibrated-'))
            selected = active.copy()
            bound = bounds.get(key)
            if bound is not None:
                selected &= np.isfinite(bound)
                supplied = np.where(np.isfinite(bound), bound, 0.)
            elif name.startswith('bound-'):
                supplied = float(name.split('-')[1].removesuffix('pct')) / 100.
            else:
                supplied = None
            p = adapt(base, values, selected, name, supplied)
            np.testing.assert_array_equal(p[~active], base[~active])
            details = report(p, expected, base, folds, tail[context], draws)
            covered = (errors / expected <= supplied + 1.e-12) & selected if supplied is not None else None
            worsened = np.abs(p - expected) > np.abs(base - expected) + 1.e-9
            if covered is not None and (covered & worsened).any():
                raise ValueError('Volume error worsened inside the supplied real interval.')
            finite = np.isfinite(bound) if bound is not None else np.ones(len(expected), bool)
            details.update({'available_readings_on_request': int(selected.sum()),
                            'covered_requests': (int(covered.sum()) if covered is not None else None),
                            'available_calibrated_intervals_in_cohort': int(finite.sum()) if supplied is not None else None,
                            'covered_in_cohort': (int(((errors / expected <= supplied + 1.e-12) & finite).sum())
                                                  if supplied is not None else None),
                            'changed': int((p != base).sum())})
            stats['methods'][name] = details
            ledger.extend((context, kind, name, p_i, reading, permitted, cover)
                          for p_i, reading, permitted, cover in zip(p, values,
                            np.broadcast_to(supplied if supplied is not None else np.nan, p.shape),
                            covered if covered is not None else np.zeros(len(p), bool), strict=True))
        results[kind] = stats
    return results, ledger


def main():
    rows, folds, y, reference, photo, proof = existing.load_signed()
    ids = [row['specimen_id'] for row in rows]
    category = np.asarray([x['food_class'] for x in rows])
    feature, visual_sha = rgb.extract(rows, proof)
    source = existing.OUTPUT / 'rgb-category-predictions.csv'
    receipt = read_json(existing.OUTPUT / 'rgb-category-results.json')
    if receipt['ledger_sha256'] != sha256(source):
        raise ValueError('The independent RGB-category ledger changed.')
    with source.open(encoding='utf-8', newline='') as handle:
        a = {r['specimen_id']: r for r in csv.DictReader(handle) if r['budget'] == '0.2' and r['noise'] == '0'}
    baseline_rgb = np.array([float(a[key]['original_ml']) for key in ids])
    expected = y[:, 0]
    baselines = {'known-category': reference, 'rgb-category': baseline_rgb}
    predictive_category = np.asarray([a[key]['predicted_class'] for key in ids])
    for h in np.unique(folds):
        fit, held = np.flatnonzero(folds != h), np.flatnonzero(folds == h)
        np.testing.assert_array_equal(rgb.categorize(feature, category, fit, held), predictive_category[held])
    masked = {name: flag(base, folds) for name, base in baselines.items()}
    np.testing.assert_array_equal(masked['rgb-category'], [a[key]['requested'] == 'True' for key in ids])
    tail = {key: np.zeros(len(rows), bool) for key in baselines}
    with (existing.SIGNED / 'predictions.csv').open(encoding='utf-8', newline='') as handle:
        coin = {r['specimen_id']: float(r['coin-box_ml']) for r in csv.DictReader(handle) if float(r['zoom']) == 1.}
    for name, labels in [('known-category', category), ('rgb-category', predictive_category)]:
        for i, label in enumerate(labels):
            others = (folds != folds[i]) & (category == label)
            tail[name][i] = expected[i] > np.quantile(expected[others], .75)
    readings, bounds, fit_lock = fold_proxy(rows, folds, y, np.array([coin[key] for key in ids]), feature)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {**proof, 'source_sha256': sha256(__file__), 'rgb_reference_sha256': sha256(source),
                        'rgb_feature_sha256': visual_sha, 'dataset': '77 distinct ECUSTFD real photos with measured volume and grams',
                        'specimens': ids, 'folds': folds.tolist(), 'budget_count_per_context': 15, 'request_ranking': 'Within each held fold, largest predicted volume; predefined quota.',
                        'outer_training_calibration': fit_lock, 'direct_volume_simulation': 'Multiply measured displacement volume by numerical noise after selecting photos.',
                        'real_readings': 'Known coin size (25 mm by author) and annotated food/marker boxes or original mass times independently fitted median mL/g.',
                        'uses_true_category_for_known_condition_and_only_food_box_for_rgb_condition': True,
                        'historical_test_evaluations': 0})
    draws = existing.source.class_bootstrap(rows)
    simulated_scores, sim = simulated(expected, masked, baselines, folds, tail, draws)
    measures, operational = real_data(folds, expected, baselines, masked, readings, bounds, tail, draws)
    path = OUTPUT / 'held-predictions.csv'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('conditions', 'category_mode', 'reference', 'variant', 'specimen_id', 'fold', 'requested',
                         'truth_ml', 'base_ml', 'reported_value_ml', 'permitted_relative_error', 'truth_in_used_interval', 'predicted_ml'))
        for i, (context, method, key, result, value) in enumerate(sim):
            food = i % len(rows)
            writer.writerow(('simulated', context, key, method, ids[food], folds[food], int(masked[context][food]),
                             expected[food], baselines[context][food], value, '', '', result))
        for i, (context, kind, name, result, observed, tolerance, covered) in enumerate(operational):
            food = i % len(rows)
            writer.writerow(('real-proxy', context, kind, name, ids[food], folds[food], int(masked[context][food]),
                             expected[food], baselines[context][food], observed, tolerance, int(covered), result))
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'held_predictions_sha256': sha256(path),
                     'original': {name: report(base, expected, base, folds, tail[name], draws) for name, base in baselines.items()},
                     'simulated_measured_volume': simulated_scores, 'empirical_actual_measurement_proxies': measures,
                     'historical_test_evaluations': 0})
    print({c: {m: (round(profile['by_bias']['+0%']['mae_ml'], 2), round(profile['worst_allowed_bias_per_specimen_mae_ml'], 2))
               for m, profile in value.items()} for c, value in simulated_scores.items()}, flush=True)
    print({key: {s: (round(v['mae_ml'], 2), v['covered_requests']) for s, v in strategy['methods'].items()}
           for key, strategy in measures.items()}, flush=True)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
