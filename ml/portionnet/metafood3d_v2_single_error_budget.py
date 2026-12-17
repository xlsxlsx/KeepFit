"""Audit physical quantity, energy density, and visual neighbors of locked single-photo outputs."""

from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import rankdata

from . import metafood3d_v2_seed7_moge_capacity as visual
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'portionnet-single-error-budget-v1'
PARENT = ROOT / 'portionnet-single-consensus-gain-v1'
TARGET = .20


def describe(values):
    return {'mean': float(values.mean()), 'median': float(np.median(values)),
            'p90': float(np.quantile(values, .90))}


def factor_panels(data, truth, baseline):
    actual_v, actual_e = np.moveaxis(truth, -1, 0)
    est_v, est_e = np.moveaxis(baseline, -1, 0)
    actual_d, est_d = actual_e / actual_v, est_e / est_v
    v_error = np.log(actual_v / est_v)
    d_error = np.log(actual_d / est_d)

    def correct(volume, density, propagate=True):
        new_v = est_v * np.exp(volume * v_error)
        multiplier = np.exp(density * d_error)
        new_e = est_e * multiplier * (new_v / est_v if propagate else 1.)
        return np.stack((new_v, new_e), axis=-1)

    cases = {'volume_replaced_only': (1., 0., False), 'volume_replaced_and_propagated': (1., 0., True),
             'density_replaced_only': (0., 1., True), 'both_replaced': (1., 1., True)}
    panels = {}
    for name, parts in cases.items():
        out = correct(*parts)
        panels[name] = {'metrics': metrics(data, out, data.val), 'change': paired(data, baseline, out)}

    def score(v, d, propagate=True):
        return metrics(data, correct(v, d, propagate), data.val)['selection_score']

    force = (('same_fraction_both', lambda f: score(f, f)),
             ('volume_propagated', lambda f: score(f, 0.)),
             ('volume_only', lambda f: score(f, 0., False)),
             ('density_only', lambda f: score(0., f)))
    thresholds = {}
    for name, curve in force:
        # The best scalar is checked over a dense grid before a local refinement.
        # Mixing volume and density errors can produce non-monotone energy MAE.
        fractions = np.linspace(0., 1., 1001)
        curve_values = np.array([curve(f) for f in fractions])
        j = curve_values.argmin()
        region = fractions[max(0, j-1)], fractions[min(j+1, len(fractions)-1)]
        minimum = minimize_scalar(curve, bounds=region, method='bounded')
        best = min((curve_values[j], fractions[j]), (minimum.fun, minimum.x))
        crossed = np.flatnonzero(curve_values <= TARGET)
        root = brentq(lambda f: curve(f) - TARGET, fractions[crossed[0]-1], fractions[crossed[0]]) if len(crossed) else None
        thresholds[name] = {'fraction_of_log_error_needed': root, 'best_score': float(best[0]),
                            'best_fraction': float(best[1])}

    # This symmetric split gives an exact identity in kcal before taking absolute values.
    kcal_from_volume = (est_v - actual_v) * (est_d + actual_d) / 2.
    kcal_from_density = (est_d - actual_d) * (est_v + actual_v) / 2.
    np.testing.assert_allclose(kcal_from_volume + kcal_from_density, est_e - actual_e, atol=1.e-8)
    absolute = abs(est_e - actual_e)
    same_direction = kcal_from_volume * kcal_from_density > 0.
    pieces = {'volume_component_mae_kcal': float(abs(kcal_from_volume).mean()),
              'density_component_mae_kcal': float(abs(kcal_from_density).mean()),
              'fraction_opposite_sign': float((kcal_from_volume * kcal_from_density < 0).mean()),
              'same_sign_kcal_mae': float(absolute[same_direction].mean()),
              'opposite_sign_kcal_mae': float(absolute[~same_direction].mean()),
              'energy_cancellation_kcal': float((abs(kcal_from_volume) + abs(kcal_from_density) - absolute).mean())}
    # Average each factor's reduction in both replacement orders.
    start = absolute.mean()
    remaining_after_v = panels['volume_replaced_and_propagated']['metrics']['energy_mae_kcal']
    remaining_after_d = panels['density_replaced_only']['metrics']['energy_mae_kcal']
    pieces['volume_order_averaged_reduction_kcal'] = float((start - remaining_after_v + remaining_after_d) / 2.)
    pieces['density_order_averaged_reduction_kcal'] = float((start - remaining_after_d + remaining_after_v) / 2.)
    grid = [{'volume_log_correction': f, 'density_log_correction': g, 'score': score(f, g)}
            for f in (0., .25, .5, .75, 1.) for g in (0., .25, .5, .75, 1.)]
    return {'truth_replacement': panels, 'log_correction_thresholds': thresholds, 'log_correction_grid': grid,
            'energy_decomposition': pieces}, (kcal_from_volume, kcal_from_density)


def nearest(features, fit, held):
    similarity = None
    for matrix, weight in zip(features, (.5, .25, .25), strict=True):
        center = matrix[fit].mean((0, 1))
        originals = visual.unit(matrix[fit].mean(1) - center)
        query = visual.unit(matrix[held] - center)
        current = weight * (query @ originals.T)
        similarity = current if similarity is None else similarity + current
    index = similarity.argmax(-1)
    return fit[index], np.take_along_axis(similarity, index[..., None], axis=-1)[..., 0]


def neighbor_audit(data, truth, baseline):
    features, _, digest = visual.rgb_inputs(data)
    training_score = np.concatenate([nearest(features, fit, held)[1].ravel() for fit, held in data.folds(7)])
    cutoff = float(np.quantile(training_score, .75))
    donors, sims = nearest(features, data.train, data.val)
    donor_values = data.targets[donors].astype(np.float64)
    d, e = truth[..., 1] / truth[..., 0], donor_values[..., 1] / donor_values[..., 0]
    v = donor_values[..., 0] / truth[..., 0]
    contrast = {'volume_factor': np.maximum(v, 1. / v), 'density_factor': np.maximum(d / e, e / d)}
    groups = {'all': np.ones_like(sims, dtype=bool), 'very_similar': sims >= cutoff,
              'very_similar_same_class': (sims >= cutoff) & (data.classes[donors] == data.classes[data.val, None])}
    errors = abs(baseline - truth)
    levels = {}
    for name, mask in groups.items():
        levels[name] = {'photos': int(mask.sum()), 'foods': int(mask.any(1).sum()),
                        'baseline_mae_ml_kcal': errors[mask].mean(0).tolist(),
                        'factor_ratios': {k: describe(z[mask]) for k,z in contrast.items()},
                        'fraction_at_least_double': {k: float((z[mask] >= 2.).mean()) for k,z in contrast.items()}}
    examples = {}
    for kind, matrix in contrast.items():
        use = np.flatnonzero(groups['very_similar_same_class'].ravel())
        rows = []
        for flat in use[np.argsort(-matrix.ravel()[use])]:
            i, j = np.unravel_index(flat, matrix.shape)
            specimen = data.objects[data.val[i]]['object_id']
            if any(row['food'] == specimen for row in rows):
                continue
            rows.append({'food': specimen, 'neighbor': data.objects[donors[i, j]]['object_id'],
                         'factor': float(matrix[i, j]), 'similarity': float(sims[i, j]),
                         'food_ml_kcal': truth[i, 0].tolist(), 'neighbor_ml_kcal': donor_values[i, j].tolist()})
            if len(rows) == 4:
                break
        examples[kind] = rows
    return {'features_sha256': digest, 'high_similarity_training_cutoff': cutoff,
            'groups': levels, 'examples': examples}


def gap_audit(data, truth, baseline):
    folder = ROOT / 'portionnet-voxel-shell-v1'
    path = folder / 'geometry-evaluation.npz'
    digest = sha256(path)
    if digest != read_json(folder / 'gate-training-lock.json')['geometry_archive_sha256']:
        raise ValueError('The signed scan reconstruction archive changed.')
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['held_ids'], data.val)
        np.testing.assert_array_equal(z['train_ids'], data.train)
        names = z['method'].tolist()
        def gap(geometry, name):
            return 1. - np.exp(geometry[:, names.index(name)] - geometry[:, names.index('convex')])
        groups = {name: (gap(z['train_geometry'], name), gap(z['held_geometry'], name))
                  for name in ('narrow', 'medium', 'wide')}
    actual = truth[:, 0, 0]
    predicted = baseline[..., 0].mean(1)
    error = np.log(predicted / actual)
    draws = np.random.default_rng(17).integers(0, len(actual), (3000, len(actual)))

    def partial(g, err, vol):
        ranked_gap, ranked_error, ranked_volume = rankdata(np.stack((g, err, vol)), axis=1)
        design = np.column_stack((np.ones(len(g)), ranked_volume))
        variables = np.column_stack((ranked_gap, ranked_error))
        residual = variables - design @ np.linalg.lstsq(design, variables, rcond=None)[0]
        return np.corrcoef(residual.T)[0, 1]

    results = {}
    for name, (train, held) in groups.items():
        cut = np.median(train)
        interval = np.quantile([partial(held[d], error[d], actual[d]) for d in draws], (.025, .975))
        masks = {'above_training_median': held > cut, 'at_or_below_training_median': held <= cut}
        results[name] = {'training_cut': float(cut), 'correlation_adjusting_for_true_volume': partial(held, error, actual),
                         'ci95': interval.tolist(), 'groups': {
                             key: {'food_count': int(mask.sum()), 'positive_mean_volume_error_fraction': float(
                                 (predicted[mask] > actual[mask]).mean())} for key, mask in masks.items()}}
    return {'archive_sha256': digest, 'scan_gap_is_geometry_proxy': True, 'results': results}


def error_concentration(data, truth, baseline, split):
    scale = data.targets[data.train].astype(np.float64).mean(0)
    per_food = abs(baseline - truth).mean(1)
    contribution = (per_food / scale).mean(1)
    order = np.argsort(-contribution)
    v, d = split
    group = {}
    for endpoint, label in enumerate(('volume', 'energy')):
        actual = truth[:, 0, endpoint]
        upper = np.array([data.targets[data.train[data.classes[data.train] == c], endpoint].max()
                          for c in data.classes[data.val]])
        q75 = np.quantile(data.targets[data.train, endpoint], .75)
        for subname, mask in (('largest_quartile', actual >= q75), ('past_same_class_max', actual > upper)):
            group[f'{label}_{subname}'] = {'foods': int(mask.sum()), 'mae_ml_kcal': per_food[mask].mean(0).tolist(),
                                          'score_share': float(contribution[mask].sum() / contribution.sum())}
    return {'largest_five_combined_error_share': float(contribution[order[:5]].sum() / contribution.sum()),
            'largest_five': [{'food': data.objects[data.val[i]]['object_id'], 'mae_ml_kcal': per_food[i].tolist(),
                              'signed_energy_from_volume_kcal': float(v[i].mean()),
                              'signed_energy_from_density_kcal': float(d[i].mean())} for i in order[:5]],
            'groups': group}


def main():
    data = Development.load(PREPARED)
    parent = read_json(PARENT / 'results.json')['results']['unit-cap']
    path = PARENT / 'unit-cap-predictions.csv'
    signed = sha256(path)
    if signed != parent['sha256']:
        raise ValueError('The single-image baseline ledger changed.')
    baseline = open_ledger(path, data)
    truth = data.targets[data.val, None].astype(np.float64)
    if (truth <= 0).any() or (baseline <= 0).any():
        raise ValueError('Physical factors and MAE diagnostics require strictly positive quantities.')
    current = metrics(data, baseline, data.val)
    np.testing.assert_allclose(current['selection_score'], parent['metrics']['selection_score'], atol=1.e-12)
    scale = data.targets[data.train].astype(np.float64).mean(0)
    v, e = current['volume_mae_ml'], current['energy_mae_kcal']
    budget = {'volume_mae_at_current_energy': float((2. * TARGET - e/scale[1]) * scale[0]),
              'energy_mae_at_current_volume': float((2. * TARGET - v/scale[0]) * scale[1]),
              'equal_proportional_mae_reduction': float(1. - TARGET / current['selection_score']),
              'energy_mae_at_given_volume_ml': {str(k): float((2. * TARGET - k/scale[0]) * scale[1])
                                                 for k in (30., 35., 40.)}}
    factors, split = factor_panels(data, truth, baseline)
    result = {'dataset': data.fingerprint, 'ledger_sha256': signed, 'source_sha256': sha256(__file__),
              'metrics': current, 'train_mean_ml_kcal': scale.tolist(), 'target_score': TARGET,
              'target_budget': budget, 'factors': factors, 'errors': error_concentration(data, truth, baseline, split),
              'visual_neighbors': neighbor_audit(data, truth, baseline), 'scan_gap': gap_audit(data, truth, baseline),
              'development_labels_only_for_diagnostics': True, 'historical_test_evaluations': 0}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT / 'results.json', result)
    print('Target budget', budget, 'truth replacement', {k: v['metrics']['selection_score'] for k,v in factors[
        'truth_replacement'].items()}, 'correction thresholds', factors['log_correction_thresholds'], flush=True)


if __name__ == '__main__':
    main()
