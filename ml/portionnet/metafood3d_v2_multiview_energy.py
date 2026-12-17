"""Compare which extra RGB views help estimate grams, kcal/g, and total kcal."""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_seed7_depthpro_compare as features
from . import metafood3d_v2_seed7_irclip_compare as recipe
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_shell_mass_recipe import workbook
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'portionnet-multiview-energy-v1'
SINGLE = ROOT / 'portionnet-disjoint-density-guard-v1/trained-predictions.csv'
TRIPLE = ROOT / 'portionnet-multiview-retrieval-v1/0-6-13-predictions.csv'
OFFSETS = (0, 6, 13)
SEEDS = (7, 53)
PENALTIES = (.03, .15, .75, 3.)
ENDPOINTS = ('mass_g', 'kcal_per_g', 'direct_kcal')


def group(values, offsets=OFFSETS):
    slots = (np.arange(VIEWS)[:, None] + offsets) % VIEWS
    return values[:, slots]


def inputs(data):
    (rgb, outline, geometry), proof = features.inputs(data)
    ir, stamp = recipe.verify_features(data, recipe.IR_FEATURES, 768, ['recipe_crop'])
    physical = [outline[..., :16], geometry[..., [10, 15, 16, 17, 18, 19, 20]]]
    semantic = [features.common.unit(x) for x in [*rgb, *ir]]
    return semantic, physical, {**proof, 'irclip_sha256': stamp['sha256']}


def make_kernels(assets, fit, held):
    """Build kernels for per-image readouts and for joint descriptors from three images."""
    semantic, physical, _ = assets
    size = len(fit)
    visual_fit = np.zeros((2, size, size))
    visual_query = np.zeros((2, len(held) * VIEWS, size))
    for x, share in zip(semantic, (.30, .15, .10, .45), strict=True):
        center = x[fit].mean((0, 1))
        train, query = x[fit] - center, x[held] - center
        for i, (a, b) in enumerate(((train, query), (group(train).mean(2), group(query).mean(2)))):
            unit = features.common.unit
            anchor = unit(unit(a).mean(1))
            point = unit(b.reshape(len(held) * VIEWS, -1))
            for kernels, cosine in ((visual_fit, anchor @ anchor.T), (visual_query, point @ anchor.T)):
                kernels[i] += share * (cosine + np.exp(3. * (cosine - 1.)))

    geom_fit = np.zeros_like(visual_fit)
    geom_query = np.zeros_like(visual_query)
    for x in physical:
        center = np.median(x[fit], axis=(0, 1))
        spread = x[fit].std((0, 1)).clip(.025)
        train = ((x[fit] - center) / spread).clip(-5., 5.)
        query = ((x[held] - center) / spread).clip(-5., 5.)
        for i, (a, b) in enumerate(((train, query), (group(train).mean(2), group(query).mean(2)))):
            anchor = a.mean(1)
            point = b.reshape(len(held) * VIEWS, -1)
            for kernels, values in ((geom_fit, anchor), (geom_query, point)):
                dot = values @ anchor.T / anchor.shape[-1]
                gap = np.maximum(0., np.square(values).mean(1, keepdims=True)
                                 + np.square(anchor).mean(1) - 2. * dot)
                kernels[i] += .5 * (.25 * dot + np.exp(-.65 * gap))

    # Grams use appearance and physical size, kcal/g uses appearance,
    # and the direct kcal control sees the same inputs as the grams head.
    return (.65 * visual_fit + .35 * geom_fit, .65 * visual_query + .35 * geom_query,
            visual_fit, visual_query)


def predict(kernels, targets, penalties, codes=None):
    gram, cross, semantic_fit, semantic_cross = kernels
    logged = np.log(targets)
    center = logged.mean(0)
    bounds = logged.min(0), logged.max(0)
    result = np.empty((2, cross.shape[1] // VIEWS, VIEWS, len(ENDPOINTS)))
    code_predictions = None
    if codes is not None:
        code_names, memberships = np.unique(codes, return_inverse=True)
        membership = np.eye(len(code_names))[memberships]
        code_predictions = []
    for i in range(2):
        systems = [(gram[i], cross[i], (0, 2)), (semantic_fit[i], semantic_cross[i], (1,))]
        for fit_kernel, query_kernel, fields in systems:
            for j in fields:
                system = fit_kernel + penalties[j] * np.eye(len(targets))
                chol = cho_factor(system, check_finite=False)
                values = center[j] + query_kernel @ cho_solve(chol, logged[:, j] - center[j], check_finite=False)
                result[i, ..., j] = np.exp(values.clip(bounds[0][j], bounds[1][j])).reshape(-1, VIEWS)
                if j == 1 and codes is not None:
                    scores = query_kernel @ cho_solve(chol, membership, check_finite=False)
                    code_predictions.append(code_names[scores.argmax(1)].reshape(-1, VIEWS))
    return result, code_predictions


def targets_from(table):
    grams, _, kcal = table[:, :3].T
    return np.column_stack((grams, kcal / grams, kcal))


def fit_folds(data, assets, targets):
    all_errors = []
    all_folds = []
    for seed in SEEDS:
        errors = np.full((len(PENALTIES), 2, len(data.train), len(ENDPOINTS)), np.nan)
        folds = []
        for fit, held in data.folds(seed):
            if np.intersect1d(fit, held).size:
                raise ValueError('The readout fit and held specimens overlap.')
            f, h = (np.searchsorted(data.train, ids) for ids in (fit, held))
            kernels = make_kernels(assets, fit, held)
            for p, penalty in enumerate(PENALTIES):
                estimate, _ = predict(kernels, targets[f], (penalty,) * len(ENDPOINTS))
                errors[p][:, h] = np.abs(estimate - targets[h, None]).mean(2)
            folds.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'Seed {seed}, fold {len(folds)} completed.', flush=True)
        if not np.isfinite(errors).all():
            raise ValueError('Incomplete held-specimen predictions.')
        all_errors.append(errors)
        all_folds.append(folds)
    errors = np.stack(all_errors)
    # The same regularization is used on single and triple readouts for each endpoint.
    chosen = errors.mean((0, 2, 3)).argmin(0)
    return {'penalties': [PENALTIES[j] for j in chosen],
            'penalties_tested': list(PENALTIES),
            'oof_mae_by_seed_penalty_view_count_and_endpoint': errors.mean(3).tolist(),
            'folds': all_folds}


def arms(prediction):
    single, triple = prediction
    m1, d1, k1 = single.transpose(2, 0, 1)
    m3, d3, k3 = triple.transpose(2, 0, 1)
    ma, da = group(m1).mean(2), group(d1).mean(2)
    return {
        'one_view': (m1, d1, m1 * d1),
        'average_three_independent': (ma, da, group(m1 * d1).mean(2)),
        'three_mass_only': (m3, d1, m3 * d1),
        'three_density_only': (m1, d3, m1 * d3),
        'three_both': (m3, d3, m3 * d3),
        'direct_one_view': (None, None, k1),
        'direct_average_three': (None, None, group(k1).mean(2)),
        'direct_three': (None, None, k3),
    }


def comparison(values, base, draw):
    delta = (np.abs(values) - np.abs(base)).mean(1)
    strongest = int(delta.argmin())
    return {'delta_kcal': float(delta.mean()),
            'ci95_kcal': np.quantile(delta[draw].mean(1), (.025, .975)).tolist(),
            'without_largest_win_delta_kcal': float(np.delete(delta, strongest).mean()),
            'largest_win_object_row': strongest,
            'better_tied_worse_objects': [int((delta < 0.).sum()), int((delta == 0.).sum()), int((delta > 0.).sum())]}


def evaluate(data, prediction, code_predictions, truth, codes, train, train_codes):
    output = arms(prediction)
    incumbent = open_ledger(SINGLE, data)
    old_triple = open_ledger(TRIPLE, data)
    averaged_incumbent = group(incumbent).mean(2)
    output.update({
        'current_single': (None, None, incumbent[..., 1]),
        'current_single_average_three': (None, None, averaged_incumbent[..., 1]),
        'historical_three': (None, None, old_triple[..., 1]),
    })
    grams, density, kcal = truth.T[..., None]
    high = truth[:, 2] >= np.quantile(train[:, 2], .75)
    low = truth[:, 2] <= np.quantile(train[:, 2], .25)
    seen = np.isin(codes, train_codes)
    draw = np.random.default_rng(67).integers(len(data.val), size=(10000, len(data.val)))
    base = output['one_view'][2] - kcal
    average = output['average_three_independent'][2] - kcal
    strong = output['current_single_average_three'][2] - kcal
    scores = {}
    for name, (m, d, e) in output.items():
        diff = e - kcal
        report = {'kcal_mae': float(np.abs(diff).mean()),
                  'kcal_mape_pct': float((np.abs(diff) / kcal).mean() * 100),
                  'high_kcal_mae': float(np.abs(diff[high]).mean()),
                  'low_kcal_mae': float(np.abs(diff[low]).mean()),
                  'high_kcal_signed_bias': float(diff[high].mean()),
                  'kcal_vs_factorized_single': comparison(diff, base, draw),
                  'kcal_vs_factorized_average': comparison(diff, average, draw),
                  'kcal_vs_current_average': comparison(diff, strong, draw),
                  'score_with_fixed_existing_three_view_volume': metrics(
                      data, np.stack((old_triple[..., 0], e), axis=-1), data.val)}
        if m is not None:
            report.update(grams_mae=float(np.abs(m - grams).mean()),
                          density_mae_kcal_g=float(np.abs(d - density).mean()),
                          kcal_with_true_grams_mae=float(np.abs(grams * d - kcal).mean()),
                          kcal_with_true_density_mae=float(np.abs(m * density - kcal).mean()),
                          log_mass_density_error_correlation=float(np.corrcoef(
                              np.log(m / grams).ravel(), np.log(d / density).ravel())[0, 1]))
        scores[name] = report
    labels = {'seen_objects': int(seen.sum()), 'high_kcal_objects': int(high.sum()),
              'low_kcal_objects': int(low.sum())}
    for name, pred in zip(('single', 'triple'), code_predictions, strict=True):
        correct = pred == codes[:, None]
        labels[name] = {'fndds_exact_accuracy': float(correct.mean()),
                        'fndds_known_code_accuracy': float(correct[seen].mean())}
    return output, scores, labels


def write_predictions(data, truth, values, predictions):
    rows = []
    for i, object_id in enumerate(data.val):
        record = data.objects[object_id]
        for j, view in enumerate(record['views']):
            views = [record['views'][(j + offset) % VIEWS] for offset in OFFSETS]
            row = {'object_id': record['object_id'], 'first_rgb': view, 'second_rgb': views[1], 'third_rgb': views[2],
                   **dict(zip(('true_g', 'true_kcal_per_g', 'true_kcal'), truth[i], strict=True)),
                   'single_recipe_code': predictions[0][i, j], 'triple_recipe_code': predictions[1][i, j]}
            for name, (mass, density, energy) in values.items():
                if mass is not None:
                    row[f'{name}_g'] = mass[i, j]
                    row[f'{name}_kcal_per_g'] = density[i, j]
                row[f'{name}_kcal'] = energy[i, j]
            rows.append(row)
    path = OUTPUT / 'development-predictions.csv'
    save_csv(path, rows)
    return sha256(path)


def run(stage):
    data = Development.load(PREPARED)
    assets = inputs(data)
    train_table, codes, workbook_hash = workbook(data, data.train)
    train = targets_from(train_table)
    lock = OUTPUT / 'training-lock.json'
    proof = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
             'inputs': assets[-1], 'workbook_sha256': workbook_hash,
             'offsets': list(OFFSETS), 'seeds': list(SEEDS),
             'historical_test_evaluations': 0}
    if stage == 'train':
        result = fit_folds(data, assets, train)
        atomic_json(lock, {**proof, **result, 'development_labels_used_in_choice': 0})
        return
    spec = read_json(lock)
    if any(spec[k] != v for k, v in proof.items()):
        raise ValueError('Experiment inputs diverged from the training lock.')
    triple_hash = sha256(TRIPLE)
    single_hash = sha256(SINGLE)
    if (triple_hash != read_json(TRIPLE.with_name('results.json'))['scores']['0-6-13']['ledger_sha256']
            or single_hash != read_json(SINGLE.with_name('results.json'))['development']['trained']['ledger']):
        raise ValueError('A reference prediction ledger was modified.')
    development_table, development_codes, _ = workbook(data, data.val)
    truth = targets_from(development_table)
    forecasts, predicted_codes = predict(make_kernels(assets, data.train, data.val), train, spec['penalties'], codes)
    values, scores, labels = evaluate(data, forecasts, predicted_codes, truth, development_codes, train, codes)
    ledger = write_predictions(data, truth, values, predicted_codes)
    atomic_json(OUTPUT / 'results.json', {**proof, 'single_reference_sha256': single_hash,
                'triple_reference_sha256': triple_hash, 'training_lock_sha256': sha256(lock),
                'development_predictions_sha256': ledger, 'scores': scores, 'groups_and_recipe_accuracy': labels})
    for name, row in scores.items():
        print(f'{name}: {row["kcal_mae"]:.3f} kcal, {row["kcal_mape_pct"]:.2f}% MAPE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
