"""Repeat the selective ECUSTFD weighing experiment with categories read from RGB."""

import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_selective_external as fitment
from .common import atomic_json, read_json, sha256


FEATURES = Path('research/portionnet/metafood3d-v2-seed7-ecustfd-rgb-v1')


def extract(data, receipts):
    archive = FEATURES / 'external-features.npz'
    lock = read_json(FEATURES / 'training-lock.json')
    if (lock['external_features_sha256'] != sha256(archive) or
            receipts['manifest_sha256'] != lock['sources'][r'data\prepared\ecustfd-resized-author-v1\selected-single-view.csv']):
        raise ValueError('The RGB encoder cache uses a different cohort.')
    with np.load(archive, allow_pickle=False) as contents:
        np.testing.assert_array_equal(contents['ids'], [item['specimen_id'] for item in data])
        x = contents['features'].astype(np.float64)
    return x, sha256(archive)


def categorize(x, names, fit, held):
    center = x[fit].mean(0)
    a, b = [x[i] - center for i in (fit, held)]
    a, b = [t / np.linalg.norm(t, axis=1, keepdims=True).clip(1.e-6) for t in (a, b)]
    classes, encoded = np.unique(names[fit], return_inverse=True)

    def kernel(left, right):
        similarity = (left @ right.T).clip(-1., 1.)
        return .50 * similarity + .50 * np.exp(4. * (similarity - 1.))

    labels = np.eye(len(classes))[encoded]
    coeff = np.linalg.solve(kernel(a, a) + .20 * np.eye(len(a)), labels)
    return classes[(kernel(b, a) @ coeff).argmax(1)]


def noisy(reading, scenario):
    if scenario.startswith('round'):
        q = int(scenario.removeprefix('round'))
        return (np.round(reading / q) * q).clip(1.)
    return reading * (1. + float(scenario))


def run():
    rows, folds, truth, authored, _, receipts = fitment.load_signed()
    x, digest = extract(rows, receipts)
    names = np.asarray([r['food_class'] for r in rows])
    known_lock = fitment.OUTPUT / 'training-lock.json'
    known_results = read_json(fitment.OUTPUT / 'results.json')
    original_csv = fitment.OUTPUT / 'held-predictions.csv'
    if known_results['training_lock_sha256'] != sha256(known_lock) or known_results['ledger_sha256'] != sha256(original_csv):
        raise ValueError('The prior known-category comparison changed.')
    fallback, categories, factor = np.full(len(x), np.nan), np.full_like(names, ''), np.full(len(x), np.nan)
    masks = {budget: np.zeros(len(x), bool) for budget in fitment.BUDGETS}
    for fold in np.unique(folds):
        fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        categories[held] = categorize(x, names, fit, held)
        for i in held:
            peers = fit[names[fit] == categories[i]]
            fallback[i] = np.median(truth[peers, 0])
            factor[i] = np.exp(np.median(np.log(truth[peers, 0] / truth[peers, 1])))
        for budget in fitment.BUDGETS:
            masks[budget][held] = fitment.top(fallback[held], fitment.quotas(folds, budget)[fold])
    if not (np.isfinite(fallback) & np.isfinite(factor)).all():
        raise ValueError('Every original specimen must have held-fold RGB category and density.')
    errors = np.abs(fallback - truth[:, 0])
    draws = fitment.source.class_bootstrap(rows)
    positive = truth[:, 0]

    def summarize(prediction):
        absolute = np.abs(positive - prediction)
        change = absolute - errors
        return {'mae_ml': float(absolute.mean()), 'mape_pct': float((absolute / positive).mean() * 100.),
                'delta_ml': float(change.mean()), 'paired_ci95_delta_ml': np.quantile(change[draws].mean(1), (.025, .975)).tolist(),
                'fold_delta_ml': [float(change[folds == fold].mean()) for fold in np.unique(folds)]}

    conditions = ('0', '-.05', '.05', '-.10', '.10', 'round10', 'round25')
    detail, all_readings, signed = {}, {}, []
    audited = {'known_author_category_volume_mae_ml': float(np.abs(authored - positive).mean()),
               'predicted_category': summarize(fallback), 'matched_predicted_category_accuracy_pct': float(100 * (categories == names).mean()),
               'total_correct_categories': int((categories == names).sum()), 'specimens': len(rows),
               'fold_category_accuracy_pct': [float((categories[folds == i] == names[folds == i]).mean() * 100.) for i in np.unique(folds)]}
    for noise in conditions:
        all_readings[noise] = summarize(factor * noisy(truth[:, 1], noise))
    for budget, mask in masks.items():
        by_condition = {}
        for noise in conditions:
            corrected = np.where(mask, factor * noisy(truth[:, 1], noise), fallback)
            np.testing.assert_array_equal(corrected[~mask], fallback[~mask])
            by_condition[noise] = summarize(corrected)
            for i in range(len(rows)):
                signed.append({'specimen_id': rows[i]['specimen_id'], 'fold': int(folds[i]), 'known_class': names[i],
                               'predicted_class': categories[i], 'requested': bool(mask[i]), 'noise': noise, 'budget': budget,
                               'original_ml': fallback[i], 'updated_ml': corrected[i], 'truth_ml': positive[i]})
        detail[str(budget)] = {'requested': int(mask.sum()), 'condition': by_condition}
    output = fitment.OUTPUT / 'rgb-category-predictions.csv'
    fitment.source.write_csv(output, signed)
    atomic_json(fitment.OUTPUT / 'rgb-category-results.json', {**receipts, 'external_rgb_features_sha256': digest,
                'previous_lock_sha256': sha256(known_lock), 'ledger_sha256': sha256(output), 'source_sha256': sha256(__file__),
                'cohort_and_accuracy': audited, 'uses_annotated_food_box': True, 'all_foods_measured': all_readings,
                'selective': detail, 'historical_metafood_test_evaluations': 0})
    print(audited, flush=True)
    print({key: row['condition']['0'] for key, row in detail.items()}, flush=True)


if __name__ == '__main__':
    run()
