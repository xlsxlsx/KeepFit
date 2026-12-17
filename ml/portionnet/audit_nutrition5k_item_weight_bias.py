"""Audit archived epoch-50 item estimates against the original scale labels."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import atomic_json, sha256


RUN = Path('models/portionnet/runs/nutrition5k-item-weight-v1')
PILOT = Path('data/prepared/nutrition5k-pilot-v1/dataset.json')
SOURCE = Path('data/raw/nutrition5k-pilot/dish_metadata_cafe1.csv')
OUTPUT = Path('research/portionnet/item-weight-v1/epoch50-bias-audit.json')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_source_masses(dishes, lookup):
    masses = {}
    with SOURCE.open(encoding='utf-8', newline='') as handle:
        for row in csv.reader(handle):
            dish_id = row[0]
            if dish_id not in dishes:
                continue
            if dish_id in masses or (len(row) - 6) % 7:
                raise ValueError(f'Duplicate dish or invalid ingredient fields: {dish_id}')
            by_class = defaultdict(float)
            for offset in range(6, len(row), 7):
                item_id = int(row[offset].rsplit('_', 1)[-1])
                grams = float(row[offset + 2])
                assert np.isfinite(grams) and grams >= 0
                if item_id in lookup:
                    by_class[lookup[item_id]] += grams
            masses[dish_id] = by_class
    assert set(masses) == set(dishes)
    return masses


def describe(rows, seeds):
    if not rows:
        return {'n_item_observations': 0}
    errors = np.asarray([[row['prediction_g'][str(seed)] - row['truth_g'] for seed in seeds] for row in rows])
    reference = np.asarray([row['train_median_g'] - row['truth_g'] for row in rows])
    return {
        'n_item_observations': len(rows),
        'n_dish_records': len({row['dish_id'] for row in rows}),
        'n_capture_dates': len({row['capture_date'] for row in rows}),
        'mean_truth_g': float(np.mean([row['truth_g'] for row in rows])),
        'model_mae_g': float(np.abs(errors).mean()),
        'model_signed_bias_g': float(errors.mean()),
        'median_baseline_mae_g': float(np.abs(reference).mean()),
        'median_baseline_signed_bias_g': float(reference.mean()),
        'model_mae_by_seed_g': {str(seed): float(np.abs(errors[:, j]).mean()) for j, seed in enumerate(seeds)},
        'model_bias_by_seed_g': {str(seed): float(errors[:, j].mean()) for j, seed in enumerate(seeds)},
    }


def run():
    config = read_json(RUN / 'config.json')
    data = read_json(PILOT)
    assert config['dataset_fingerprint'] == data['fingerprint']
    source_hash = sha256(SOURCE)
    assert data['sources'][SOURCE.name] == source_hash
    dishes = {row['dish_id']: row for row in data['rows']}
    assert len(dishes) == 120
    date_sets = {split: {row['date_group'] for row in dishes.values() if row['split'] == split} for split in ('train', 'val')}
    assert not date_sets['train'] & date_sets['val']
    lookup = {item: group['key'] for group in config['classes'] for item in group['ingredient_ids']}
    masses = read_source_masses(dishes, lookup)
    cut = config['minimum_supervised_grams']
    support = {}
    for group in config['classes']:
        key = group['key']
        train = [masses[dish_id][key] for dish_id, row in dishes.items() if row['split'] == 'train' and masses[dish_id][key] >= cut]
        assert train
        support[key] = {
            'name': group['name'], 'n_train_items': len(train), 'n_distinct_train_grams': len(set(train)),
            'train_min_g': min(train), 'train_median_g': float(np.median(train)), 'train_q3_g': float(np.quantile(train, .75)),
            'train_max_g': max(train),
        }

    seeds = config['seeds']
    predictions = {}
    known = {(dish_id, key) for dish_id, row in dishes.items() if row['split'] == 'val' for key in support}
    for seed in seeds:
        seed_predictions = {}
        with (RUN / f'seed{seed}' / 'validation-predictions.csv').open(encoding='utf-8', newline='') as handle:
            for row in csv.DictReader(handle):
                dish_id, key = row['dish_id'], row['class']
                pair = dish_id, key
                assert pair not in seed_predictions and pair in known
                assert np.isclose(float(row['true_grams']), masses[dish_id][key], atol=1e-5, rtol=0)
                assert (row['ignored'] == 'True') == (0 < masses[dish_id][key] < cut)
                prediction = float(row['predicted_grams_if_selected'])
                assert np.isfinite(prediction) and prediction >= 0
                seed_predictions[pair] = prediction
        assert set(seed_predictions) == known
        predictions[str(seed)] = seed_predictions

    positives = []
    for dish_id, key in sorted(known):
        truth = masses[dish_id][key]
        if truth < cut:
            continue
        train = support[key]
        predicted = {str(seed): predictions[str(seed)][dish_id, key] for seed in seeds}
        errors = np.asarray(list(predicted.values())) - truth
        positives.append({
            'dish_id': dish_id, 'food_key': key, 'food_name': train['name'], 'capture_date': dishes[dish_id]['date_group'],
            'truth_g': truth, 'prediction_g': predicted, 'train_median_g': train['train_median_g'], 'train_q3_g': train['train_q3_g'],
            'train_max_g': train['train_max_g'], 'mean_absolute_error_g': float(np.abs(errors).mean()),
            'mean_signed_error_g': float(errors.mean()),
        })

    overall = describe(positives, seeds)
    previous = read_json(RUN / 'summary.json')['records']
    for seed in seeds:
        assert np.isclose(overall['model_mae_by_seed_g'][str(seed)], previous[str(seed)]['oracle_class_weight_mae_g'], atol=1e-4, rtol=0)
        assert np.isclose(overall['median_baseline_mae_g'], previous[str(seed)]['oracle_class_median_mae_g'], atol=1e-4, rtol=0)
    classes = {key: {**train, **describe([row for row in positives if row['food_key'] == key], seeds)} for key, train in support.items()}
    groups = {}
    for name, selected in (
        ('at_or_below_train_median', [row for row in positives if row['truth_g'] <= row['train_median_g']]),
        ('above_train_median', [row for row in positives if row['truth_g'] > row['train_median_g']]),
        ('at_or_below_train_q3', [row for row in positives if row['truth_g'] <= row['train_q3_g']]),
        ('above_train_q3', [row for row in positives if row['truth_g'] > row['train_q3_g']]),
        ('above_train_max', [row for row in positives if row['truth_g'] > row['train_max_g']]),
    ):
        groups[name] = describe(selected, seeds)
    dates = {day: describe([row for row in positives if row['capture_date'] == day], seeds) for day in sorted(date_sets['val'])}
    outliers = sorted(positives, key=lambda row: row['mean_absolute_error_g'], reverse=True)
    total_error = sum(row['mean_absolute_error_g'] for row in positives)
    heavy = [row for row in positives if row['truth_g'] > row['train_q3_g']]
    heavy_outliers = [row for row in outliers if row['truth_g'] > row['train_q3_g']][:2]
    heavy_error = sum(row['mean_absolute_error_g'] for row in heavy)
    near_repeat = defaultdict(list)
    for row in positives:
        key = (row['capture_date'], row['food_key'], round(row['truth_g'], 4))
        near_repeat[key].append(row['dish_id'])
    payload = {
        'scope': 'Archived epoch 50, known true classes, 3 runs on the same validation records; no selection or filtering by predicted class.',
        'units': 'Grams; bias is prediction minus weighed label. Model scores average over seed-level errors, not the error of ensemble predictions.',
        'label_source_sha256': source_hash, 'dataset_fingerprint': data['fingerprint'], 'seeds': seeds,
        'split_sizes': {split: sum(row['split'] == split for row in dishes.values()) for split in ('train', 'val')},
        'overall': overall, 'per_class': classes, 'portion_groups': groups, 'per_date': dates,
        'top_two_absolute_error_share': sum(row['mean_absolute_error_g'] for row in outliers[:2]) / total_error,
        'heavy_outlier_sensitivity': {
            'top_two_absolute_error_share': sum(row['mean_absolute_error_g'] for row in heavy_outliers) / heavy_error if heavy_error else None,
            'excluded_dish_food': [[row['dish_id'], row['food_key']] for row in heavy_outliers],
            'remaining_above_q3': describe([row for row in heavy if row not in heavy_outliers], seeds),
        },
        'same_date_class_mass_repeats': [
            {'capture_date': day, 'food_key': key, 'truth_g': grams, 'dish_ids': ids}
            for (day, key, grams), ids in sorted(near_repeat.items()) if len(ids) > 1
        ],
        'per_item_sorted_by_absolute_error': outliers,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT, payload)
    print(json.dumps({'overall': overall, 'portion_groups': groups, 'per_date': dates, 'top2': outliers[:2]}, ensure_ascii=False))


if __name__ == '__main__':
    run()
