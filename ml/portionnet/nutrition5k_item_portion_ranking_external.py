"""Measure frozen same-class portion ordering and gram errors on off-pilot images."""

import argparse
import itertools
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_item_context_external import CLASS_IDS, CLASS_INDEX, EPOCH, REFERENCE, WIDTH, encode_rgb, equal_weights
from .nutrition5k_item_weight import ITEM_MIN_G, SEEDS, head
from .nutrition5k_pilot_data import OUT, ROOT
from .nutrition5k_unchanged_pairs import source_snapshots, timestamp


MANIFEST = Path('research/portionnet/item-rank-external-v1/manifest.json')
PREVIOUS_EXTERNAL = Path('research/portionnet/item-context-external-v1/frozen-selection.json')
RUN = Path('models/portionnet/runs/nutrition5k-item-portion-ranking-v1')
ARMS = ('whole_rgb', 'whole_rgb_rank', 'whole_rgb_diff')
SIDES = ('low', 'high')
MIN_GAP_G = 20.
MIN_RATIO = 1.25
MIN_TARGET_SHARE = .70
TIE_TOLERANCE_G = 1e-6


def read_frozen(path):
    document = read_json(path)
    assert document['fingerprint'] == fingerprint({k: v for k, v in document.items() if k != 'fingerprint'}), path
    assert all(sha256(source) == hash_value for source, hash_value in document.get('sources_sha256', {}).items()), path
    return document


def read_cohort(manifest_path):
    manifest = read_frozen(manifest_path)
    plan_path = manifest_path.with_name('frozen-selection.json')
    plan = read_frozen(plan_path)
    image_lock_path = manifest_path.with_name('image-lock.json')
    image_lock = read_json(image_lock_path)
    assert any(Path(source).resolve() == image_lock_path.resolve() for source in manifest['sources_sha256'])
    assert manifest['selection_fingerprint'] == image_lock['selection_fingerprint'] == plan['fingerprint']
    by_id = {row['pair_id']: row for row in plan['rows']}
    assert len(by_id) == len(plan['rows']) == len(manifest['rows'])
    assert set(by_id) == {row['pair_id'] for row in manifest['rows']}
    assert all(all(row[key] == value for key, value in by_id[row['pair_id']].items()) for row in manifest['rows'])

    pilot = read_frozen(OUT / 'dataset.json')
    prior = read_frozen(PREVIOUS_EXTERNAL)
    unavailable_dates = {row['date_group'] for row in pilot['rows'] + prior['rows']}
    rules = plan['rules']
    assert rules['selection_is_independent_of_prediction'] and rules['global_unique_endpoint_dates']
    assert set(rules['excluded_capture_dates']) == unavailable_dates
    assert (rules['min_weight_g'], rules['minimum_pair_gap_g'], rules['minimum_high_low_ratio'],
            rules['minimum_dominant_ingredient_weight_share']) == (ITEM_MIN_G, MIN_GAP_G, MIN_RATIO, MIN_TARGET_SHARE)
    assert Counter(row['class_key'] for row in plan['rows']) == dict.fromkeys(CLASS_INDEX, rules['pairs_per_class'])
    planned_dates = {row[f'{side}_date_group'] for row in plan['rows'] for side in SIDES}
    assert len(planned_dates) == 2 * len(plan['rows']), 'The frozen selected pairs reuse a capture date.'
    unavailable_dishes = {row['dish_id'] for row in pilot['rows']}
    unavailable_dishes.update(row[f'{side}_dish_id'] for row in prior['rows'] for side in ('before', 'after'))
    split_paths = [ROOT / name for name in ('depth_train_ids.txt', 'depth_test_ids.txt', 'rgb_test_ids.txt')]
    train, depth_test, rgb_test = (set(path.read_text(encoding='utf-8').split()) for path in split_paths)
    wanted = {row[f'{side}_dish_id'] for row in plan['rows'] for side in SIDES}
    assert len(wanted) == 2 * len(plan['rows']), 'The frozen selected pairs reuse a dish.'
    assert wanted == set(image_lock['endpoints'])
    assert wanted <= train and not wanted & (depth_test | rgb_test | unavailable_dishes)
    source = ROOT / 'dish_metadata_cafe1.csv'
    assert sha256(source) == pilot['sources'][source.name]
    _, records = source_snapshots(wanted)

    status_counts = Counter()
    checked, frames = [], {}
    for row in manifest['rows']:
        status = row['review_status']
        assert status in ('confirmed', 'excluded', 'pending') and row['confirmed'] is (status == 'confirmed')
        status_counts[status] += 1
        assert row['split'] == 'external_dev' and row['class_key'] in CLASS_INDEX
        weights, dates, shares = [], [], []
        for side in SIDES:
            dish = row[f'{side}_dish_id']
            expected_rgb = image_lock['endpoints'][dish]
            assert all(row[f'{side}_{field}'] == value for field, value in expected_rgb.items())
            capture_date = datetime.fromtimestamp(timestamp(dish), timezone.utc).date().isoformat()
            assert capture_date == row[f'{side}_date_group'] and capture_date not in unavailable_dates
            total, ingredients = records[dish]
            ids = {ingredient_id for ingredient_id in ingredients
                   if int(ingredient_id.rsplit('_', 1)[1]) in CLASS_IDS[row['class_key']]}
            assert ids == {row['target_ingredient_id']}
            mass = sum(ingredients[ingredient_id][1] for ingredient_id in ids)
            assert float(mass) == row[f'{side}_weight_g'] and mass >= ITEM_MIN_G and total > 0
            assert float(total) == row[f'{side}_plate_weight_g']
            weights.append(float(mass))
            dates.append(capture_date)
            shares.append(float(mass / total))
            assert math.isclose(shares[-1], row[f'{side}_target_plate_share'], rel_tol=0, abs_tol=1e-8)
            assert shares[-1] >= MIN_TARGET_SHARE - 1e-8
            if status == 'confirmed':
                path, digest = Path(row[f'{side}_rgb_path']), row[f'{side}_rgb_sha256']
                assert sha256(path) == digest, path
                frames[dish] = (path, digest)
        assert dates[0] != dates[1]
        assert weights[1] - weights[0] >= MIN_GAP_G - 1e-8
        assert weights[1] / weights[0] >= MIN_RATIO - 1e-8
        assert math.isclose(weights[1] - weights[0], row['gap_g'], rel_tol=0, abs_tol=1e-8)
        assert math.isclose(weights[1] / weights[0], row['high_low_ratio'], rel_tol=0, abs_tol=1e-8)
        if status == 'confirmed':
            checked.append({**row, 'verified_low_item_share': shares[0], 'verified_high_item_share': shares[1]})
    if not checked or status_counts['pending']:
        raise ValueError('Complete all external pair reviews before evaluating, with at least one confirmed pair.')
    assert len({digest for _, digest in frames.values()}) == len(frames), 'A confirmed RGB is reused.'
    date_endpoints = Counter(row[f'{side}_date_group'] for row in checked for side in SIDES)
    coverage = {'confirmed_pairs': len(checked), 'frames': len(frames), 'independent_capture_dates': len(date_endpoints),
                'review_status': dict(status_counts), 'pairs_by_class': dict(Counter(r['class_key'] for r in checked)),
                'endpoints_by_date': dict(sorted(date_endpoints.items())),
                'min_endpoint_target_mass_share': min(r[f'verified_{side}_item_share'] for r in checked for side in SIDES)}
    provenance = {'pilot_fingerprint': pilot['fingerprint'], 'manifest_sha256': sha256(manifest_path),
                  'frozen_selection_sha256': sha256(plan_path), 'prior_external_selection_sha256': sha256(PREVIOUS_EXTERNAL),
                  'image_lock_sha256': sha256(image_lock_path),
                  'scale_metadata_sha256': sha256(source), 'split_sha256': {path.name: sha256(path) for path in split_paths}}
    return checked, frames, coverage, provenance


def load_checkpoints(run_dir, pilot_fingerprint):
    config = read_json(run_dir / 'config.json')
    assert config['dataset_fingerprint'] == pilot_fingerprint and config['official_test_evaluations'] == 0
    assert set(config['arms']) == set(ARMS) and tuple(config['seeds']) == SEEDS and config['epochs'] == EPOCH
    stamp = fingerprint(config)
    trials, digests = {}, {}
    for arm, seed in itertools.product(ARMS, SEEDS):
        path = run_dir / f'{arm}-seed{seed}.pt'
        record = torch.load(path, map_location='cpu', weights_only=True)
        assert (record['arm'], record['seed'], record['epoch']) == (arm, seed, EPOCH)
        assert record['config_fingerprint'] == stamp
        center, scale = record['mean'], record['scale']
        assert center.shape == scale.shape == (WIDTH,) and torch.isfinite(center).all()
        assert torch.isfinite(scale).all() and (scale > 0).all()
        medians = record['training_class_medians_g']
        assert set(medians) == set(CLASS_INDEX) and all(math.isfinite(w) and w >= ITEM_MIN_G for w in medians.values())
        model = head(WIDTH).eval().requires_grad_(False)
        model.load_state_dict(record['weight'])
        trials[arm, seed] = (model, center, scale, medians)
        digests[path.name] = sha256(path)
    _, reference_center, reference_scale, reference_medians = trials[ARMS[0], SEEDS[0]]
    for _, center, scale, medians in trials.values():
        assert medians == reference_medians
        assert torch.equal(center, reference_center) and torch.equal(scale, reference_scale)
    return trials, reference_medians, digests, stamp


def predict(rows, features, trials, medians):
    inputs = torch.stack([features[row[f'{side}_dish_id']] for row in rows for side in SIDES])
    labels = torch.tensor([CLASS_INDEX[row['class_key']] for row in rows for side in SIDES])
    median = np.array([medians[row['class_key']] for row in rows for side in SIDES])
    median_log = torch.log1p(torch.tensor(median, dtype=torch.float32))
    results = {REFERENCE: np.broadcast_to(median.reshape(-1, 2), (len(SEEDS), len(rows), 2))}
    with torch.inference_mode():
        for arm in ARMS:
            predictions = []
            for seed in SEEDS:
                model, center, scale, _ = trials[arm, seed]
                residual = model((inputs - center) / scale).gather(1, labels[:, None]).squeeze(1)
                grams = torch.expm1(residual + median_log).clamp_min(0)
                predictions.append(grams.reshape(-1, 2).numpy().astype(np.float64))
            results[arm] = np.stack(predictions)
            assert np.isfinite(results[arm]).all()
    return results


def metric_arrays(prediction, truth):
    errors = prediction - truth[None, :, :]
    predicted_gap = prediction[:, :, 1] - prediction[:, :, 0]
    true_gap = truth[:, 1] - truth[:, 0]
    gap_error = predicted_gap - true_gap[None, :]
    ties = np.abs(predicted_gap) <= TIE_TOLERANCE_G
    absolute = np.abs(errors)
    return {'direction_score': (predicted_gap > TIE_TOLERANCE_G) + .5 * ties,
            'tie_fraction': ties.astype(float), 'predicted_gap_g': predicted_gap,
            'signed_gap_error_g': gap_error, 'gap_mae_g': np.abs(gap_error),
            'gap_magnitude_mae_g': np.abs(np.abs(predicted_gap) - true_gap[None, :]),
            'joint_endpoint_mae_g': absolute.mean(axis=2), 'low_endpoint_mae_g': absolute[:, :, 0],
            'high_endpoint_mae_g': absolute[:, :, 1], 'low_endpoint_bias_g': errors[:, :, 0],
            'high_endpoint_bias_g': errors[:, :, 1]}


def measures(values):
    return {'mean': float(values.mean()), 'by_seed': dict(zip(SEEDS, values.tolist()))}


def summarize(arrays, weights):
    grouped = {arm: {key: values @ weights for key, values in metrics.items()} for arm, metrics in arrays.items()}
    paired = {}
    for baseline, change in itertools.combinations(ARMS, 2):
        pair = {}
        for key in ('direction_score', 'gap_mae_g', 'gap_magnitude_mae_g', 'joint_endpoint_mae_g'):
            if key == 'direction_score':
                values = grouped[change][key] - grouped[baseline][key]
            else:
                values = grouped[baseline][key] - grouped[change][key]
            pair[key] = {**measures(values), 'improved_seeds': int((values > 1e-8).sum())}
        paired[f'{change}_vs_{baseline}'] = pair
    return {'n_pairs': int(np.count_nonzero(weights)),
            'metrics_by_arm': {arm: {key: measures(values) for key, values in metrics.items()}
                               for arm, metrics in grouped.items()}, 'paired_improvements': paired}


def evaluate(args):
    rows, frames, coverage, provenance = read_cohort(args.manifest)
    if args.check_only:
        print(json.dumps(coverage, ensure_ascii=False))
        return
    if not (args.run / 'summary.json').is_file():
        raise FileNotFoundError('Finish the matched training run before evaluating frozen checkpoints.')
    torch.set_num_threads(args.threads)
    trials, medians, checkpoint_sha, stamp = load_checkpoints(args.run, provenance['pilot_fingerprint'])
    features, encoder_sha = encode_rgb(frames)
    measured = np.array([[row[f'{side}_weight_g'] for side in SIDES] for row in rows])
    predictions = predict(rows, features, trials, medians)
    arrays = {arm: metric_arrays(values, measured) for arm, values in predictions.items()}
    classes = np.array([row['class_key'] for row in rows])
    dates = np.array([[row[f'{side}_date_group'] for side in SIDES] for row in rows])
    date_masks = {name: dates == name for name in sorted(set(dates.flat))}
    date_weights = {name: mask.any(axis=1) / mask.any(axis=1).sum() for name, mask in date_masks.items()}
    date_summary = {}
    for name, mask in date_masks.items():
        endpoint_errors = {arm: measures(np.abs(values - measured)[..., mask].mean(axis=1))
                           for arm, values in predictions.items()}
        date_summary[name] = {**summarize(arrays, date_weights[name]), 'n_local_endpoints': int(mask.sum()),
                              'local_endpoint_mae_g': endpoint_errors}
    groups = {'pair_equal': summarize(arrays, np.ones(len(rows)) / len(rows)),
              'class_macro': summarize(arrays, equal_weights(classes)),
              'capture_date_equal': summarize(arrays, np.mean(list(date_weights.values()), axis=0))}
    details = []
    for index, row in enumerate(rows):
        fields = ('pair_id', 'class_key', 'target_ingredient_id', 'low_dish_id', 'high_dish_id', 'low_date_group',
                  'high_date_group', 'low_weight_g', 'high_weight_g', 'verified_low_item_share', 'verified_high_item_share')
        details.append({**{key: row[key] for key in fields},
                        'true_gap_g': float(measured[index, 1] - measured[index, 0]),
                        'prediction_g': {arm: dict(zip(SEEDS, values[:, index, :].tolist()))
                                         for arm, values in predictions.items()}})
    payload = {
        'scope': ('Frozen CPU inference under known food classes on a manually reviewed development subset '
                  'from Cafe1 dates excluded from both previous cohorts.'),
        'metrics': ('Gap uses heavier endpoint minus lighter endpoint in measured order. Signed gap error is '
                    'predicted gap minus measured gap, and gap MAE takes its absolute value. Gap magnitude MAE '
                    'ignores the predicted sign. Direction ties receive half credit. Joint endpoint MAE equally weights '
                    'the two measured items. Paired improvements are positive when the comparison arm is better.'),
        'date_aggregation': ('Each capture date averages pairs that contain an endpoint from that date. Every pair '
                             'spans two dates. For a date, local endpoint MAE uses only photographs from that date.'),
        'limits': 'Selection favors a marked scale difference and a dominant visible target. This is not an end-to-end test.',
        'epoch': EPOCH, 'seeds': SEEDS, 'official_test_evaluations': 0, 'coverage': coverage,
        'provenance': {**provenance, 'training_config_fingerprint': stamp, 'checkpoint_sha256': checkpoint_sha,
                       'encoder_sha256': encoder_sha, 'evaluator_sha256': sha256(Path(__file__))},
        'groups': groups,
        'per_class': {key: summarize(arrays, (classes == key) / (classes == key).sum()) for key in sorted(set(classes))},
        'per_capture_date': date_summary, 'prediction_frame_order': list(SIDES), 'rows': details,
    }
    output = args.output or (args.run / 'external-ranking-summary.json')
    atomic_json(output, payload)
    key_metrics = ('direction_score', 'signed_gap_error_g', 'gap_mae_g', 'gap_magnitude_mae_g',
                   'joint_endpoint_mae_g', 'low_endpoint_mae_g', 'high_endpoint_mae_g')
    print(json.dumps({'coverage': coverage, 'pair_equal': {arm: {key: metrics[key]['mean'] for key in key_metrics}
                                                          for arm, metrics in groups['pair_equal']['metrics_by_arm'].items()}},
                     ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--check-only', action='store_true', help='Verify external sources and disjointness without loading models.')
    evaluate(parser.parse_args())
