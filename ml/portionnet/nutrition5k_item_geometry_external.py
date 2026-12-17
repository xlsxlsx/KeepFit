"""Score frozen RGB-only students on the reused Nutrition5k portion-pair development set."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_item_portion_ranking_external import (
    CLASS_INDEX, EPOCH, MANIFEST, REFERENCE, SIDES, WIDTH, encode_rgb, equal_weights, metric_arrays,
    read_cohort,
)
from .nutrition5k_item_weight import ITEM_MIN_G, SEEDS, head


RUN = Path('models/portionnet/runs/nutrition5k-item-geometry-distill-v1')
ARMS = ('whole_rgb', 'student_kd_footprint', 'student_kd_shuffled', 'student_kd_geometry')
LOWER_IS_BETTER = ('joint_endpoint_mae_g', 'low_endpoint_mae_g', 'high_endpoint_mae_g',
                   'gap_mae_g', 'gap_magnitude_mae_g')


def load_students(run, pilot_fingerprint):
    if not (run / 'summary.json').is_file():
        raise FileNotFoundError('The matched run summary must be saved before frozen external evaluation.')
    config = read_json(run / 'config.json')
    assert config['dataset_fingerprint'] == pilot_fingerprint
    assert (tuple(config['seeds']), config['epochs'], config['official_test_evaluations']) == (SEEDS, EPOCH, 0)
    stamp = fingerprint(config)
    trials, hashes = {}, {}
    for arm, seed in itertools.product(ARMS, SEEDS):
        path = run / f'{arm}-seed{seed}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        assert (checkpoint['arm'], checkpoint['seed'], checkpoint['epoch']) == (arm, seed, EPOCH)
        assert checkpoint['config_fingerprint'] == stamp
        center, scale = checkpoint['mean'], checkpoint['scale']
        assert center.shape == scale.shape == (WIDTH,) and torch.isfinite(center).all()
        assert torch.isfinite(scale).all() and (scale > 0).all()
        medians = checkpoint['training_class_medians_g']
        assert set(medians) == set(CLASS_INDEX)
        assert all(math.isfinite(grams) and grams >= ITEM_MIN_G for grams in medians.values())
        model = head(WIDTH).eval().requires_grad_(False)
        model.load_state_dict(checkpoint['weight'])
        trials[arm, seed] = model, center, scale, medians
        hashes[path.name] = sha256(path)
    _, matched_center, matched_scale, matched_medians = trials[ARMS[0], SEEDS[0]]
    for _, center, scale, medians in trials.values():
        assert torch.equal(center, matched_center) and torch.equal(scale, matched_scale)
        assert medians == matched_medians
    return trials, matched_medians, hashes, stamp


def predict_pairs(rows, rgb, students, medians):
    tensor = torch.stack([rgb[row[f'{side}_dish_id']] for row in rows for side in SIDES])
    assert tensor.shape == (2 * len(rows), WIDTH) and torch.isfinite(tensor).all()
    assert not torch.count_nonzero(tensor[:, 1280:])
    class_ids = torch.tensor([CLASS_INDEX[row['class_key']] for row in rows for _ in SIDES])
    prior_g = np.array([medians[row['class_key']] for row in rows for _ in SIDES])
    prior_log = torch.log1p(torch.tensor(prior_g, dtype=torch.float32))
    predictions = {REFERENCE: np.broadcast_to(prior_g.reshape(-1, 2), (len(SEEDS), len(rows), 2))}
    with torch.inference_mode():
        for arm in ARMS:
            seeds = []
            for seed in SEEDS:
                model, center, scale, _ = students[arm, seed]
                residual = model((tensor - center) / scale).gather(1, class_ids[:, None]).squeeze(1)
                grams = torch.expm1(residual + prior_log).clamp_min(0)
                seeds.append(grams.reshape(-1, 2).numpy().astype(np.float64))
            predictions[arm] = np.stack(seeds)
            assert np.isfinite(predictions[arm]).all()
    return predictions


def describe_runs(values):
    return {'mean': float(values.mean()), 'by_seed': dict(zip(SEEDS, values.tolist()))}


def describe_group(metrics, weights):
    pooled = {arm: {name: values @ weights for name, values in scores.items()} for arm, scores in metrics.items()}
    comparisons = {}
    for before, after in itertools.combinations(ARMS, 2):
        improvements = {'direction_score': pooled[after]['direction_score'] - pooled[before]['direction_score']}
        improvements.update({key: pooled[before][key] - pooled[after][key] for key in LOWER_IS_BETTER})
        comparisons[f'{after}_vs_{before}'] = {
            key: {**describe_runs(values), 'improved_seeds': int((values > 1e-8).sum()),
                  'worsened_seeds': int((values < -1e-8).sum())}
            for key, values in improvements.items()
        }
    return {'n_pairs': int(np.count_nonzero(weights)),
            'metrics_by_arm': {arm: {name: describe_runs(values) for name, values in scores.items()}
                               for arm, scores in pooled.items()},
            'paired_improvements': comparisons}


def evaluate(args):
    rows, frames, coverage, provenance = read_cohort(args.manifest)
    torch.set_num_threads(args.threads)
    students, medians, checkpoint_hashes, stamp = load_students(args.run, provenance['pilot_fingerprint'])
    features, encoder_hashes = encode_rgb(frames)
    predictions = predict_pairs(rows, features, students, medians)
    truth = np.array([[row[f'{side}_weight_g'] for side in SIDES] for row in rows])
    metrics = {arm: {**metric_arrays(grams, truth), 'predicted_gap_magnitude_g': np.abs(grams[:, :, 1] - grams[:, :, 0])}
               for arm, grams in predictions.items()}
    classes = np.array([row['class_key'] for row in rows])
    dates = np.array([[row[f'{side}_date_group'] for side in SIDES] for row in rows])
    date_weights = {}
    date_endpoints = {}
    for date in sorted(set(dates.flat)):
        mask = dates == date
        includes_pair = mask.any(axis=1)
        date_weights[date] = includes_pair / includes_pair.sum()
        date_endpoints[date] = {
            arm: describe_runs(np.abs(grams - truth)[..., mask].mean(axis=1)) for arm, grams in predictions.items()
        }
    groups = {
        'pair_equal': describe_group(metrics, np.ones(len(rows)) / len(rows)),
        'class_macro': describe_group(metrics, equal_weights(classes)),
        'capture_date_equal': describe_group(metrics, np.mean(list(date_weights.values()), axis=0)),
    }
    pair_rows = []
    for index, row in enumerate(rows):
        pair_rows.append({
            'pair_id': row['pair_id'], 'class_key': row['class_key'],
            'endpoints': [{key: row[f'{side}_{key}'] for key in ('dish_id', 'date_group', 'weight_g')} for side in SIDES],
            'true_gap_g': float(truth[index, 1] - truth[index, 0]),
            'prediction_g': {arm: dict(zip(SEEDS, grams[:, index, :].tolist())) for arm, grams in predictions.items()},
        })
    output = args.output or (args.run / 'external-rgb-student-summary.json')
    payload = {
        'scope': ('Frozen RGB-only inference with known item classes. The visually reviewed Cafe1 ranking cohort was '
                  'evaluated in the previous study and is reused for external development diagnostics.'),
        'inputs': 'One full RGB photograph and the target class per estimate. No geometry or item region is read.',
        'units': ('Direction ties receive half credit. Signed gap error is predicted heavier-minus-lighter minus the '
                  'measured gap. Gap MAE takes its absolute value. Gap magnitude MAE ignores the predicted sign. '
                  'Each pair gives equal weight to both endpoints in joint MAE. Positive paired improvements favor the second arm.'),
        'epoch': EPOCH, 'seeds': SEEDS, 'coverage': coverage, 'official_test_evaluations': 0,
        'provenance': {**provenance, 'training_config_fingerprint': stamp, 'checkpoint_sha256': checkpoint_hashes,
                       'encoder_sha256': encoder_hashes, 'evaluator_sha256': sha256(Path(__file__))},
        'groups': groups,
        'per_class': {key: describe_group(metrics, (classes == key) / (classes == key).sum()) for key in sorted(set(classes))},
        'local_endpoint_mae_g_by_capture_date': date_endpoints,
        'prediction_frame_order': list(SIDES), 'rows': pair_rows,
    }
    atomic_json(output, payload)
    keys = ('direction_score', 'signed_gap_error_g', 'gap_mae_g', 'gap_magnitude_mae_g', 'joint_endpoint_mae_g')
    print(json.dumps({'coverage': coverage, 'pair_equal': {arm: {key: values[key]['mean'] for key in keys}
                                                           for arm, values in groups['pair_equal']['metrics_by_arm'].items()}},
                     ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    evaluate(parser.parse_args())
