"""Audit fixed multi-view ledgers by specimen and the choice of starting image."""

import argparse
import csv
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_data import ARCHIVE
from .metafood3d_v2_phase11_multiview import OUTPUT as PAIR_RESEARCH, verify_order
from .metafood3d_v2_selective_view_next import OUTPUT as SELECTIVE_RESEARCH
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-multiview-sampling-audit-v1')
BASELINES = {
    'single': 'single',
    'two-offset-10': 'plain-average-10',
    'three-offset-7-13': 'three-distinct-views',
    'all-20': 'all-20-views',
}
TRIALS = 20000
TARGET = 25.0
NUMERICAL_TOLERANCE = 1e-10
REGULAR_CAPTURE = {4: (0, 5, 10, 15), 5: (0, 4, 8, 12, 16)}


def audit_capture(data):
    ecust = Path('data/prepared/ecustfd-resized-author-v1')
    with (ecust / 'selected-single-view.csv').open(newline='', encoding='utf-8') as stream:
        selected_ecust = list(csv.DictReader(stream))
    ecust_views = read_json(ecust / 'views.json')
    views_by_pair = {}
    for row in ecust_views:
        key = row['specimen_id'], row['pair_index']
        views_by_pair.setdefault(key, set()).add(row['view'])
    with ZipFile(ARCHIVE) as archive:
        archive_extensions = dict(Counter(PurePosixPath(item.filename).suffix.lower()
                                          for item in archive.infolist() if not item.is_dir()))
        samples = [data.objects[i] for i in data.val[[0, len(data.val) // 2, -1]]]
        metadata = []
        for item in samples:
            records = set()
            for member in item['views']:
                with archive.open(member) as stream, Image.open(stream) as image:
                    records.add(tuple((key, image.info.get(key)) for key in ('File', 'Frame', 'Camera', 'Scene')))
            metadata.append({'specimen': item['object_id'], 'sampled_images': len(item['views']),
                             'values': [dict(record) for record in sorted(records, key=repr)]})
    nutrition5k_pilot = Path('data/raw/nutrition5k-pilot/imagery')
    return {
        'archive_extensions': archive_extensions,
        'png_metadata_samples': metadata,
        'frame_ids': [i * 10 for i in range(VIEWS)],
        'calibrated_yaw_and_elevation_available_in_tested_inputs': False,
        'ecustfd_selected_similar_category_rows': len(selected_ecust),
        'ecustfd_selected_same_specimen_pairs': sum(n > 1 for n in Counter(
            row['specimen_id'] for row in selected_ecust).values()),
        'ecustfd_raw_parsed_top_side_pairs': sum({'top', 'side'} <= v for v in views_by_pair.values()),
        'ecustfd_energy_is_measured_per_specimen': False,
        'nutrition5k_pilot_rgb_images': sum(1 for _ in nutrition5k_pilot.rglob('rgb.png')),
        'nutrition5k_pilot_local_side_videos': sum(1 for _ in nutrition5k_pilot.rglob('*.mp4')),
    }


def summarize(data, values, previous_errors, fixed_draws, sampled_objects, sampled_views):
    truth = data.targets[data.val].astype(np.float64)
    train_targets = data.targets[data.train].astype(np.float64)
    scale = train_targets.mean(0)
    absolute_error = np.abs(values - truth[:, None, :])
    scores = 100 * (absolute_error / scale).mean(2)
    per_object = scores.mean(1)
    per_start = scores.mean(0)
    fixed_simulation = scores[np.arange(len(per_object))[None, :], fixed_draws].mean(1)
    mixed_simulation = scores[sampled_objects, sampled_views].mean(1)
    error_change = (scores - previous_errors).mean(1)
    leave_one_out = (per_object.sum() - per_object) / (len(per_object) - 1)
    largest = np.argmax(truth, axis=0)
    class_maximum = np.array([train_targets[data.classes[data.train] == data.classes[i]].max(0)
                              for i in data.val])
    above = truth > class_maximum
    tail = {}
    for j, field in enumerate(('volume', 'energy')):
        tail[field] = {
            'objects': int(above[:, j].sum()),
            'above_training_class_max_mae': float(absolute_error[above[:, j], :, j].mean()),
            'at_or_below_training_class_max_mae': float(absolute_error[~above[:, j], :, j].mean()),
        }
    return {
        'score_pct': float(per_object.mean()),
        'mae_ml_kcal': absolute_error.mean((0, 1)).tolist(),
        'score_by_starting_slot_pct': per_start.tolist(),
        'starting_slots_under_25': int((per_start < TARGET).sum()),
        'fixed_specimen_one_start_score_95_range_pct': np.quantile(fixed_simulation, [.025, .975]).tolist(),
        'fixed_specimen_one_start_share_under_25': float((fixed_simulation < TARGET).mean()),
        'bootstrapped_specimen_and_start_score_95_interval_pct': np.quantile(mixed_simulation, [.025, .975]).tolist(),
        'paired_specimen_delta_ci95_pp': np.quantile(error_change[sampled_objects].mean(1), [.025, .975]).tolist(),
        'specimens_improved': int((error_change < -NUMERICAL_TOLERANCE).sum()),
        'specimens_worsened': int((error_change > NUMERICAL_TOLERANCE).sum()),
        'leave_one_specimen_score_minmax_pct': [float(leave_one_out.min()), float(leave_one_out.max())],
        'leave_one_specimen_cases_under_25': int((leave_one_out < TARGET).sum()),
        'largest_volume_removed_score_pct': float(leave_one_out[largest[0]]),
        'largest_energy_removed_score_pct': float(leave_one_out[largest[1]]),
        'among_worst_specimens': [
            {'object_id': data.objects[data.val[i]]['object_id'], 'score_pct': float(per_object[i]),
             'paired_delta_pp': float(error_change[i]), 'truth_ml_kcal': truth[i].tolist(),
             'mean_prediction_ml_kcal': values[i].mean(0).tolist()}
            for i in np.argsort(-per_object)[:5]
        ],
        'above_category_maximum': tail,
    }


def compare_equal_spread_to_random(single, truth, scale, starts, rng):
    objects = np.arange(len(truth))[None, :, None]
    offsets = np.arange(1, VIEWS)
    simulations = {count: np.empty(len(starts)) for count in REGULAR_CAPTURE}
    for start in range(0, len(starts), 500):
        rows = slice(start, start + 500)
        first = starts[rows, :, None]
        draws = rng.random((*first.shape[:2], len(offsets)))
        random_offsets = offsets[np.argsort(draws, axis=2)[..., :max(REGULAR_CAPTURE) - 1]]
        for count, scores in simulations.items():
            photographed = np.concatenate((first, (first + random_offsets[..., :count - 1]) % VIEWS), axis=2)
            prediction = single[objects, photographed].mean(2)
            scores[rows] = 100 * (np.abs(prediction - truth) / scale).mean((1, 2))

    def measure(scores):
        return {'mean_score_pct': float(scores.mean()), 'share_under_25': float((scores < TARGET).mean()),
                'central_95_pct': np.quantile(scores, [.025, .975]).tolist()}

    result = {}
    for count, regular_offsets in REGULAR_CAPTURE.items():
        photographed = (starts[..., None] + regular_offsets) % VIEWS
        prediction = single[objects, photographed].mean(2)
        scores = 100 * (np.abs(prediction - truth) / scale).mean((1, 2))
        uncertain = simulations[count]
        result[str(count)] = {'regular_offsets': regular_offsets, 'regular': measure(scores),
                             'random': measure(uncertain),
                             'regular_minus_random_score_pp': float((scores - uncertain).mean())}
    return result


def run(extra_ledgers, output):
    data = Development.load(PREPARED)
    verify_order(data)
    old_results = read_json(PAIR_RESEARCH / 'results.json')
    source = PAIR_RESEARCH / 'predictions.npz'
    if old_results['prediction_archive_sha256'] != sha256(source):
        raise ValueError('Original multi-view prediction archive changed.')
    with np.load(source, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['objects'], data.val)
        np.testing.assert_array_equal(archive['views'], data.view_indices[data.val])
        ledgers = {name: archive[key] for name, key in BASELINES.items()}
    selective = SELECTIVE_RESEARCH / 'training-threshold-0.3.csv'
    ledgers['selective-two'] = open_ledger(selective, data)
    for count, offsets in REGULAR_CAPTURE.items():
        photographed = (np.arange(VIEWS)[:, None] + offsets) % VIEWS
        ledgers[f'regular-{count}'] = ledgers['single'][:, photographed].mean(2)
    sources = {str(source): sha256(source), str(selective): sha256(selective)}
    for entry in extra_ledgers:
        name, filename = entry.split('=', maxsplit=1)
        if not name or name in ledgers:
            raise ValueError(f'Duplicate or empty ledger name: {name!r}')
        path = Path(filename)
        ledgers[name] = open_ledger(path, data)
        sources[str(path)] = sha256(path)

    rng = np.random.default_rng(24981)
    shape = TRIALS, len(data.val)
    fixed_draws = rng.integers(VIEWS, size=shape)
    sampled_objects = rng.integers(len(data.val), size=shape)
    sampled_views = rng.integers(VIEWS, size=shape)
    train_mean = data.targets[data.train].astype(np.float64).mean(0)
    previous_errors = 100 * (np.abs(ledgers['single'] - data.targets[data.val, None]) / train_mean).mean(2)
    result = {}
    for name, values in ledgers.items():
        result[name] = summarize(data, values, previous_errors, fixed_draws, sampled_objects, sampled_views)
        if name in BASELINES:
            expected = old_results['results'][BASELINES[name]]['metrics']['selection_score'] * 100
            np.testing.assert_allclose(expected, result[name]['score_pct'], atol=NUMERICAL_TOLERANCE, rtol=0)
    guidance = compare_equal_spread_to_random(ledgers['single'], data.targets[data.val], train_mean, fixed_draws, rng)
    audit = {'dataset': data.fingerprint, 'sources_sha256': sources, 'training_reference_ml_kcal': train_mean.tolist(),
             'specimens': len(data.val), 'classes': int(len(np.unique(data.classes[data.val]))),
             'trials_of_one_start_per_specimen': TRIALS, 'target_pct': TARGET,
             'historical_test_evaluations': 0, 'capture_audit': audit_capture(data), 'rules': result,
             'equal_spread_vs_random_capture_arithmetic_fusion': guidance}
    atomic_json(output / 'results.json', audit)
    for name, row in result.items():
        starts = row['score_by_starting_slot_pct']
        print(f"{name:<26} {row['score_pct']:6.3f}% starts={min(starts):.3f}..{max(starts):.3f}% "
              f"pass={row['starting_slots_under_25']}/20 "
              f"random={row['fixed_specimen_one_start_share_under_25']:.1%}", flush=True)
    for count, row in guidance.items():
        print(f"{count}-view guidance regular={row['regular']['share_under_25']:.1%} "
              f"random={row['random']['share_under_25']:.1%}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--ledger', action='append', default=[], help='Extra locked ledger in NAME=PATH format.')
    args = parser.parse_args()
    run(args.ledger, args.output)
