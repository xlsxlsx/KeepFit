"""Independently recompute held-out metrics and object-level comparisons."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, fingerprint, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_followup import METRICS, RUNS, STUDY

TARGETS = ('volume_ml', 'energy_kcal')
OBJECT_METRICS = ('volume_mae_ml', 'energy_mae_kcal', 'volume_mape_pct', 'energy_mape_pct',
                  'top1_known_classes', 'volume_bias_ml', 'energy_bias_kcal')
MODES = ('rgb', 'multimodal')
CONTINUATION = 'continuation'
LOWER_WEIGHT = 'lower_classification_weight'


def read_predictions(path, expected, known_labels):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected) or {row['rgb_member'] for row in rows} != set(expected):
        raise ValueError(f'Prediction CSV does not cover the exact expected views: {path}')
    by_object = defaultdict(list)
    truth, predictions, correct = [], [], []
    for row in rows:
        source = expected[row['rgb_member']]
        if (row['object_id'] != source['object_id'] or row['class_name'] != source['class_name'] or
                row['predicted_class'] not in known_labels):
            raise ValueError(f'Prediction identity mismatch: {row["rgb_member"]}')
        actual = [float(row[f'true_{key}']) for key in TARGETS]
        predicted = [float(row[key]) for key in TARGETS]
        if not np.allclose(actual, source['targets'], atol=1e-6, rtol=1e-6) or not np.isfinite(predicted).all():
            raise ValueError(f'Invalid prediction or target: {row["rgb_member"]}')
        by_object[row['object_id']].append(len(truth))
        truth.append(actual)
        predictions.append(predicted)
        correct.append(row['class_name'] == row['predicted_class'])
    truth, predictions, correct = (np.asarray(x) for x in (truth, predictions, correct))
    error = predictions - truth
    denominator = np.square(truth - truth.mean(0)).sum(0)
    metrics = {'top1_known_classes': float(correct.mean()), 'count': len(rows), 'objects': len(by_object)}
    for index, (name, unit) in enumerate((('volume', 'ml'), ('energy', 'kcal'))):
        positive = truth[:, index] > 0
        delta = error[:, index]
        metrics.update({f'{name}_mae_{unit}': float(np.abs(delta).mean()),
                        f'{name}_mape_pct': float(100 * (np.abs(delta[positive]) / truth[positive, index]).mean()),
                        f'{name}_mape_count': int(positive.sum()),
                        f'{name}_rmse_{unit}': float(np.sqrt(np.square(delta).mean())),
                        f'{name}_bias_{unit}': float(delta.mean()),
                        f'{name}_r2': float(1 - np.square(delta).sum() / denominator[index])})
    objects = []
    for identity, indices in sorted(by_object.items()):
        target, delta = truth[indices[0]], error[indices]
        mae = np.abs(delta).mean(0)
        objects.append({'object_id': identity, 'class_name': rows[indices[0]]['class_name'], 'views': len(indices),
                        'true_volume_ml': target[0].item(), 'true_energy_kcal': target[1].item(),
                        'volume_mae_ml': mae[0].item(), 'energy_mae_kcal': mae[1].item(),
                        'volume_mape_pct': float(100 * mae[0] / target[0]) if target[0] > 0 else None,
                        'energy_mape_pct': float(100 * mae[1] / target[1]) if target[1] > 0 else None,
                        'top1_known_classes': float(correct[indices].mean()),
                        'volume_bias_ml': float(delta[:, 0].mean()), 'energy_bias_kcal': float(delta[:, 1].mean())})
    return metrics, objects


def match_metrics(calculated, recorded, path):
    for key, value in calculated.items():
        if not math.isclose(value, recorded[key], abs_tol=1e-8, rel_tol=1e-9):
            raise ValueError(f'Metric mismatch for {key} in {path}: {value} vs {recorded[key]}')


def verify_checkpoint(path, expected_sha256):
    checkpoint_hash = sha256(path)
    if expected_sha256 and checkpoint_hash != expected_sha256:
        raise ValueError(f'Checkpoint hash mismatch: {path}')
    return {'path': path.resolve().as_posix(), 'sha256': checkpoint_hash, 'bytes': path.stat().st_size}


def verify_history(path, epochs, stamp, best_epoch, updates, fine_tune):
    history = read_json(path / 'history.json')
    if ([row['epoch'] for row in history] != list(range(1, epochs + 1)) or
            sum(row['training']['optimizer_updates'] for row in history) != updates or
            any(row['training']['batches'] != {'rgb_and_point_cloud': 399, 'rgb_only': 171} for row in history)):
        raise ValueError(f'Incomplete or incompatible training history: {path}')
    selected = min(history, key=lambda row: row['validation_rgb_only']['selection_score'])
    if selected['epoch'] != best_epoch:
        raise ValueError(f'Validation-selected epoch does not match: {path}')
    last = path / 'last.pt'
    state = torch.load(last, map_location='cpu', weights_only=True)
    schedule = state['scheduler' if fine_tune else 'schedule']
    if (state['config_fingerprint'] != stamp or state['history'] != history or state['best_epoch'] != best_epoch or
            schedule['last_epoch'] != updates or state['micro_step'] != 570 * epochs or not state['optimizer']['state'] or
            'random_state' not in state):
        raise ValueError(f'Resume checkpoint does not match training history: {last}')
    return verify_checkpoint(last, None)


def compare_objects(objects, first, second, draws):
    seeds = sorted(objects[first])
    if seeds != sorted(objects[second]):
        raise ValueError('Unpaired seed sets.')
    result = {}
    for metric in OBJECT_METRICS:
        paired = []
        for seed in seeds:
            a, b = objects[first][seed], objects[second][seed]
            if len(a) != len(b) or any(x['object_id'] != y['object_id'] for x, y in zip(a, b, strict=True)):
                raise ValueError('Unpaired test objects.')
            paired.append([x[metric] - y[metric] if x[metric] is not None and y[metric] is not None else np.nan
                           for x, y in zip(a, b, strict=True)])
        values = np.mean(paired, axis=0)
        boot = np.nanmean(values[draws], axis=1)
        result[metric] = {'difference': float(np.nanmean(values)),
                          'interval_95': np.quantile(boot, [0.025, 0.975]).tolist(),
                          'per_seed_differences': np.nanmean(paired, axis=1).tolist()}
    return result


def quartile_results(data, objects):
    training = np.asarray([row['targets'] for row in data['objects'] if row['split'] == 'train'])
    thresholds = np.quantile(training, [.25, .50, .75], axis=0)
    rows = []
    for (arm, mode), by_seed in objects.items():
        for index, (target, unit) in enumerate((('volume', 'ml'), ('energy', 'kcal'))):
            key = f'{target}_{unit}'
            for quartile in range(4):
                groups = [[row for row in values if np.searchsorted(thresholds[:, index], row['true_' + key],
                                                                    side='right') == quartile]
                          for values in by_seed.values()]
                n = len(groups[0])
                if not n:
                    continue
                rows.append({'arm': arm, 'input': mode, 'target': target, 'quartile': quartile + 1, 'objects': n,
                             'unit': unit, 'mean_absolute_error': statistics.mean(row[f'{target}_mae_{unit}']
                                                                                 for group in groups for row in group),
                             'mean_signed_error': statistics.mean(row[f'{target}_bias_{unit}']
                                                                               for group in groups for row in group)})
    return rows, dict(zip(TARGETS, thresholds.T.tolist(), strict=True))


def assemble(study, prepared):
    data = read_json(prepared / 'dataset.json')
    protocol_path = study / 'protocol.json'
    protocol = read_json(protocol_path)
    execution = read_json(study / 'execution-summary.json')
    selection = read_json(study / 'validation-selection.json')
    if (data['fingerprint'] != fingerprint({key: value for key, value in data.items() if key != 'fingerprint'}) or
            data['fingerprint'] != protocol['dataset_fingerprint'] or data['fingerprint'] != selection['dataset_fingerprint'] or
            sha256(study / 'validation-selection.json') != execution['validation_selection_sha256']):
        raise ValueError('Dataset, registered protocol or validation lock mismatch.')
    expected = {split: {view: row for row in data['objects'] if row['split'] == split for view in row['views']}
                for split in ('test', 'val')}
    test_ids = {row['object_id'] for row in expected['test'].values()}
    mapping = read_json(study / 'geometry-derangement.json')
    if (len(mapping) != len(test_ids) or {row['object_id'] for row in mapping} != test_ids or
            {row['geometry_donor_id'] for row in mapping} != test_ids or
            any(row['object_id'] == row['geometry_donor_id'] for row in mapping)):
        raise ValueError('Invalid recorded geometry reassignment.')
    labels = set(data['labels'])
    source_names = {'rgb': 'test_rgb_only', 'multimodal': 'test_multimodal'}
    records, objects, checkpoints, replay = [], defaultdict(dict), [], {}

    def add(seed, arm, mode, path, recorded):
        measured, grouped = read_predictions(path, expected['test'], labels)
        match_metrics(measured, recorded, path)
        objects[(arm, mode)][seed] = grouped
        records.append({'seed': seed, 'arm': arm, 'input': mode, **measured})

    for seed in selection['seeds']:
        path = RUNS / f'metafood3d-v2-repro-seed{seed}-v1'
        config, summary = read_json(path / 'config.json'), read_json(path / 'summary.json')
        if (summary['config_fingerprint'] != fingerprint(config) or summary['dataset_fingerprint'] != data['fingerprint'] or
                summary['checkpoint_sha256'] != selection['parent_checkpoint_hashes'][str(seed)]):
            raise ValueError(f'Replication run does not match the validation lock: {seed}')
        parent_updates = summary['optimizer_updates']
        checkpoints.append({'seed': seed, 'arm': 'replication',
                            'best': verify_checkpoint(path / summary['best_checkpoint'], summary['checkpoint_sha256']),
                            'last': verify_history(path, 25, summary['config_fingerprint'], summary['best_epoch'], parent_updates, False)})
        verification = study / 'verification' / f'seed{seed}'
        validation = read_json(verification / 'validation-parent-summary.json')
        measured, _ = read_predictions(verification / 'validation-rgb-parent-replay.csv', expected['val'], labels)
        match_metrics(measured, validation, verification / 'validation-rgb-parent-replay.csv')
        verify_summary = read_json(verification / 'summary.json')
        if verify_summary['checkpoint_sha256'] != summary['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed before held-out replay: {seed}')
        replay[str(seed)] = verify_summary['replay']
        for mode in MODES:
            original = path / f'test-{mode}-predictions.csv'
            add(seed, 'replication', mode, original, summary[source_names[mode]])
            if replay[str(seed)][mode]['exact_prediction_match']:
                if sha256(original) != sha256(verification / f'test-{mode}-replay.csv'):
                    raise ValueError(f'Exact replay reported for different CSV files: {seed} {mode}')
        add(seed, 'replication', 'shuffled_geometry', verification / 'test-shuffled-geometry-predictions.csv',
            verify_summary['point_cloud_and_bounds_reassigned'])

        paired_configs = []
        for arm in (CONTINUATION, LOWER_WEIGHT):
            trial = next(item for item in selection['fine_tuned_checkpoints'] if item['seed'] == seed and item['arm'] == arm)
            target = study / 'fine-tuning' / f'seed{seed}' / arm
            tuned, tune_config = read_json(target / 'summary.json'), read_json(target / 'config.json')
            if ({key: tuned[key] for key in trial} != trial or fingerprint(tune_config) != trial['config_fingerprint'] or
                    tune_config['protocol_sha256'] != sha256(protocol_path) or
                    tune_config['parent_checkpoint_sha256'] != summary['checkpoint_sha256'] or
                    tune_config['batch_orders_sha256'] != sha256(target.parent / 'batch-orders.json')):
                raise ValueError(f'Invalid fine-tuning configuration or validation lock: {target}')
            paired_configs.append({k: v for k, v in tune_config.items() if k not in ('arm', 'classification_weight')})
            val, _ = read_predictions(target / 'validation-rgb-predictions.csv', expected['val'], labels)
            match_metrics(val, trial['validation_rgb_only'], target / 'validation-rgb-predictions.csv')
            checkpoints.append({'seed': seed, 'arm': arm,
                                'best': verify_checkpoint(target / tuned['best_checkpoint'], tuned['checkpoint_sha256']),
                                'last': verify_history(target, 5, tuned['config_fingerprint'], tuned['best_epoch'],
                                                       tuned['optimizer_updates'], True)})
            for mode in MODES:
                add(seed, arm, mode, target / f'test-{mode}-predictions.csv', tuned[source_names[mode]])
        if paired_configs[0] != paired_configs[1]:
            raise ValueError(f'Paired fine-tune inputs differ for seed {seed}.')

    aggregates = {}
    for arm, mode in objects:
        matching = [row for row in records if row['arm'] == arm and row['input'] == mode]
        if len(matching) != len(selection['seeds']):
            raise ValueError(f'Expected all three seeds for {arm}, {mode}.')
        aggregates[f'{arm}/{mode}'] = {metric: {'mean': statistics.mean(row[metric] for row in matching),
                                               'sd': statistics.stdev(row[metric] for row in matching)}
                                       for metric in (*METRICS, 'volume_bias_ml', 'energy_bias_kcal')}
    draws = np.random.default_rng(71).integers(len(test_ids), size=(10000, len(test_ids)))
    contrasts = {'registered_minus_shuffled_geometry': (('replication', 'multimodal'), ('replication', 'shuffled_geometry')),
                 'registered_geometry_minus_rgb': (('replication', 'multimodal'), ('replication', 'rgb')),
                 'lower_weight_minus_continuation_rgb': ((LOWER_WEIGHT, 'rgb'), (CONTINUATION, 'rgb')),
                 'lower_weight_minus_parent_rgb': ((LOWER_WEIGHT, 'rgb'), ('replication', 'rgb')),
                 'continuation_minus_parent_rgb': ((CONTINUATION, 'rgb'), ('replication', 'rgb'))}
    paired = {name: compare_objects(objects, first, second, draws) for name, (first, second) in contrasts.items()}
    quartiles, thresholds = quartile_results(data, objects)
    save_csv(study / 'test-metrics.csv', records)
    save_csv(study / 'test-object-errors.csv', [{'seed': seed, 'arm': arm, 'input': mode, **row}
                                               for (arm, mode), by_seed in objects.items()
                                               for seed, rows in by_seed.items() for row in rows])
    save_csv(study / 'test-error-by-quartile.csv', quartiles)
    atomic_json(study / 'checkpoint-index.json', checkpoints)
    analysis = {'dataset_fingerprint': data['fingerprint'], 'seeds': selection['seeds'], 'test_objects': len(test_ids),
                'test_views': len(expected['test']), 'verified_prediction_sets': len(records),
                'replayed_predictions': replay, 'aggregate_test_metrics': aggregates, 'paired_test_differences': paired,
                'training_quartile_thresholds': thresholds, 'validation_selection': selection,
                'paired_bootstrap': {'draws': 10000, 'seed': 71, 'unit': 'physical test object',
                                     'interpretation': 'Conditional on fixed split and three trained seed checkpoints.'}}
    atomic_json(study / 'results.json', analysis)
    print(f'Verified {len(records)} held-out prediction sets, {len(checkpoints)} training runs and object-level contrasts.', flush=True)
    return analysis


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--data', type=Path, default=PREPARED)
    args = parser.parse_args()
    assemble(args.study, args.data)
