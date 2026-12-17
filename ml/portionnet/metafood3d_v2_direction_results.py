"""Recompute validation metrics and paired contributions for the direction study."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, fingerprint, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_direction_audit import STUDY
from .metafood3d_v2_direction_train import RGB
from .metafood3d_v2_followup_results import match_metrics, read_predictions, verify_checkpoint

TARGETS = (('volume', 'ml'), ('energy', 'kcal'))


def run_paths(study, protocol, screening):
    cases = [('original', record) for record in screening['screening'].values()]
    for seed in protocol['confirmation_seeds']:
        cases.extend(('original', record) for record in read_json(study / f'confirmation-seed{seed}.json').values())
    cases.extend(('resplit', record) for record in read_json(study / 'confirmation-resplit.json').values())
    return cases


def development_stats(data):
    training = np.asarray([row['targets'] for row in data['objects'] if row['split'] == 'train'])
    return {'targets_mean': training.mean(0), 'quartiles': np.quantile(training, [.25, .50, .75], axis=0),
            'validation_views': {view: row for row in data['objects'] if row['split'] == 'val' for view in row['views']}}


def verify_run(study, run, data, protocol):
    path = Path(run['directory'])
    config = read_json(path / 'config.json')
    if run['config_fingerprint'] != fingerprint(config) or run['dataset_fingerprint'] != data['fingerprint']:
        raise ValueError(f'Configuration or dataset mismatch: {path}')
    if run['source'] == 'new training' and (config['protocol_sha256'] != sha256(study / 'protocol.json') or
                                           config['runner_sha256'] != sha256(Path(__file__).with_name('metafood3d_v2_direction_train.py'))):
        raise ValueError(f'Unexpected protocol or runner source: {path}')
    history = read_json(path / 'history.json')
    epochs = protocol['training']['epochs']
    schedule_key = 'scheduler' if run['source'] == 'new training' else 'schedule'
    expected_modes = {'rgb_only': 570} if run['arm'] == RGB or config.get('options', {}).get('multimodal') is False else {
        'rgb_and_point_cloud': 399, 'rgb_only': 171}
    if ([row['epoch'] for row in history] != list(range(1, epochs + 1)) or
            any(row['training']['batches'] != expected_modes for row in history) or
            sum(row['training']['optimizer_updates'] for row in history) != protocol['training']['optimizer_updates']):
        raise ValueError(f'Epoch history does not match the experimental schedule: {path}')
    expected_distill = config.get('options', {}).get('distillation_weight', .5)
    if (expected_distill == 0 and any(row['training']['distillation_loss'] != 0 for row in history)):
        raise ValueError(f'Distillation was active in a zero-weight control: {path}')
    selected = min(history, key=lambda row: row['validation_rgb_only']['selection_score'])
    if (selected['epoch'] != run['best_epoch'] or not math.isclose(selected['validation_rgb_only']['selection_score'],
                                                                  run['validation_rgb_only']['selection_score'], abs_tol=1e-7)):
        raise ValueError(f'Best validation epoch is inconsistent: {path}')
    last = path / 'last.pt'
    state = torch.load(last, map_location='cpu', weights_only=True)
    if (state['config_fingerprint'] != run['config_fingerprint'] or state['history'] != history or
            state['best_epoch'] != run['best_epoch'] or state['micro_step'] != 570 * epochs or
            state[schedule_key]['last_epoch'] != protocol['training']['optimizer_updates'] or not state['optimizer']['state']):
        raise ValueError(f'Last checkpoint cannot account for completed updates: {path}')
    del state
    best = verify_checkpoint(path / run['best_checkpoint'], run['checkpoint_sha256'])
    return {'best': best, 'last': verify_checkpoint(last, None)}


def score_objects(objects, scales):
    for row in objects:
        row['score'] = ((row['volume_mae_ml'] / scales[0]) + (row['energy_mae_kcal'] / scales[1])) / 2


def paired_difference(pairs, draws, seed):
    """Positive changes in a MAE or score indicate deterioration."""
    identities = [row['object_id'] for row in pairs[0][0]]
    for before, after in pairs:
        if identities != [row['object_id'] for row in before] or identities != [row['object_id'] for row in after]:
            raise ValueError('A paired contrast differs in validation-object identities.')
    choices = np.random.default_rng(seed).integers(len(identities), size=(draws, len(identities)))
    keys = ('score', 'volume_mae_ml', 'energy_mae_kcal', 'volume_bias_ml', 'energy_bias_kcal', 'top1_known_classes')
    result = {}
    for key in keys:
        by_seed = np.asarray([[a[key] - b[key] for b, a in zip(before, after, strict=True)] for before, after in pairs])
        average = by_seed.mean(0)
        sampled = average[choices].mean(1)
        result[key] = {'delta': float(average.mean()), 'interval_95': np.quantile(sampled, [.025, .975]).tolist(),
                       'paired_seed_deltas': by_seed.mean(1).tolist()}
    return result


def strata(cases, stats):
    groups = []
    for (split, seed, arm), rows in cases.items():
        thresholds = stats[split]['quartiles']
        for index, (target, unit) in enumerate(TARGETS):
            for q in range(4):
                objects = [row for row in rows if np.searchsorted(thresholds[:, index], row[f'true_{target}_{unit}'],
                                                                 side='right') == q]
                if not objects:
                    continue
                groups.append({'split': split, 'seed': seed, 'arm': arm, 'target': target, 'quartile': q + 1,
                               'count': len(objects), 'unit': unit,
                               'mae': float(np.mean([row[f'{target}_mae_{unit}'] for row in objects])),
                               'bias': float(np.mean([row[f'{target}_bias_{unit}'] for row in objects]))})
    return groups


def compare(a, b, split, seeds, per_object, indexed, options):
    pairs, scores = [], []
    for seed in seeds:
        before, after = indexed[(split, seed, a)], indexed[(split, seed, b)]
        for key in ('initial_model_sha256', 'batch_orders_sha256', 'dataset_fingerprint', 'optimizer_updates'):
            if before[key] != after[key]:
                raise ValueError(f'Unmatched {key} in seed {seed}, {a} vs {b}.')
        pairs.append((per_object[(split, seed, a)], per_object[(split, seed, b)]))
        initial, changed = (row['validation_rgb_only']['selection_score'] for row in (before, after))
        scores.append({'seed': seed, 'before': initial, 'after': changed, 'delta': changed - initial,
                       'relative_delta_pct': 100 * (changed / initial - 1)})
    return {'before_arm': a, 'after_arm': b, 'scores': scores,
            'bootstrap': paired_difference(pairs, options['draws'], options['seed'])}


def analyze(study, prepared):
    protocol = read_json(study / 'protocol.json')
    execution = read_json(study / 'execution-summary.json')
    selection_path = study / 'screening-selection.json'
    selection = read_json(selection_path)
    if execution['status'] != 'completed' or execution['screening_selection_sha256'] != sha256(selection_path):
        raise ValueError('Study is incomplete or selection changed.')
    datasets = {'original': read_json(prepared / 'dataset.json'), 'resplit': read_json(study / 'second-development-split.json')}
    for split, data in datasets.items():
        if data['fingerprint'] != fingerprint({k: v for k, v in data.items() if k != 'fingerprint'}):
            raise ValueError(f'Manifest fingerprint changed: {split}.')
    original_test = {row['object_id'] for row in datasets['original']['objects'] if row['split'] == 'test'}
    new_test = {row['object_id'] for row in datasets['resplit']['objects'] if row['split'] == 'test'}
    if len(original_test) != 127 or original_test != new_test:
        raise ValueError('Held-out physical objects must be preserved.')
    stats = {split: development_stats(data) for split, data in datasets.items()}
    indexed, per_object, metrics, checkpoints = {}, {}, [], []
    for split, run in run_paths(study, protocol, selection):
        identity = split, run['seed'], run['arm']
        indexed[identity] = run
        data = datasets[split]
        found = verify_run(study, run, data, protocol)
        checkpoints.append({'split': split, 'seed': run['seed'], 'arm': run['arm'], **found})
        expected = stats[split]['validation_views']
        path = Path(run['validation_predictions'])
        results, objects = read_predictions(path, expected, set(data['labels']))
        match_metrics(results, run['validation_rgb_only'], path)
        score_objects(objects, stats[split]['targets_mean'])
        score = run['validation_rgb_only']['selection_score']
        if not math.isclose(score, np.mean([row['score'] for row in objects]), abs_tol=1e-7):
            raise ValueError(f'Recomputed selection score differs: {path}')
        per_object[identity] = objects
        metrics.append({'split': split, 'seed': run['seed'], 'arm': run['arm'], 'best_epoch': run['best_epoch'],
                        'selection_score': score, 'source': run['source'], **results})
    initial = protocol['screen_seed']
    boot = protocol['bootstrap']
    screening = {name: compare(a, b, 'original', [initial], per_object, indexed, boot)
                 for name, (a, b) in selection['contrasts'].items()}
    a, b = selection['confirmed_arms']
    fresh_seeds = protocol['confirmation_seeds']
    confirmation = compare(a, b, 'original', fresh_seeds, per_object, indexed, boot)
    pooled = compare(a, b, 'original', [initial, *fresh_seeds], per_object, indexed, boot)
    alternate = compare(a, b, 'resplit', [protocol['resplit']['model_seed']], per_object, indexed, boot)
    save_csv(study / 'validation-metrics.csv', metrics)
    save_csv(study / 'validation-object-errors.csv', [{'split': split, 'seed': seed, 'arm': arm, **row}
                                                     for (split, seed, arm), rows in per_object.items() for row in rows])
    save_csv(study / 'validation-errors-by-quartile.csv', strata(per_object, stats))
    atomic_json(study / 'checkpoint-index.json', checkpoints)
    results = {'screen_seed': initial, 'screening_contrasts': screening, 'scope': execution,
               'weighting_parent': selection['weighting_parent'], 'confirmed_contrast': selection['confirmed_contrast'],
               'original_confirmation': confirmation, 'original_all_three': pooled, 'second_split': alternate,
               'second_split_validation_overlap': datasets['resplit']['validation_overlap'],
               'validated_prediction_sets': len(metrics), 'validated_checkpoint_pairs': len(checkpoints)}
    atomic_json(study / 'results.json', results)
    print(f'Independently checked {len(metrics)} validation prediction sets and {len(checkpoints)} full training records.', flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--data', type=Path, default=PREPARED)
    args = parser.parse_args()
    analyze(args.study, args.data)
