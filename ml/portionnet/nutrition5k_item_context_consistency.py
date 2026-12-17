"""Check whether paired same-weight supervision improves single-photo item masses."""

import argparse
import csv
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, seed_everything, sha256
from .compare_frozen_students import state_hash
from .compare_subset import save_csv
from .generalization_controls import budget_batches
from .nutrition5k_item_region_ablation import (
    CLASS_INDEX, EPOCHS, GRAM_COEFFICIENT, MANIFEST as REGIONS, RUN as REGION_RUN,
    load_cohort, per_split_metrics,
)
from .nutrition5k_item_weight import RGB_RUN, SEEDS, head
from .nutrition5k_item_weight_bias import BETA, individual_losses
from .stability_study import log


MANIFEST = Path('research/portionnet/item-context-pairs-v1/manifest.json')
RUN = Path('models/portionnet/runs/nutrition5k-item-context-consistency-v1')
ARMS = {'whole_rgb': 0., 'whole_rgb_pair_consistency': .5}
MASS_GAP_G = 20.


def load_pairs(manifest, items):
    by_item = {(r['dish_id'], r['class_key']): i for i, r in enumerate(items)}
    reviewed, excluded = [], []
    pair_manifest = read_json(manifest)
    expected_hash = pair_manifest.pop('fingerprint')
    assert fingerprint(pair_manifest) == expected_hash
    assert all(sha256(path) == digest for path, digest in pair_manifest['sources_sha256'].items())
    for row in pair_manifest['rows']:
        if row['review_status'] != 'confirmed' or row['metadata_tier'] != 'single_ingredient':
            continue
        assert row['confirmed'] is True and len(row['added_ingredients']) == 1
        before_dish, after_dish, key = row['before_dish_id'], row['after_dish_id'], row['class_key']
        before, after = by_item.get((before_dish, key)), by_item.get((after_dish, key))
        if before is None or after is None:
            excluded.append(row['pair_id'])
            continue
        a, b = items[before], items[after]
        assert before != after and a['date_group'] == b['date_group'] == row['date_group']
        assert a['split'] == b['split'] == row['split']
        assert math.isclose(a['weight_g'], b['weight_g'], abs_tol=.01)
        assert math.isclose(a['weight_g'], row['weight_g'], abs_tol=.01)
        assert a['rgb_sha256'] == row['before_rgb_sha256'] and b['rgb_sha256'] == row['after_rgb_sha256']
        reviewed.append({
            **row, 'before_index': before, 'after_index': after,
            'transition_id': f'{before_dish}/{after_dish}',
        })
    assert len({row['pair_id'] for row in reviewed}) == len(reviewed)
    for split in ('train', 'val'):
        assert any(row['split'] == split for row in reviewed), f'No reviewed in-cohort {split} pairs'
    return reviewed, excluded


def paired_batches(pairs, device):
    train = [row for row in pairs if row['split'] == 'train']
    count_by_transition = Counter(row['transition_id'] for row in train)
    # Weight a plate transition equally even if it contains several modeled items.
    weights = [1 / (len(count_by_transition) * count_by_transition[row['transition_id']]) for row in train]
    return (
        [row['before_index'] for row in train], [row['after_index'] for row in train],
        torch.tensor(weights, device=device),
    )


def real_pair_metrics(pairs, prediction, truth):
    result = {}
    for split in ('train', 'val'):
        selected = [row for row in pairs if row['split'] == split]
        before = [row['before_index'] for row in selected]
        after = [row['after_index'] for row in selected]
        deltas = prediction[after] - prediction[before]
        side_before = prediction[before] - truth[before]
        side_after = prediction[after] - truth[after]
        event_ids = [row['transition_id'] for row in selected]
        by_transition = {event: np.abs(deltas)[np.array(event_ids) == event].mean()
                         for event in sorted(set(event_ids))}
        result[split] = {
            'pair_items': len(selected), 'transitions': len(by_transition),
            'item_mean_absolute_drift_g': float(np.abs(deltas).mean()),
            'transition_mean_absolute_drift_g': float(mean(by_transition.values())),
            'signed_drift_g': float(deltas.mean()),
            'before_mae_g': float(np.abs(side_before).mean()),
            'after_mae_g': float(np.abs(side_after).mean()),
            'before_bias_g': float(side_before.mean()), 'after_bias_g': float(side_after.mean()),
        }
    return result


def distinct_portion_pairs(rows):
    comparisons = []
    for a, b in combinations((i for i, row in enumerate(rows) if row['split'] == 'val'), 2):
        first, second = rows[a], rows[b]
        if first['date_group'] == second['date_group'] or first['class_key'] != second['class_key']:
            continue
        gap = second['weight_g'] - first['weight_g']
        if abs(gap) >= MASS_GAP_G:
            comparisons.append((a, b, gap))
    return comparisons


def portion_metrics(comparisons, grams):
    if not comparisons:
        return {'n': 0, 'correct_order_fraction': None, 'mean_abs_difference_error_g': None}
    observed = np.array([gap for _, _, gap in comparisons])
    predicted = np.array([grams[b] - grams[a] for a, b, _ in comparisons])
    ties = np.abs(predicted) <= 1e-6
    correct = (predicted * observed > 0) & ~ties
    return {'n': len(comparisons), 'correct_order_fraction': float((correct + .5 * ties).mean()),
            'mean_abs_difference_error_g': float(np.abs(observed - predicted).mean())}


def fit(arm, coefficient, seed, padded, items, indices, portions, pairs, comparisons, config_id, run):
    seed_everything(seed)
    train = indices['train']
    device = padded.device
    class_np, truth, medians, q3 = portions
    class_ids = torch.tensor(class_np, device=device)
    grams = torch.tensor(truth, dtype=torch.float32, device=device)
    median_tensor = torch.tensor(medians, dtype=torch.float32, device=device)
    log_median = torch.log1p(median_tensor)
    center = padded[train].mean(0)
    scale_floor = torch.full_like(center, .1)
    scale_floor[-1] = .01
    scale = torch.maximum(padded[train].std(0, unbiased=False), scale_floor)
    inputs = (padded - center) / scale
    weight = head(inputs.shape[1]).to(device)
    torch.nn.init.zeros_(weight[-1].weight)
    torch.nn.init.zeros_(weight[-1].bias)
    starts = state_hash(weight.state_dict())
    optimizer = torch.optim.AdamW(weight.parameters(), lr=.001, weight_decay=.01)
    before, after, transition_weights = paired_batches(pairs, device)
    full_batch = torch.arange(len(items), device=device)
    epochs, classes, pair_epochs, snapshots, schedules = [], [], [], [], []

    def log_prediction(batch):
        return weight(inputs[batch]).gather(1, class_ids[batch, None]).squeeze(1) + log_median[batch]

    def consistency(log_a, log_b):
        deviations = F.smooth_l1_loss(log_a, log_b, beta=BETA, reduction='none')
        return (deviations * transition_weights).sum()

    for epoch in range(1, EPOCHS + 1):
        weight.train()
        batches = budget_batches(train, len(train), seed + epoch - 1)
        schedules.append(batches)
        running_loss = []
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            _, log_loss, gram_loss = individual_losses(log_prediction(batch), grams[batch], median_tensor[batch])
            objective = (log_loss + GRAM_COEFFICIENT * gram_loss).mean()
            if coefficient:
                objective = objective + coefficient * consistency(log_prediction(before), log_prediction(after))
            assert torch.isfinite(objective)
            objective.backward()
            optimizer.step()
            running_loss.append(float(objective.detach()))
        weight.eval()
        with torch.inference_mode():
            predicted_logs = log_prediction(full_batch)
            values = individual_losses(predicted_logs, grams, median_tensor)
            post_update_pair_loss = float(consistency(predicted_logs[before], predicted_logs[after]))
            values = tuple(out.cpu().numpy().astype(np.float64) for out in values)
        assert all(np.isfinite(value).all() for value in values)
        for split, split_ids in indices.items():
            tags = {'arm': arm, 'seed': seed, 'epoch': epoch, 'split': split}
            grouped, by_class = per_split_metrics(split_ids, values, class_np, truth, medians, q3)
            for group, measures in grouped.items():
                measures.setdefault('macro_class_mae_g', None)
                epochs.append({**tags, 'group': group, **measures,
                               'running_total_loss': mean(running_loss) if split == 'train' else None,
                               'post_update_train_pair_loss': post_update_pair_loss if split == 'train' else None})
            classes.extend({**tags, 'class_key': key, **measure} for key, measure in by_class.items())
        scored = real_pair_metrics(pairs, values[0], truth)
        pair_epochs.extend({'arm': arm, 'seed': seed, 'epoch': epoch, 'split': split, **scores}
                           for split, scores in scored.items())
        if epoch in (1, 10, 25, 50):
            snapshots.extend({
                'arm': arm, 'seed': seed, 'epoch': epoch, 'split': row['split'], 'sample_id': row['sample_id'],
                'class_key': row['class_key'], 'date_group': row['date_group'], 'truth_g': truth[i],
                'prediction_g': float(values[0][i]), 'train_class_median_g': medians[i],
                'train_class_q3_g': q3[i],
            } for i, row in enumerate(items))
    class_medians = {row['class_key']: float(medians[i]) for i, row in enumerate(items) if row['split'] == 'train'}
    replay = None
    if arm == 'whole_rgb':
        old_checkpoint = torch.load(REGION_RUN / f'{arm}-seed{seed}.pt', map_location='cpu', weights_only=True)
        replay = max(float((value.cpu() - old_checkpoint['weight'][name]).abs().max())
                     for name, value in weight.state_dict().items())
        assert replay == 0, f'Whole RGB control differs from previous ablation, max abs parameter delta {replay}'
    atomic_checkpoint(run / f'{arm}-seed{seed}.pt', {
        'arm': arm, 'seed': seed, 'epoch': EPOCHS, 'config_fingerprint': config_id,
        'weight': weight.state_dict(), 'mean': center.cpu(), 'scale': scale.cpu(),
        'training_class_medians_g': class_medians,
    })
    final = next(row for row in reversed(epochs) if row['split'] == 'val' and row['group'] == 'all')
    summary = {
        'matched_init': starts, 'matched_batch_order': fingerprint(schedules), 'previous_baseline_replay_delta': replay,
        'validation_item': final, 'validation_real_pairs': scored['val'],
        'distinct_portion_validation': portion_metrics(comparisons, values[0]),
    }
    log(f'同盘一致性 {arm} seed {seed} 完成 {EPOCHS} 轮，单项 MAE {final["mae_g"]:.2f} g，'
        f'验证配对克重波动 {scored["val"]["item_mean_absolute_drift_g"]:.2f} g。')
    return epochs, classes, pair_epochs, snapshots, summary


def verify_predictions(run, summary, pairs, count):
    with (run / 'checkpoint-predictions.csv').open(newline='', encoding='utf-8') as stream:
        all_predictions = list(csv.DictReader(stream))
    assert len(all_predictions) == len(ARMS) * len(SEEDS) * count * 4
    for arm in ARMS:
        for seed in SEEDS:
            selected = {row['sample_id']: row for row in all_predictions
                        if (row['arm'], int(row['seed']), int(row['epoch']), row['split']) ==
                        (arm, seed, EPOCHS, 'val')}
            errors = [abs(float(row['prediction_g']) - float(row['truth_g'])) for row in selected.values()]
            expected = summary[arm][str(seed)]
            assert len(selected) == expected['validation_item']['n']
            assert math.isclose(mean(errors), expected['validation_item']['mae_g'], abs_tol=1e-6)
            drift = []
            for pair in pairs:
                if pair['split'] != 'val':
                    continue
                key = pair['class_key']
                before = selected[f"{pair['before_dish_id']}/{key}"]
                after = selected[f"{pair['after_dish_id']}/{key}"]
                drift.append(abs(float(after['prediction_g']) - float(before['prediction_g'])))
            assert len(drift) == expected['validation_real_pairs']['pair_items']
            assert math.isclose(mean(drift), expected['validation_real_pairs']['item_mean_absolute_drift_g'], abs_tol=1e-6)


def run(args):
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items, excluded, dataset_hash = load_cohort(REGIONS)
    assert not excluded
    pairs, lost = load_pairs(args.manifest, items)
    comparisons = distinct_portion_pairs(items)
    old = read_json(REGION_RUN / 'config.json')
    assert old['rows'] == items and old['seeds'] == list(SEEDS)
    full_cache = RGB_RUN / 'rgb-features.npy'
    rgb_hash = sha256(full_cache)
    assert old['rgb_cache_sha256'] == rgb_hash and old['dataset_fingerprint'] == dataset_hash
    base = torch.from_numpy(np.load(full_cache, allow_pickle=False)).to(device)
    features = base[[row['source_index'] for row in items]]
    padded = torch.cat((features, torch.zeros((len(items), 1281), device=device, dtype=features.dtype)), dim=1)
    indices = {split: [i for i, row in enumerate(items) if row['split'] == split] for split in ('train', 'val')}
    classes = np.array([CLASS_INDEX[row['class_key']] for row in items])
    truth = np.array([row['weight_g'] for row in items], dtype=np.float64)
    training_rows = indices['train']
    by_class = {i: truth[training_rows][classes[training_rows] == i] for i in set(classes)}
    medians = np.array([np.median(by_class[i]) for i in classes])
    q3 = np.array([np.quantile(by_class[i], .75) for i in classes])
    config = {
        'dataset_fingerprint': dataset_hash, 'rgb_sha256': rgb_hash, 'region_manifest_sha256': sha256(REGIONS),
        'pairs_manifest_sha256': sha256(args.manifest), 'trainer_sha256': sha256(Path(__file__)),
        'device': str(device), 'seeds': list(SEEDS), 'epochs': EPOCHS, 'arms': ARMS,
        'pair_loss': 'SmoothL1(pred_log_before, pred_log_after; beta=.2), mean by unique train transition',
        'weights': 'Previous matched cohort; all updates, rows, model inputs and schedules paired',
        'held_out_different_weights': 'Same class, different validation dates and measured gap >= 20g',
        'official_test_evaluations': 0, 'dropped_pairs_outside_previous_cohort': lost,
        'used_pairs': pairs, 'different_portion_comparisons': comparisons, 'cohort': items,
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', config)
    log(f'同盘一致性对照开始，按原日期划分使用 {len(items)} 条称重记录及 {len(pairs)} 条复核配对。')
    output = [[], [], [], []]
    results = {arm: {} for arm in ARMS}
    setup = {}
    for seed in SEEDS:
        for arm, coefficient in ARMS.items():
            *tables, summary = fit(arm, coefficient, seed, padded, items, indices, (classes, truth, medians, q3),
                                   pairs, comparisons, fingerprint(config), args.run)
            for aggregate, table in zip(output, tables):
                aggregate.extend(table)
            match = (summary['matched_init'], summary['matched_batch_order'])
            assert setup.setdefault(str(seed), match) == match
            results[arm][str(seed)] = summary
    filenames = ('epoch-metrics.csv', 'class-epoch-metrics.csv', 'pair-epoch-metrics.csv', 'checkpoint-predictions.csv')
    for name, rows in zip(filenames, output):
        save_csv(args.run / name, rows)
    verify_predictions(args.run, results, pairs, len(items))
    atomic_json(args.run / 'summary.json', {
        'arms': results, 'median_distinct_portion_validation': portion_metrics(comparisons, medians),
        'verified_saved_predictions': len(output[-1]), 'official_test_evaluations': 0,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--run', type=Path, default=RUN)
    run(parser.parse_args())
