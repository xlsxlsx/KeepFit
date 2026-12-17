"""Control whether within-food portion comparisons improve single-photo mass regression."""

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
    CLASS_INDEX, EPOCHS, GRAM_COEFFICIENT, MANIFEST as REGIONS, REPORT_EPOCHS, RUN as REGION_RUN,
    load_cohort, per_split_metrics,
)
from .nutrition5k_item_weight import RGB_RUN, SEEDS, head
from .nutrition5k_item_weight_bias import BETA, individual_losses
from .stability_study import log


RUN = Path('models/portionnet/runs/nutrition5k-item-portion-ranking-v1')
ARMS = {'whole_rgb': 0., 'whole_rgb_rank': .5, 'whole_rgb_diff': .5}
MIN_GAP_G = 20.
RANK_MARGIN = .15


def make_pairs(items, split):
    representatives = {}
    for i, row in enumerate(items):
        if row['split'] == split:
            key = row['class_key'], row['date_group'], row['weight_g']
            representatives.setdefault(key, i)
    rows = []
    for i, j in combinations(representatives.values(), 2):
        a, b = items[i], items[j]
        if a['class_key'] != b['class_key'] or a['date_group'] == b['date_group']:
            continue
        low, high = (i, j) if a['weight_g'] <= b['weight_g'] else (j, i)
        gap = items[high]['weight_g'] - items[low]['weight_g']
        if gap < MIN_GAP_G:
            continue
        rows.append({
            'class_key': a['class_key'], 'date_pair': sorted((a['date_group'], b['date_group'])),
            'low_i': low, 'high_i': high, 'low_id': items[low]['sample_id'], 'high_id': items[high]['sample_id'],
            'true_gap_g': gap,
        })
    return rows


def weighted_layout(pairs, items, device):
    low = [r['low_i'] for r in pairs]
    high = [r['high_i'] for r in pairs]
    groups = [(r['class_key'], *r['date_pair']) for r in pairs]
    group_sizes = Counter(groups)
    class_group_counts = Counter(key[0] for key in group_sizes)
    assert group_sizes and class_group_counts
    weights = [1. / (len(class_group_counts) * class_group_counts[group[0]] * group_sizes[group]) for group in groups]
    target_gaps = [math.log1p(items[h]['weight_g']) - math.log1p(items[l]['weight_g']) for l, h in zip(low, high)]
    assert math.isclose(sum(weights), 1., abs_tol=1e-10)
    return (low, high, torch.tensor(weights, dtype=torch.float32, device=device),
            torch.tensor(target_gaps, dtype=torch.float32, device=device))


def pair_objectives(low_log, high_log, weights, true_log_gap):
    gap = high_log - low_log
    margin_shortfall = F.relu(RANK_MARGIN - gap)
    rank = F.smooth_l1_loss(margin_shortfall, torch.zeros_like(gap), beta=BETA, reduction='none')
    diff = F.smooth_l1_loss(gap, true_log_gap, beta=BETA, reduction='none')
    return (rank * weights).sum(), (diff * weights).sum()


def score_pairs(pairs, predictions):
    if not pairs:
        return {'n': 0, 'correct': 0, 'tied': 0, 'wrong': 0, 'order_fraction': None,
                'gap_mae_g': None, 'gap_bias_g': None}
    measured = np.array([pair['true_gap_g'] for pair in pairs])
    predicted = np.array([predictions[pair['high_i']] - predictions[pair['low_i']] for pair in pairs])
    ties = int(np.count_nonzero(np.abs(predicted) <= 1e-6))
    correct = int(np.count_nonzero(predicted > 1e-6))
    errors = predicted - measured
    return {'n': len(pairs), 'correct': correct, 'tied': ties, 'wrong': len(pairs) - ties - correct,
            'order_fraction': (correct + .5 * ties) / len(pairs),
            'gap_mae_g': float(np.abs(errors).mean()), 'gap_bias_g': float(errors.mean())}


def fit(run, arm, coefficient, seed, features, items, splits, pairs, stamp):
    seed_everything(seed)
    device = features.device
    train = splits['train']
    class_ids = np.array([CLASS_INDEX[r['class_key']] for r in items])
    truth = np.array([r['weight_g'] for r in items], dtype=np.float64)
    portions = {key: truth[train][class_ids[train] == key] for key in set(class_ids)}
    medians = np.array([np.median(portions[key]) for key in class_ids])
    q3 = np.array([np.quantile(portions[key], .75) for key in class_ids])
    labels = torch.tensor(class_ids, device=device)
    grams = torch.tensor(truth, device=device, dtype=torch.float32)
    median_tensor = torch.tensor(medians, device=device, dtype=torch.float32)
    log_prior = torch.log1p(median_tensor)
    center = features[train].mean(0)
    floor = torch.full_like(center, .1)
    floor[-1] = .01
    scale = torch.maximum(features[train].std(0, unbiased=False), floor)
    inputs = (features - center) / scale
    weight = head(inputs.shape[1]).to(device)
    torch.nn.init.zeros_(weight[-1].weight)
    torch.nn.init.zeros_(weight[-1].bias)
    initial = state_hash(weight.state_dict())
    optimizer = torch.optim.AdamW(weight.parameters(), lr=.001, weight_decay=.01)
    pair_low, pair_high, pair_weights, true_log_gap = weighted_layout(pairs['train'], items, device)
    pair_endpoints = sorted(set(pair_low + pair_high))
    endpoint_pos = {index: position for position, index in enumerate(pair_endpoints)}
    log_low = [endpoint_pos[i] for i in pair_low]
    log_high = [endpoint_pos[i] for i in pair_high]
    full = torch.arange(len(items), device=device)
    history, class_history, pair_history, snapshots, schedule = [], [], [], [], []

    def log_prediction(batch):
        return weight(inputs[batch]).gather(1, labels[batch, None]).squeeze(1) + log_prior[batch]

    for epoch in range(1, EPOCHS + 1):
        weight.train()
        batches = budget_batches(train, len(train), seed + epoch - 1)
        schedule.append(batches)
        running_loss = []
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            _, log_loss, gram_loss = individual_losses(log_prediction(batch), grams[batch], median_tensor[batch])
            loss = (log_loss + GRAM_COEFFICIENT * gram_loss).mean()
            if coefficient:
                endpoints = log_prediction(pair_endpoints)
                rank, difference = pair_objectives(endpoints[log_low], endpoints[log_high], pair_weights, true_log_gap)
                loss = loss + coefficient * (rank if arm == 'whole_rgb_rank' else difference)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            running_loss.append(float(loss.detach()))
        weight.eval()
        with torch.inference_mode():
            logs = log_prediction(full)
            values = tuple(x.cpu().numpy().astype(np.float64)
                           for x in individual_losses(logs, grams, median_tensor))
            rank, diff = pair_objectives(logs[pair_low], logs[pair_high], pair_weights, true_log_gap)
        assert all(np.isfinite(x).all() for x in values)
        for split, indices in splits.items():
            tags = {'arm': arm, 'seed': seed, 'epoch': epoch, 'split': split}
            overall, by_class = per_split_metrics(indices, values, class_ids, truth, medians, q3)
            for name, row in overall.items():
                row.setdefault('macro_class_mae_g', None)
                history.append({
                    **tags, 'group': name, **row,
                    'running_optimization_loss': mean(running_loss) if split == 'train' else None,
                    'train_rank_loss': float(rank) if split == 'train' else None,
                    'train_log_gap_loss': float(diff) if split == 'train' else None,
                })
            class_history.extend({**tags, 'class_key': name, **row} for name, row in by_class.items())
            pair_history.append({**tags, 'class_key': 'all', **score_pairs(pairs[split], values[0])})
            class_keys = sorted({pair['class_key'] for pair in pairs[split]})
            for key in class_keys:
                group = [pair for pair in pairs[split] if pair['class_key'] == key]
                pair_history.append({**tags, 'class_key': key, **score_pairs(group, values[0])})
        if epoch in REPORT_EPOCHS:
            for i, row in enumerate(items):
                snapshots.append({
                    'arm': arm, 'seed': seed, 'epoch': epoch, 'split': row['split'], 'sample_id': row['sample_id'],
                    'class_key': row['class_key'], 'date_group': row['date_group'], 'measured_g': truth[i],
                    'predicted_g': float(values[0][i]), 'train_class_median_g': medians[i], 'train_class_q3_g': q3[i],
                })

    replay = None
    if arm == 'whole_rgb':
        previous = torch.load(REGION_RUN / f'{arm}-seed{seed}.pt', map_location='cpu', weights_only=True)
        replay = max(float((tensor.cpu() - previous['weight'][key]).abs().max())
                     for key, tensor in weight.state_dict().items())
        assert replay == 0, f'Historical RGB baseline has changed by {replay}'
    class_medians = {key: float(np.median(portions[i])) for key, i in CLASS_INDEX.items()}
    atomic_checkpoint(run / f'{arm}-seed{seed}.pt', {
        'arm': arm, 'epoch': EPOCHS, 'seed': seed, 'config_fingerprint': stamp,
        'mean': center.cpu(), 'scale': scale.cpu(), 'weight': weight.state_dict(),
        'training_class_medians_g': class_medians,
    })
    final = {
        'initialization_sha256': initial, 'batch_order_fingerprint': fingerprint(schedule),
        'historical_rgb_checkpoint_max_delta': replay,
        'item_metrics': [r for r in history if r['epoch'] == EPOCHS],
        'pair_metrics': [r for r in pair_history if r['epoch'] == EPOCHS],
    }
    score = next(r for r in final['item_metrics'] if r['split'] == 'val' and r['group'] == 'all')
    log(f'同类份量对照 {arm} 随机种子 {seed} 完成 {EPOCHS} 轮，开发验证单项 MAE {score["mae_g"]:.2f} g。')
    return history, class_history, pair_history, snapshots, final


def verify(run, pairs, items, results):
    with (run / 'checkpoint-predictions.csv').open(newline='', encoding='utf-8') as stream:
        predictions = list(csv.DictReader(stream))
    expected = len(ARMS) * len(SEEDS) * len(REPORT_EPOCHS) * len(items)
    assert len(predictions) == expected
    assert len({(r['arm'], r['seed'], r['epoch'], r['sample_id']) for r in predictions}) == expected
    order = [r['sample_id'] for r in items]
    for arm in ARMS:
        for seed in SEEDS:
            rows = {r['sample_id']: r for r in predictions
                    if (r['arm'], int(r['seed']), int(r['epoch'])) == (arm, seed, EPOCHS)}
            values = np.array([float(rows[key]['predicted_g']) for key in order])
            summary = results[arm][str(seed)]
            for split, selected in pairs.items():
                verified = next(r for r in summary['pair_metrics'] if r['split'] == split and r['class_key'] == 'all')
                assert all(verified[key] == value for key, value in score_pairs(selected, values).items())
                errors = [abs(float(rows[key]['predicted_g']) - float(rows[key]['measured_g']))
                          for key in order if rows[key]['split'] == split]
                totals = next(r for r in summary['item_metrics'] if r['split'] == split and r['group'] == 'all')
                assert math.isclose(mean(errors), totals['mae_g'], abs_tol=1e-9)
    return expected


def run(args):
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    items, excluded, dataset_hash = load_cohort(REGIONS)
    assert not excluded
    splits = {split: [i for i, row in enumerate(items) if row['split'] == split] for split in ('train', 'val')}
    pairs = {split: make_pairs(items, split) for split in splits}
    previous = read_json(REGION_RUN / 'config.json')
    cache = RGB_RUN / 'rgb-features.npy'
    assert previous['rows'] == items and previous['rgb_cache_sha256'] == sha256(cache)
    full = torch.from_numpy(np.load(cache, allow_pickle=False)).to(device)
    rgb = full[[row['source_index'] for row in items]]
    features = torch.cat((rgb, torch.zeros((len(rgb), 1281), dtype=rgb.dtype, device=device)), dim=1)
    assert torch.isfinite(features).all() and features.shape[1] == 2561
    config = {
        'epochs': EPOCHS, 'seeds': list(SEEDS), 'arms': ARMS, 'dataset_fingerprint': dataset_hash,
        'rgb_sha256': sha256(cache), 'trainer_sha256': sha256(Path(__file__)),
        'region_manifest_sha256': sha256(REGIONS), 'device': str(device), 'official_test_evaluations': 0,
        'regression': 'previous log and normalized gram Smooth-L1 supervision',
        'comparisons': 'same food, different dates, >=20g absolute measured gap; first class-date-exact mass representative',
        'pair_aggregation': 'equal classes; equal date pairs within class; equal observations within class/date-pair',
        'rank_loss': 'SmoothL1(ReLU(.15 - (log1p(pred_high) - log1p(pred_low))), 0), beta=.2',
        'log_gap_loss': 'SmoothL1(predicted versus measured log1p difference), beta=.2',
        'pairs': pairs, 'cohort': items,
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', config)
    log(f'同类份量对照开始，使用 {len(items)} 条原称重记录，{len(pairs["train"])} 个训练份量比较。')
    outputs = [[], [], [], []]
    results = {arm: {} for arm in ARMS}
    matches = {}
    stamp = fingerprint(config)
    for seed in SEEDS:
        for arm, coefficient in ARMS.items():
            *tables, summary = fit(args.run, arm, coefficient, seed, features, items, splits, pairs, stamp)
            for output, table in zip(outputs, tables):
                output.extend(table)
            setup = summary['initialization_sha256'], summary['batch_order_fingerprint']
            assert matches.setdefault(seed, setup) == setup
            results[arm][str(seed)] = summary
    for filename, rows in zip(('epoch-metrics.csv', 'class-epoch-metrics.csv', 'portion-epoch-metrics.csv',
                               'checkpoint-predictions.csv'), outputs):
        save_csv(args.run / filename, rows)
    verified = verify(args.run, pairs, items, results)
    coverage = {split: {'pairs': len(rows), 'classes': dict(Counter(r['class_key'] for r in rows)),
                        'class_date_groups': len({(r['class_key'], *r['date_pair']) for r in rows}),
                        'distinct_endpoints': len({r[key] for r in rows for key in ('low_id', 'high_id')})}
                for split, rows in pairs.items()}
    atomic_json(args.run / 'summary.json', {
        'arms': results, 'pair_coverage': coverage, 'verified_saved_predictions': verified,
        'official_test_evaluations': 0,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    run(parser.parse_args())
