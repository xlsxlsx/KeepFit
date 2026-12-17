"""Compare equal-count central and outer-portion training additions on held-out dates."""

import argparse
import csv
import math
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, seed_everything, sha256
from .compare_frozen_students import state_hash
from .compare_subset import save_csv
from .generalization_controls import budget_batches
from .nutrition5k_item_context_external import encode_rgb
from .nutrition5k_item_portion_ranking_external import (
    MANIFEST as RANK_MANIFEST, PREVIOUS_EXTERNAL, SIDES, read_frozen,
)
from .nutrition5k_item_region_ablation import (
    CLASS_INDEX, EPOCHS, GRAM_COEFFICIENT, MANIFEST as REGIONS, REPORT_EPOCHS, RUN as REGION_RUN,
    load_cohort, per_split_metrics,
)
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G, RGB_RUN, SEEDS, head
from .nutrition5k_item_weight_bias import individual_losses
from .nutrition5k_pilot_data import OUT, ROOT
from .nutrition5k_unchanged_pairs import source_snapshots, timestamp
from .stability_study import log


MANIFEST = Path('research/portionnet/item-portion-coverage-v1/manifest.json')
RUN = Path('models/portionnet/runs/nutrition5k-item-portion-coverage-v1')
ARMS = {'whole_rgb': None, 'whole_rgb_center': 'center', 'whole_rgb_range': 'range'}
INGREDIENTS = {key: {f'ingr_{i:010d}' for i in ids} for key, _, ids in CLASSES}


def read_additions(path):
    manifest = read_frozen(path)
    rows = manifest['rows']
    by_role = {role: [] for role in ('center', 'range', 'holdout')}
    train_ids = set((ROOT / 'depth_train_ids.txt').read_text().split())
    test_ids = set((ROOT / 'depth_test_ids.txt').read_text().split()) | set((ROOT / 'rgb_test_ids.txt').read_text().split())
    pilot = read_frozen(OUT / 'dataset.json')
    prior_context = read_frozen(PREVIOUS_EXTERNAL)
    prior_rank = read_frozen(RANK_MANIFEST)
    blocked = {r['date_group'] for r in prior_context['rows']}
    blocked.update(r[f'{side}_date_group'] for r in prior_rank['rows'] for side in SIDES)
    pilot_dates = {r['date_group'] for r in pilot['rows']}
    pilot_val_dates = {r['date_group'] for r in pilot['rows'] if r['split'] == 'val'}
    pilot_ids = {r['dish_id'] for r in pilot['rows']}
    dishes = {row['dish_id'] for row in rows}
    assert len(dishes) == len(rows) and dishes <= train_ids and not dishes & (test_ids | pilot_ids)
    _, source = source_snapshots(dishes)
    assert sha256(ROOT / 'dish_metadata_cafe1.csv') == pilot['sources']['dish_metadata_cafe1.csv']
    frames = {}
    for row in rows:
        dish, key, role = row['dish_id'], row['class_key'], row['role']
        capture = datetime.fromtimestamp(timestamp(dish), timezone.utc).date().isoformat()
        assert capture == row['date_group'] and capture not in blocked | pilot_val_dates
        if role == 'holdout':
            assert capture not in pilot_dates
        total, ingredients = source[dish]
        known = INGREDIENTS[key] & ingredients.keys()
        assert len(known) == 1
        ingredient = next(iter(known))
        weight = float(ingredients[ingredient][1])
        assert math.isfinite(weight) and math.isclose(weight, row['weight_g'], abs_tol=1e-5)
        assert total > 0 and ITEM_MIN_G <= weight <= float(total) + .01
        raw_id = row.get('target_ingredient_id', row.get('ingredient_id', ingredient))
        assert raw_id == ingredient
        photo = Path(row['rgb_path'])
        digest = sha256(photo)
        assert digest == row['rgb_sha256']
        frames[dish] = photo, digest
        by_role[role].append({
            **row, 'target_ingredient_id': ingredient, 'sample_id': f'{dish}/{key}', 'weight_g': weight,
        })
    assert len({value[1] for value in frames.values()}) == len(frames)
    original = {role: {r['pair_id']: r for r in by_role[role]} for role in ('center', 'range')}
    center, broad = original['center'], original['range']
    assert len(center) == len(by_role['center']) == len(broad) == len(by_role['range'])
    assert set(center) == set(broad)
    same_date_counts = Counter(row['date_group'] for row in center.values()) == Counter(
        row['date_group'] for row in broad.values())
    for pair in center:
        a, b = center[pair], broad[pair]
        assert all(a[field] == b[field] for field in ('class_key', 'target_ingredient_id'))
        gap_days = abs((date.fromisoformat(a['date_group']) - date.fromisoformat(b['date_group'])).days)
        assert same_date_counts or gap_days <= 14
    held_dates = {r['date_group'] for r in by_role['holdout']}
    addon_dates = {r['date_group'] for role in ('center', 'range') for r in by_role[role]}
    assert not addon_dates & held_dates and held_dates and addon_dates
    for role in ('center', 'range'):
        by_role[role].sort(key=lambda r: r['pair_id'])
    assert by_role['holdout']
    return by_role, frames


def fit(run, arm, seed, rows, features, splits, normalization, prior_g, q3_g, stamp):
    seed_everything(seed)
    device = features.device
    class_np = np.array([CLASS_INDEX[r['class_key']] for r in rows])
    truth = np.array([row['weight_g'] for row in rows], dtype=np.float64)
    labels = torch.as_tensor(class_np, device=device)
    grams = torch.as_tensor(truth, dtype=torch.float32, device=device)
    priors, q3 = prior_g[class_np], q3_g[class_np]
    median_tensor = torch.as_tensor(priors, dtype=torch.float32, device=device)
    log_prior = torch.log1p(median_tensor)
    center, scale = normalization
    inputs = (features - center) / scale
    weight = head(inputs.shape[1]).to(device)
    torch.nn.init.zeros_(weight[-1].weight)
    torch.nn.init.zeros_(weight[-1].bias)
    init = state_hash(weight.state_dict())
    optim = torch.optim.AdamW(weight.parameters(), lr=.001, weight_decay=.01)
    train = splits['train']
    all_indices = torch.arange(len(rows), device=device)
    history, class_history, snapshots, schedule = [], [], [], []

    def predict(indices):
        delta = weight(inputs[indices]).gather(1, labels[indices, None]).squeeze(1)
        return individual_losses(delta + log_prior[indices], grams[indices], median_tensor[indices])

    for epoch in range(1, EPOCHS + 1):
        weight.train()
        batches = budget_batches(train, len(train), seed + epoch - 1)
        schedule.append(batches)
        batch_loss = []
        for batch in batches:
            optim.zero_grad(set_to_none=True)
            _, log_loss, gram_loss = predict(batch)
            objective = (log_loss + GRAM_COEFFICIENT * gram_loss).mean()
            assert torch.isfinite(objective)
            objective.backward()
            optim.step()
            batch_loss.append(float(objective.detach()))
        weight.eval()
        with torch.inference_mode():
            values = tuple(value.cpu().numpy().astype(np.float64) for value in predict(all_indices))
        assert all(np.isfinite(value).all() for value in values)
        for split, indices in splits.items():
            tags = {'arm': arm, 'seed': seed, 'epoch': epoch, 'split': split}
            groups, classes = per_split_metrics(indices, values, class_np, truth, priors, q3)
            for name, score in groups.items():
                score.setdefault('macro_class_mae_g', None)
                history.append({**tags, 'group': name, **score,
                                'optimization_batch_loss': mean(batch_loss) if split == 'train' else None})
            class_history.extend({**tags, 'class_key': key, **score} for key, score in classes.items())
            if epoch in REPORT_EPOCHS:
                for i in indices:
                    row = rows[i]
                    snapshots.append({
                        **tags, 'sample_id': row['sample_id'], 'dish_id': row['dish_id'], 'role': row['role'],
                        'class_key': row['class_key'], 'date_group': row['date_group'], 'truth_g': truth[i],
                        'prediction_g': float(values[0][i]), 'median_g': priors[i], 'q3_g': q3[i],
                    })

    replay = None
    if arm == 'whole_rgb':
        reference = torch.load(REGION_RUN / f'{arm}-seed{seed}.pt', map_location='cpu', weights_only=True)
        replay = max(float((value.cpu() - reference['weight'][key]).abs().max())
                     for key, value in weight.state_dict().items())
        assert replay == 0, f'Historical pure RGB parameters differ by {replay}'
    atomic_checkpoint(run / f'{arm}-seed{seed}.pt', {
        'arm': arm, 'seed': seed, 'epoch': EPOCHS, 'config_fingerprint': stamp,
        'mean': center.cpu(), 'scale': scale.cpu(), 'weight': weight.state_dict(),
        'training_class_medians_g': {key: float(prior_g[i]) for key, i in CLASS_INDEX.items()},
    })
    final = {r['split']: r for r in history if r['group'] == 'all' and r['epoch'] == EPOCHS}
    log(f'份量覆盖 {arm} 种子 {seed} 完成 {EPOCHS} 轮，新日期单项 MAE {final["holdout"]["mae_g"]:.2f} g。')
    return (history, class_history, snapshots), {
        'initialization_sha256': init, 'batch_schedule': fingerprint(schedule),
        'historical_rgb_checkpoint_max_delta': replay, 'final': final,
    }


def verify(run, results, selection, pilot_val, holdout):
    with (run / 'checkpoint-predictions.csv').open(newline='', encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
    wanted = sum(len(train) + len(pilot_val) + len(holdout) for train in selection.values())
    assert len(rows) == wanted * len(REPORT_EPOCHS) * len(SEEDS)
    keys = {(r['arm'], r['seed'], r['epoch'], r['split'], r['sample_id']) for r in rows}
    assert len(keys) == len(rows)
    for arm, training in selection.items():
        checked = {'train': training, 'val': pilot_val, 'holdout': holdout}
        for seed in SEEDS:
            final = results[arm][str(seed)]['final']
            for split, expected in checked.items():
                actual = [r for r in rows if (r['arm'], int(r['seed']), int(r['epoch']), r['split'])
                          == (arm, seed, EPOCHS, split)]
                assert {r['sample_id'] for r in actual} == {r['sample_id'] for r in expected}
                mae = mean(abs(float(r['prediction_g']) - float(r['truth_g'])) for r in actual)
                assert math.isclose(mae, final[split]['mae_g'], abs_tol=1e-9)
    return len(rows)


def run(args):
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old, excluded, dataset_hash = load_cohort(REGIONS)
    assert not excluded
    baseline_rows = [{**r, 'role': 'pilot_train'} for r in old if r['split'] == 'train']
    pilot_val = [{**r, 'role': 'pilot_val'} for r in old if r['split'] == 'val']
    additions, frames = read_additions(args.manifest)
    holdout = additions['holdout']
    rgb_path = RGB_RUN / 'rgb-features.npy'
    rgb_hash = sha256(rgb_path)
    reference = read_json(RGB_RUN / 'config.json')
    assert reference['data_fingerprint'] == dataset_hash and reference['rgb_sha256'] == rgb_hash
    encoded, encoder_hashes = encode_rgb(frames)
    original_rgb = torch.from_numpy(np.load(rgb_path, allow_pickle=False)).to(device)
    for r in old:
        vector = original_rgb[r['source_index']]
        encoded[r['dish_id']] = torch.cat((vector, vector.new_zeros(1281)))
    encoded = {key: value.to(device) for key, value in encoded.items()}
    anchor = torch.stack([encoded[r['dish_id']] for r in baseline_rows])
    center = anchor.mean(0)
    floor = torch.full_like(center, .1)
    floor[-1] = .01
    scale = torch.maximum(anchor.std(0, unbiased=False), floor)
    portion = [[r['weight_g'] for r in baseline_rows if CLASS_INDEX[r['class_key']] == i]
               for i in range(len(CLASSES))]
    priors, q3 = (np.array([np.quantile(values, quantile) for values in portion]) for quantile in (.5, .75))
    training = {arm: baseline_rows + additions[role] if role else baseline_rows for arm, role in ARMS.items()}
    assert all(not {r['date_group'] for r in rows} & {r['date_group'] for r in holdout + pilot_val}
               for rows in training.values())
    config = {
        'arms': ARMS, 'epochs': EPOCHS, 'seeds': list(SEEDS), 'dataset_fingerprint': dataset_hash,
        'manifest_sha256': sha256(args.manifest), 'region_manifest_sha256': sha256(REGIONS),
        'trainer_sha256': sha256(Path(__file__)), 'rgb_cache_sha256': rgb_hash, 'encoder_sha256': encoder_hashes,
        'cohort_by_arm': training, 'holdout_rows': holdout, 'pilot_val_rows': pilot_val,
        'normalization': 'Frozen full RGB mean/scale and class median/75% threshold computed only on prior 68 train items.',
        'comparison': 'center and range equal count and raw ingredient per pair; verify date balance or pair gap <=14 days',
        'primary_endpoint': 'Held-out dates individual-food MAE at fixed epoch 50; same true category given in all arms',
        'official_test_evaluations': 0, 'device': str(device),
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', config)
    log(f'份量覆盖对照启动，原训练 {len(baseline_rows)} 条，匹配新增每组 {len(additions["center"])} 条，新日期评估 {len(holdout)} 条。')
    results = {key: {} for key in ARMS}
    tables = [[], [], []]
    stamp = fingerprint(config)
    for seed in SEEDS:
        for arm, rows in training.items():
            complete = rows + pilot_val + holdout
            features = torch.stack([encoded[r['dish_id']] for r in complete])
            splits = {'train': list(range(len(rows))),
                      'val': list(range(len(rows), len(rows) + len(pilot_val))),
                      'holdout': list(range(len(rows) + len(pilot_val), len(complete)))}
            outputs, summary = fit(args.run, arm, seed, complete, features, splits, (center, scale), priors, q3, stamp)
            results[arm][str(seed)] = summary
            for table, output in zip(tables, outputs):
                table.extend(output)
        matched = [results[arm][str(seed)] for arm in ARMS]
        assert len({r['initialization_sha256'] for r in matched}) == 1
        assert matched[1]['batch_schedule'] == matched[2]['batch_schedule']
    filenames = ('epoch-metrics.csv', 'class-epoch-metrics.csv', 'checkpoint-predictions.csv')
    for name, table in zip(filenames, tables):
        save_csv(args.run / name, table)
    verified = verify(args.run, results, training, pilot_val, holdout)
    atomic_json(args.run / 'summary.json', {
        'arms': results, 'verified_saved_predictions': verified, 'official_test_evaluations': 0,
        'new_coverage': {role: {'items': len(rows), 'dates': len({r['date_group'] for r in rows}),
                               'classes': dict(Counter(r['class_key'] for r in rows))}
                         for role, rows in additions.items()},
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--run', type=Path, default=RUN)
    run(parser.parse_args())
