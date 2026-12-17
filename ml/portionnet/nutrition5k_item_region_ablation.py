"""Matched per-item weight ablation with visually reviewed Nutrition5k regions."""

import argparse
import csv
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, ViT_B_16_Weights

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, seed_everything, sha256
from .compare_frozen_students import load_backbones, state_hash
from .compare_subset import save_csv
from .dataset import image_tensor
from .generalization_controls import SmallHeadNet, budget_batches
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G, RGB_RUN, SEEDS, head, load_targets
from .nutrition5k_item_weight_bias import individual_losses, statistics
from .nutrition5k_pilot_data import OUT, ROOT
from .stability_study import log


MANIFEST = Path('research/portionnet/item-region-ablation-v1/manifest.json')
RUN = Path('models/portionnet/runs/nutrition5k-item-region-ablation-v1')
ARMS = ('whole_rgb', 'whole_rgb_plus_roi', 'whole_rgb_plus_roi_area')
EPOCHS = 50
REPORT_EPOCHS = (1, 10, 25, 50)
GRAM_COEFFICIENT = .5
CLASS_INDEX = {key: i for i, (key, _, _) in enumerate(CLASSES)}


def load_cohort(manifest):
    original = read_json(OUT / 'dataset.json')
    original_content = {key: value for key, value in original.items() if key != 'fingerprint'}
    assert fingerprint(original_content) == original['fingerprint']
    original_rows = {row['dish_id']: (index, row) for index, row in enumerate(original['rows'])}
    measured = load_targets(original)
    test_ids = set((ROOT / 'depth_test_ids.txt').read_text().split())
    region_data = read_json(manifest)
    expected_hash = region_data.pop('fingerprint')
    assert fingerprint(region_data) == expected_hash
    assert all(sha256(path) == digest for path, digest in region_data['sources_sha256'].items())
    rows = [row for row in region_data['rows'] if row['reviewed'] is True]
    assert len({(row['dish_id'], row['class_key']) for row in rows}) == len(rows)
    train_labels = {row['class_key'] for row in rows if row['split'] == 'train'}
    excluded = [
        row['sample_id'] for row in rows
        if row['split'] == 'val' and row['class_key'] not in train_labels
    ]
    rows = [row for row in rows if row['sample_id'] not in excluded]
    assert len({row['sample_id'] for row in rows}) == len(rows)
    for row in rows:
        dish, key = row['dish_id'], row['class_key']
        source_index, source = original_rows[dish]
        assert dish not in test_ids and source['official_split'] == 'depth_train'
        assert source['split'] == row['split'] and source['date_group'] == row['date_group']
        expected = measured[source_index, CLASS_INDEX[key]]
        assert expected >= ITEM_MIN_G and math.isclose(expected, row['weight_g'], abs_tol=1e-4)
        rgb_path = Path(row['rgb_path'])
        assert rgb_path.resolve() == (ROOT / 'imagery' / dish / 'rgb.png').resolve()
        for field in ('rgb', 'mask', 'plate_mask'):
            file = Path(row[f'{field}_path'])
            digest = sha256(file)
            assert row.get(f'{field}_sha256', digest) == digest
            row[f'{field}_sha256'] = digest
        row['source_index'] = source_index
    groups = {split: {row['date_group'] for row in rows if row['split'] == split}
              for split in ('train', 'val')}
    if not groups['train'] or not groups['val']:
        raise ValueError('The reviewed regions lack a usable training and validation overlap.')
    assert not groups['train'] & groups['val']
    return rows, excluded, original['fingerprint']


def region_input(row):
    with Image.open(row['rgb_path']) as image:
        rgb = np.asarray(image.convert('RGB'))
    with Image.open(row['mask_path']) as image:
        target = np.asarray(image.convert('L')) > 0
    with Image.open(row['plate_mask_path']) as image:
        plate = np.asarray(image.convert('L')) > 0
    assert target.shape == plate.shape == rgb.shape[:2]
    assert target.any() and plate.any()
    in_plate_fraction = np.count_nonzero(target & plate) / int(plate.sum())
    assert math.isclose(in_plate_fraction, row['plate_area_fraction'], abs_tol=1e-7)
    y, x = np.where(target)
    left, right = int(x.min()), int(x.max()) + 1
    top, bottom = int(y.min()), int(y.max()) + 1
    pad = max(2, round(.1 * max(right - left, bottom - top)))
    crop = np.s_[max(0, top - pad):bottom + pad, max(0, left - pad):right + pad]
    neutral_rgb = np.array([124, 116, 104], dtype=np.uint8)
    masked_crop = np.where(target[crop][..., None], rgb[crop], neutral_rgb)
    return image_tensor(Image.fromarray(masked_crop))


def encode_regions(rows, device, run):
    weights = {
        'vit': ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
        'resnet': ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
    }
    encoder = SmallHeadNet(92)
    load_backbones(encoder, weights)
    encoder.requires_grad_(False).to(device).eval()
    images = [region_input(row) for row in rows]
    with torch.inference_mode():
        encoded = torch.cat([
            encoder.encode(torch.stack(images[i:i + 16]).to(device)).cpu()
            for i in range(0, len(images), 16)
        ])
    np.save(run / 'roi-features.npy', encoded.numpy(), allow_pickle=False)
    return encoded.to(device)


def per_split_metrics(indices, values, labels, truth, medians, q3):
    prediction, log_loss, gram_loss = (x[indices] for x in values)
    truth_g, median_g = truth[indices], medians[indices]
    high = truth_g > q3[indices]
    class_values = labels[indices]

    def measure(mask):
        return statistics(mask, truth_g, prediction, median_g, log_loss, gram_loss, GRAM_COEFFICIENT)

    all_items = np.ones(len(indices), dtype=bool)
    groups = {'all': measure(all_items), 'above_train_class_q3': measure(high),
              'at_or_below_train_class_q3': measure(~high)}
    by_class = {key: measure(class_values == index) for key, index in CLASS_INDEX.items()
                if (class_values == index).any()}
    groups['all']['macro_class_mae_g'] = mean(row['mae_g'] for row in by_class.values())
    return groups, by_class


def fit(run, arm, seed, features, rows, groups, truth, classes, stamp):
    seed_everything(seed)
    device = features.device
    train = groups['train']
    center = features[train].mean(0)
    # Standardize appearance and the dimensionless area on training rows only.
    scale_floor = torch.full_like(center, .1)
    scale_floor[-1] = .01
    scale = torch.maximum(features[train].std(0, unbiased=False), scale_floor)
    inputs = (features - center) / scale
    grams = torch.tensor(truth, dtype=torch.float32, device=device)
    labels = torch.tensor(classes, dtype=torch.int64, device=device)
    portions = {index: truth[train][classes[train] == index] for index in set(classes)}
    medians = np.array([np.median(portions[index]) for index in classes])
    q3 = np.array([np.quantile(portions[index], .75) for index in classes])
    median_tensor = torch.tensor(medians, dtype=torch.float32, device=device)
    log_median = torch.log1p(median_tensor)
    weight = head(inputs.shape[1]).to(device)
    torch.nn.init.zeros_(weight[-1].weight)
    torch.nn.init.zeros_(weight[-1].bias)
    init_hash = state_hash(weight.state_dict())
    optim = torch.optim.AdamW(weight.parameters(), lr=.001, weight_decay=.01)
    metrics, class_metrics, predictions, schedules = [], [], [], []
    ids = torch.arange(len(rows), device=device)

    def predict(batch):
        residual = weight(inputs[batch]).gather(1, labels[batch, None]).squeeze(1)
        return individual_losses(residual + log_median[batch], grams[batch], median_tensor[batch])

    for epoch in range(1, EPOCHS + 1):
        weight.train()
        batch_losses = []
        batches = budget_batches(train, len(train), seed + epoch - 1)
        schedules.append(batches)
        for batch in batches:
            optim.zero_grad(set_to_none=True)
            _, log_loss, gram_loss = predict(batch)
            objective = (log_loss + GRAM_COEFFICIENT * gram_loss).mean()
            assert torch.isfinite(objective)
            objective.backward()
            optim.step()
            batch_losses.append(float(objective.detach()))
        weight.eval()
        with torch.inference_mode():
            values = tuple(out.cpu().numpy().astype(np.float64) for out in predict(ids))
        assert all(np.isfinite(value).all() for value in values)
        for split, split_ids in groups.items():
            scores, by_class = per_split_metrics(split_ids, values, classes, truth, medians, q3)
            tags = {'arm': arm, 'seed': seed, 'epoch': epoch, 'split': split}
            for name, score in scores.items():
                score.setdefault('macro_class_mae_g', None)
                metrics.append({**tags, 'group': name, **score,
                                'optimization_batch_loss': mean(batch_losses) if split == 'train' else None})
            class_metrics.extend({**tags, 'class_key': key, **score} for key, score in by_class.items())
            if epoch in REPORT_EPOCHS:
                for idx in split_ids:
                    row = rows[idx]
                    prediction_g = float(values[0][idx])
                    predictions.append({
                        **tags, 'sample_id': row['sample_id'], 'dish_id': row['dish_id'],
                        'date_group': row['date_group'], 'class_key': row['class_key'],
                        'true_g': truth[idx], 'train_class_median_g': medians[idx],
                        'prediction_g': prediction_g, 'error_g': prediction_g - truth[idx],
                        'train_class_q3_g': q3[idx], 'above_train_class_q3': truth[idx] > q3[idx],
                        'plate_area_fraction': row['plate_area_fraction'],
                    })
    atomic_checkpoint(run / f'{arm}-seed{seed}.pt', {
        'arm': arm, 'seed': seed, 'epoch': EPOCHS, 'config_fingerprint': stamp,
        'weight': weight.state_dict(), 'mean': center.cpu(), 'scale': scale.cpu(),
        'training_class_medians_g': {key: float(np.median(portions[index]))
                                     for key, index in CLASS_INDEX.items() if index in portions},
    })
    final = next(r for r in metrics if (r['split'], r['group'], r['epoch']) == ('val', 'all', EPOCHS))
    log(f'逐项区域对照 {arm}，种子 {seed} 完成 {EPOCHS} 轮，验证 MAE {final["mae_g"]:.2f} g。')
    return metrics, class_metrics, predictions, {'init': init_hash, 'batch_order': fingerprint(schedules)}


def verify_and_summarize(run, metrics, rows, divisors):
    with (run / 'checkpoint-predictions.csv').open(newline='', encoding='utf-8') as source:
        predictions = list(csv.DictReader(source))
    expected = len(ARMS) * len(SEEDS) * len(REPORT_EPOCHS) * len(rows)
    assert len(predictions) == expected
    unique = {(r['arm'], r['seed'], r['epoch'], r['sample_id']) for r in predictions}
    assert len(unique) == expected
    validation_rows = {r['sample_id'] for r in rows if r['split'] == 'val'}
    final_scores = {(r['arm'], r['seed'], r['group']): r for r in metrics
                    if r['split'] == 'val' and r['epoch'] == EPOCHS}
    dev = {}
    for arm in ARMS:
        dev[arm] = {}
        for seed in SEEDS:
            selected = [
                row for row in predictions
                if (row['arm'], int(row['seed']), int(row['epoch']), row['split']) == (arm, seed, EPOCHS, 'val')
            ]
            assert len(selected) == divisors['val']
            assert {row['sample_id'] for row in selected} == validation_rows
            errors = np.array([float(row['prediction_g']) - float(row['true_g']) for row in selected])
            saved = final_scores[(arm, seed, 'all')]
            assert math.isclose(np.abs(errors).mean(), saved['mae_g'], abs_tol=1e-6)
            assert math.isclose(errors.mean(), saved['bias_g'], abs_tol=1e-6)
            dates = sorted({row['date_group'] for row in selected})
            per_date = {date: float(np.abs(errors[[row['date_group'] == date for row in selected]]).mean())
                        for date in dates}
            dev[arm][str(seed)] = {**saved, 'mae_by_date_g': per_date,
                                  'high_portion': final_scores[(arm, seed, 'above_train_class_q3')],
                                  'other_portions': final_scores[(arm, seed, 'at_or_below_train_class_q3')]}
    return dev, len(predictions)


def run(args):
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.environ.setdefault('TORCH_HOME', str(Path('.cache/portionnet-weights').resolve()))
    rows, excluded, dataset_hash = load_cohort(args.manifest)
    indices = {split: [i for i, row in enumerate(rows) if row['split'] == split] for split in ('train', 'val')}
    rgb_cache = RGB_RUN / 'rgb-features.npy'
    rgb_hash = sha256(rgb_cache)
    reference = read_json(RGB_RUN / 'config.json')
    assert rgb_hash == reference['rgb_sha256'] and dataset_hash == reference['data_fingerprint']
    protocol = {
        'manifest_sha256': sha256(args.manifest), 'dataset_fingerprint': dataset_hash,
        'rgb_cache_sha256': rgb_hash, 'source_sha256': sha256(Path(__file__)), 'seeds': list(SEEDS),
        'runs': list(ARMS), 'epochs': EPOCHS, 'report_epochs': list(REPORT_EPOCHS),
        'official_test_evaluations': 0, 'conditioning': 'true item class and reviewed target region',
        'model': 'frozen shared ViT-B/16 + ResNet18; 2561 -> 128 -> 8 item regression',
        'device': str(device),
        'torch_version': str(torch.__version__),
        'held_fixed': 'reviewed rows, training targets, width, initialization, batch order, loss, fixed epoch',
        'loss': 'SmoothL1(log1p grams) + 0.5 * SmoothL1(grams / training class median), beta 0.2',
        'roi': 'tight crop with 10% pad, neutral RGB outside mask, same 224px letterbox as full frame',
        'area': 'target pixels intersecting the proposed plate divided by proposed plate pixels',
        'sampling': 'original date split, same items for all arms, validation classes absent in training excluded',
        'excluded_val_items_no_train_class': excluded, 'rows': rows,
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', protocol)
    log(f'逐项区域对照启动，训练 {len(indices["train"])} 项，验证 {len(indices["val"])} 项，三个固定 50 轮方案。')
    full = torch.from_numpy(np.load(rgb_cache, allow_pickle=False)).to(device)
    full = full[[r['source_index'] for r in rows]]
    roi = encode_regions(rows, device, args.run)
    assert torch.isfinite(full).all() and torch.isfinite(roi).all()
    assert full.shape == roi.shape == (len(rows), 1280)
    area = torch.tensor([r['plate_area_fraction'] for r in rows], device=device).unsqueeze(1)
    assert ((area > 0) & (area < 1)).all()
    inputs = dict(zip(ARMS, (
        torch.cat([full, torch.zeros_like(roi), torch.zeros_like(area)], dim=1),
        torch.cat([full, roi, torch.zeros_like(area)], dim=1),
        torch.cat([full, roi, area], dim=1),
    )))
    truth = np.array([r['weight_g'] for r in rows], dtype=np.float64)
    classes = np.array([CLASS_INDEX[r['class_key']] for r in rows], dtype=np.int64)
    metrics, per_class, predictions, audit = [], [], [], {}
    config_stamp = fingerprint(protocol)
    for seed in SEEDS:
        for arm in ARMS:
            scores, class_scores, outputs, matched = fit(
                args.run, arm, seed, inputs[arm], rows, indices, truth, classes, config_stamp)
            metrics.extend(scores)
            per_class.extend(class_scores)
            predictions.extend(outputs)
            if seed in audit:
                assert matched == audit[seed], 'Paired trials must match initialization and batches'
            audit[seed] = matched
    save_csv(args.run / 'epoch-metrics.csv', metrics)
    save_csv(args.run / 'class-epoch-metrics.csv', per_class)
    save_csv(args.run / 'checkpoint-predictions.csv', predictions)
    dev, verified = verify_and_summarize(args.run, metrics, rows, {k: len(v) for k, v in indices.items()})
    coverage = {split: {
        'classes': dict(Counter(rows[i]['class_key'] for i in ids)),
        'dates': dict(Counter(rows[i]['date_group'] for i in ids)),
        'dishes': len({rows[i]['dish_id'] for i in ids}),
    } for split, ids in indices.items()}
    atomic_json(args.run / 'summary.json', {
        'coverage': coverage, 'validation': dev, 'verified_predictions': verified,
        'paired_initialization_and_batches': audit, 'roi_cache_sha256': sha256(args.run / 'roi-features.npy'),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--run', type=Path, default=RUN)
    run(parser.parse_args())
