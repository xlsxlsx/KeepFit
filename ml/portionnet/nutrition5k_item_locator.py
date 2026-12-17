"""Train automatic per-class food localization and predict each detected item's mass."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .dataset import image_tensor
from .generalization_controls import budget_batches
from .nutrition5k_item_spatial_features import load_frozen_encoder, spatial_maps
from .nutrition5k_item_weight import CLASSES, EPOCHS, ITEM_MIN_G, RUN as GLOBAL, SEEDS, THRESHOLD, head
from .nutrition5k_item_weight_bias import individual_losses
from .stability_study import log


DATA = Path('research/portionnet/item-locator-v1')
RUN = Path('models/portionnet/runs/nutrition5k-item-locator-v1')
ARMS = ('global', 'auto_weak_global_weight', 'auto_region_global_weight', 'auto_region_local_weight')
KEYS = [key for key, _, _ in CLASSES]
CELLS = 14
REGION_WEIGHT = .5
LOG_REGION_RATIO = math.log(.5)


def read_data(directory, device):
    info = read_json(directory / 'rows.json')
    assert info['fingerprint'] == fingerprint({k: v for k, v in info.items() if k != 'fingerprint'})
    assert info['class_keys'] == KEYS and info['official_test_evaluations'] == 0
    assert all(sha256(path) == expected for path, expected in info['sources_sha256'].items())
    archive = directory / 'dataset.npz'
    assert sha256(archive) == info['archive_sha256']
    audit = read_json(directory / 'feature-audit.json')
    assert audit['output_sha256'] == info['archive_sha256'] and audit['rows_sha256'] == sha256(directory / 'rows.json')
    rows = info['rows']
    with np.load(archive, allow_pickle=False) as a:
        assert a['dish_ids'].tolist() == [r['dish_id'] for r in rows]
        arrays = {k: torch.from_numpy(a[k]).to(device) for k in
                  ('full_rgb', 'maps', 'grams', 'mask_fraction', 'mask_valid', 'grid_content_fraction')}
    n = len(rows)
    assert arrays['maps'].shape == (n, 1280, CELLS, CELLS)
    assert arrays['full_rgb'].shape == (n, 1280) and arrays['grams'].shape == arrays['mask_valid'].shape == (n, len(KEYS))
    assert arrays['mask_fraction'].shape == (n, len(KEYS), CELLS, CELLS)
    assert arrays['grid_content_fraction'].shape == (CELLS, CELLS)
    assert all(torch.isfinite(a).all() for a in arrays.values())
    assert not (arrays['mask_valid'] & (arrays['grams'] < ITEM_MIN_G)).any()
    return rows, arrays, sha256(directory / 'rows.json'), audit


def locator():
    return nn.Sequential(nn.Conv2d(1280, 48, 1), nn.ReLU(), nn.Conv2d(48, len(KEYS), 1))


def heat_measure(logits, content):
    spatial_log = logits.flatten(2) + content.flatten().clamp_min(1e-20).log()
    evidence = torch.logsumexp(spatial_log, dim=-1) - content.sum().log()
    positional = spatial_log.log_softmax(-1)
    active_logits = logits.masked_fill(content < 1e-8, -float('inf'))
    peak = active_logits.amax(dim=(2, 3), keepdim=True)
    mask = (active_logits >= peak + LOG_REGION_RATIO) * content
    return evidence, positional, mask


def region_targets(mask):
    areas = mask.flatten(2)
    return areas / areas.sum(-1, keepdim=True).clamp_min(1e-20)


def fit_locator(maps, grams, masks, reviewed, content, train, seed, supervised, trace):
    seed_everything(seed)
    device = maps.device
    pixels = maps[train]
    mean_map = pixels.mean((0, 2, 3), keepdim=True)
    scale = pixels.std((0, 2, 3), unbiased=False, keepdim=True).clamp_min(.1)
    model = locator().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    present = grams >= ITEM_MIN_G
    known = present | (grams == 0)
    count = present[train].sum(0)
    assert (count > 0).all()
    class_balance = ((known[train].sum(0) - count) / count).sqrt()
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        image_losses, mask_losses = [], []
        for batch in budget_batches(train, len(train), seed + epoch - 1):
            optim.zero_grad(set_to_none=True)
            logits = model((maps[batch] - mean_map) / scale)
            evidence, position, _ = heat_measure(logits, content)
            image_loss = F.binary_cross_entropy_with_logits(
                evidence, present[batch].float(), pos_weight=class_balance, reduction='none')[known[batch]].mean()
            target = region_targets(masks[batch])
            local = -(target * position).sum(-1)
            eligible = reviewed[batch]
            mask_loss = (local * eligible).sum() / eligible.sum().clamp_min(1)
            loss = image_loss + REGION_WEIGHT * mask_loss if supervised else image_loss
            assert torch.isfinite(loss)
            loss.backward()
            optim.step()
            if trace:
                image_losses.append(float(image_loss.detach()))
                mask_losses.append(float(mask_loss.detach()))
        if trace:
            history.append({'epoch': epoch, 'image_loss': mean(image_losses), 'observed_mask_loss': mean(mask_losses)})
    return {'weight': model.state_dict(), 'mean': mean_map, 'scale': scale}, history


def locator_outputs(stored, maps, content):
    model = locator().to(maps.device).eval()
    model.load_state_dict(stored['weight'])
    with torch.inference_mode():
        logits = model((maps - stored['mean']) / stored['scale'])
        evidence, position, mask = heat_measure(logits, content)
        attention = position.exp().reshape(logits.shape)
        pooled = torch.einsum('nchw,nkhw->nkc', maps, attention)
        area = mask.sum(dim=(2, 3)).unsqueeze(-1) / content.sum()
        points = logits.flatten(2).masked_fill(content.flatten() < 1e-8, -float('inf')).argmax(2)
    return evidence.sigmoid(), pooled, area, mask, points


def fold_local_features(data, rows, train, supervised_output, seed):
    maps, grams, masks, valid, content = (data[k] for k in
                                        ('maps', 'grams', 'mask_fraction', 'mask_valid', 'grid_content_fraction'))
    pooled, area = (a.clone() for a in supervised_output[1:3])
    dates = sorted({rows[i]['date_group'] for i in train})
    folds = []
    for date in dates:
        inside = [i for i in train if rows[i]['date_group'] != date]
        held = [i for i in train if rows[i]['date_group'] == date]
        state, _ = fit_locator(maps, grams, masks, valid, content, inside, seed, True, False)
        result = locator_outputs(state, maps[held], content)
        pooled[held], area[held] = result[1:3]
        folds.append({'held_date': date, 'held_dishes': len(held), 'training_dishes': len(inside)})
    return pooled, area, folds


def mass_features(full, pooled, area, local):
    broadcast = full.unsqueeze(1).expand(-1, len(KEYS), -1)
    return torch.cat((broadcast, pooled if local else torch.zeros_like(pooled),
                      area if local else torch.zeros_like(area)), dim=-1)


def estimate_mass(stored, features):
    model = head(features.shape[-1]).to(features.device).eval()
    model.load_state_dict(stored['weight'])
    with torch.inference_mode():
        residual = model((features - stored['mean']) / stored['scale']).diagonal(dim1=1, dim2=2)
        return torch.expm1(residual + stored['median'].log1p()).clamp_min(0)


def fit_mass(features, grams, train, seed):
    seed_everything(seed)
    device = features.device
    present = grams >= ITEM_MIN_G
    medians = torch.stack([grams[train, i][present[train, i]].quantile(.5) for i in range(len(KEYS))])
    subset = features[train][present[train]]
    center = subset.mean(0)
    floor = torch.full_like(center, .1)
    floor[-1] = .01
    scale = torch.maximum(subset.std(0, unbiased=False), floor)
    inputs = (features - center) / scale
    model = head(inputs.shape[-1]).to(device)
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    logs = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []
        for batch in budget_batches(train, len(train), seed + epoch - 1):
            selected = present[batch]
            if not selected.any():
                continue
            opt.zero_grad(set_to_none=True)
            residual = model(inputs[batch]).diagonal(dim1=1, dim2=2)
            prediction = residual + medians.log1p()
            _, log_loss, gram_loss = individual_losses(prediction[selected], grams[batch][selected],
                                                       medians.expand_as(prediction)[selected])
            objective = (log_loss + .5 * gram_loss).mean()
            assert torch.isfinite(objective)
            objective.backward()
            opt.step()
            losses.append(float(objective.detach()))
        logs.append({'epoch': epoch, 'weight_loss': mean(losses)})
    return {'weight': model.state_dict(), 'mean': center, 'scale': scale, 'median': medians}, logs


def global_probability(stored, full):
    model = head(full.shape[-1]).to(full.device).eval()
    model.load_state_dict(stored['recognition'])
    with torch.inference_mode():
        return model((full - stored['mean']) / stored['scale']).sigmoid()


def measure(rows, data, states, ids, seed, split):
    full, maps, grams, masks, reviewed = (data[k][ids] for k in
                                         ('full_rgb', 'maps', 'grams', 'mask_fraction', 'mask_valid'))
    content = data['grid_content_fraction']
    weak = locator_outputs(states['weak'], maps, content)
    spatial = locator_outputs(states['spatial'], maps, content)
    global_mass = estimate_mass(states['whole_mass'], mass_features(full, spatial[1], spatial[2], False))
    local_mass = estimate_mass(states['local_mass'], mass_features(full, spatial[1], spatial[2], True))
    probability = (global_probability(states['global'], full), weak[0], spatial[0], spatial[0])
    weight = (global_mass, global_mass, global_mass, local_mass)
    box_results, spatial_audit, scores = [], [], []
    for arm, probs, estimates, region in zip(ARMS, probability, weight, (None, weak, spatial, spatial), strict=True):
        assert torch.isfinite(estimates).all() and (estimates >= 0).all()
        found = probs >= THRESHOLD
        for pos, i in enumerate(ids):
            row = rows[i]
            for c, key in enumerate(KEYS):
                tag = {'arm': arm, 'seed': seed, 'split': split, 'dish_id': row['dish_id'],
                       'date_group': row['date_group'], 'class_key': key, 'detected': bool(found[pos, c])}
                scores.append({**tag, 'probability': float(probs[pos, c]), 'truth_g': float(grams[pos, c]),
                               'prediction_g': float(estimates[pos, c]),
                               'median_g': float(states['whole_mass']['median'][c])})
                if region is None:
                    continue
                proposed = region[3][pos, c]
                if bool(found[pos, c]):
                    coords = proposed.nonzero().cpu().tolist()
                    box_results.append({**tag, 'cells_yx': coords})
                if bool(reviewed[pos, c]):
                    true = masks[pos, c]
                    spatial_audit.append({
                        **tag, 'intersection_cells': float(torch.minimum(proposed, true).sum()),
                        'predicted_cells': float(proposed.sum()), 'true_cells': float(true.sum()),
                        'pointing_hit': bool(true.flatten()[region[4][pos, c]] > 0),
                    })
    return scores, spatial_audit, box_results


def train(args, device):
    rows, data, manifest_hash, audit = read_data(args.data, device)
    train_ids, val_ids = ([i for i, r in enumerate(rows) if r['split'] == split] for split in ('train', 'val'))
    assert len(train_ids) == 90 and len(val_ids) == 30
    assert not {rows[i]['date_group'] for i in train_ids} & {rows[i]['date_group'] for i in val_ids}
    maps, grams, masks, reviewed, content = (data[k] for k in
                                             ('maps', 'grams', 'mask_fraction', 'mask_valid', 'grid_content_fraction'))
    global_config = read_json(GLOBAL / 'config.json')
    config = {
        'arms': list(ARMS), 'seeds': list(SEEDS), 'epochs': EPOCHS, 'rows': rows,
        'threshold': THRESHOLD, 'min_g': ITEM_MIN_G, 'rows_sha256': manifest_hash, 'feature_sha256': audit['output_sha256'],
        'trainer_sha256': sha256(Path(__file__)), 'global_config_sha256': sha256(GLOBAL / 'config.json'),
        'official_test_evaluations': 0, 'device': str(device),
        'localizer': 'Conv1x1 1280->48->8; log-mean-exp image MIL pooling with BCE supervision',
        'region_loss': '0.5 cross-entropy between spatial log-probabilities and reviewed area distribution; only reviewed tags',
        'weight_protocol': 'same SmoothL1(log1p grams) + .5 normalized gram loss; medians train only',
        'local_weight_features': 'full RGB plus predicted heatmap pooled features and half-peak grid area, train computed leave-one-date-out',
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', config)
    stamp = fingerprint(config)
    all_scores, all_masks, boxes, history, folds = [], [], [], [], {}
    for seed in SEEDS:
        old = torch.load(GLOBAL / f'seed{seed}' / 'model.pt', map_location=device, weights_only=True)
        assert old['stamp'] == fingerprint(global_config) and old['epoch'] == EPOCHS
        weak, weak_log = fit_locator(maps, grams, masks, reviewed, content, train_ids, seed, False, True)
        spatial, loc_log = fit_locator(maps, grams, masks, reviewed, content, train_ids, seed, True, True)
        automatic = locator_outputs(spatial, maps, content)
        pooled, area, folds[str(seed)] = fold_local_features(data, rows, train_ids, automatic, seed)
        whole_mass, whole_log = fit_mass(mass_features(data['full_rgb'], pooled, area, False), grams, train_ids, seed)
        local_mass, local_log = fit_mass(mass_features(data['full_rgb'], pooled, area, True), grams, train_ids, seed)
        states = {'global': {k: old[k] for k in ('recognition', 'mean', 'scale')}, 'weak': weak, 'spatial': spatial,
                  'whole_mass': whole_mass, 'local_mass': local_mass}
        atomic_checkpoint(args.run / f'seed{seed}.pt', {'models': states, 'seed': seed, 'epoch': EPOCHS, 'fingerprint': stamp})
        metrics, masks_by_class, bbox = measure(rows, data, states, val_ids, seed, 'val')
        all_scores.extend(metrics)
        all_masks.extend(masks_by_class)
        boxes.extend(bbox)
        for name, trace in (('weak_locator', weak_log), ('region_locator', loc_log),
                            ('whole_mass', whole_log), ('local_mass', local_log)):
            history.extend({'model': name, 'seed': seed, 'epoch': row['epoch'], 'image_loss': row.get('image_loss'),
                            'observed_mask_loss': row.get('observed_mask_loss'), 'weight_loss': row.get('weight_loss')}
                           for row in trace)
        log(f'自动逐项定位与估重种子 {seed} 完成 50 轮，并生成训练日期留出定位。')
    save_csv(args.run / 'predictions.csv', all_scores)
    save_csv(args.run / 'mask-metrics.csv', all_masks)
    save_csv(args.run / 'epoch-loss.csv', history)
    atomic_json(args.run / 'localization-grids.json', boxes)
    atomic_json(args.run / 'summary.json', {
        'train_dates': len({rows[i]['date_group'] for i in train_ids}), 'oof_folds': folds, 'val_predictions': len(all_scores),
        'val_masks': len(all_masks), 'weights_sha256': {str(seed): sha256(args.run / f'seed{seed}.pt') for seed in SEEDS},
    })


def checkpoint(run, seed, device):
    model = torch.load(run / f'seed{seed}.pt', map_location=device, weights_only=True)
    assert model['seed'] == seed and model['epoch'] == EPOCHS
    assert model['fingerprint'] == fingerprint(read_json(run / 'config.json'))
    return model['models']


def evaluate_external(args, device):
    rows, data, manifest_hash, audit = read_data(args.external, device)
    config = read_json(args.run / 'config.json')
    assert not {r['dish_id'] for r in rows} & {r['dish_id'] for r in config['rows']}
    assert not {r['date_group'] for r in rows} & {r['date_group'] for r in config['rows'] if r['split'] == 'train'}
    scores, boxes = [], []
    for seed in SEEDS:
        prediction, _, grids = measure(rows, data, checkpoint(args.run, seed, device),
                                       list(range(len(rows))), seed, 'external')
        scores.extend(prediction)
        boxes.extend(grids)
    save_csv(args.run / 'external-predictions.csv', scores)
    atomic_json(args.run / 'external-localization-grids.json', boxes)
    atomic_json(args.run / 'external-evaluation.json', {
        'rows': rows, 'features_sha256': audit['output_sha256'], 'rows_sha256': manifest_hash,
        'predictions_sha256': sha256(args.run / 'external-predictions.csv'), 'official_test_evaluations': 0,
    })


def letterbox(width, height, device):
    # PIL's pad uses round-to-nearest resizing and a centered integer offset.
    resized = ImageOps.contain(Image.new('L', (width, height)), (224, 224)).size
    w, h = resized
    x, y = round((224 - w) / 2), round((224 - h) / 2)
    cells = torch.arange(CELLS, dtype=torch.float32, device=device) * 16
    wx = ((cells + 16).clamp(max=x + w) - cells.clamp(min=x)).clamp_min(0) / 16
    wy = ((cells + 16).clamp(max=y + h) - cells.clamp(min=y)).clamp_min(0) / 16
    return wy[:, None] * wx, (x, y, w, h)


def predict_photo(args, device):
    states = checkpoint(args.run, args.seed, device)
    encoder, _ = load_frozen_encoder(device)
    with Image.open(args.image) as raw:
        photo = ImageOps.exif_transpose(raw).convert('RGB')
    width, height = photo.size
    content, (x, y, w, h) = letterbox(width, height, device)
    inputs = image_tensor(photo).unsqueeze(0).to(device)
    with torch.inference_mode():
        full, vit, resnet = spatial_maps(encoder, inputs)
        features = torch.cat((vit, F.interpolate(resnet, (CELLS, CELLS), mode='bilinear', align_corners=False)), dim=1)
        probs, pooled, area, regions, _ = locator_outputs(states['spatial'], features, content)
        weight = estimate_mass(states['local_mass'], mass_features(full, pooled, area, True))
    items = []
    for c, (key, name, _) in enumerate(CLASSES):
        if probs[0, c] < THRESHOLD:
            continue
        coords = regions[0, c].nonzero().cpu().tolist()
        left, right = min(xs for _, xs in coords), max(xs for _, xs in coords) + 1
        top, bottom = min(ys for ys, _ in coords), max(ys for ys, _ in coords) + 1
        box = [round(min(width, max(0, (left * 16 - x) * width / w))),
               round(min(height, max(0, (top * 16 - y) * height / h))),
               round(min(width, max(0, (right * 16 - x) * width / w))),
               round(min(height, max(0, (bottom * 16 - y) * height / h)))]
        items.append({'food_id': key, 'food': name, 'estimated_grams': round(float(weight[0, c]), 1),
                      'confidence': round(float(probs[0, c]), 4), 'box_xyxy': box})
    print(json.dumps({'items': items, 'width': width, 'height': height}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--external', type=Path)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--seed', type=int, default=7, choices=SEEDS)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    if args.image:
        predict_photo(args, device)
    elif args.external:
        evaluate_external(args, device)
    else:
        train(args, device)
