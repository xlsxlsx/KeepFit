"""Compare food and vessel pooling for MetaFood3D v2 single-view estimates."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_portion_difference import CALIBRATION, load_reference, validation_summary
from .metafood3d_v2_under30 import Development, GATE, OUTPUT as REFERENCE, SCREEN_SEED, VIEWS
from .metafood3d_v2_under30 import foreground_cache, kernel_features, mean_and_std, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_validation import bootstrap, independent_metrics, read_ledger
from .metafood3d_v2_under30_rgb import ASSETS
from .metafood3d_v2_under30_semantics import AREA_EXPONENT, REGULARIZATION, appearance_kernel, ridge
from .nutrition5k_sam2_foreground import ASSETS as SAM_ASSETS, dependencies


OUTPUT = Path('research/portionnet/metafood3d-v2-regions-v1')
GRID = 32
BATCH = 48
STEPS = 180
BLEND = .35
ARMS = {'foreground': (0, 0), 'food_only': (1, 1), 'food_and_vessel': (1, 2)}


def label_views(data, path):
    by_id = {row['object_id']: i for i, row in enumerate(data.objects)}
    permitted = set(data.train)
    rows, partitions = {}, {}
    for row in read_json(path)['annotations']:
        index, view = by_id[row['object_id']], row['view']
        if index not in permitted or not 0 <= view < VIEWS:
            raise ValueError('Region labels must be on the original training objects.')
        partition = row['partition']
        if partition not in ('mask_fit', 'mask_audit') or partitions.setdefault(index, partition) != partition:
            raise ValueError('Mask fitting and audit must use distinct objects.')
        pos = index * VIEWS + view
        if pos in rows:
            raise ValueError('Duplicate ROI annotation.')
        rows[pos] = row
    return rows, partitions


@torch.no_grad()
def encode(encoder, pixels, device):
    rgb = torch.from_numpy(pixels.copy()).to(device).permute(0, 3, 1, 2).float() / 255
    support = F.adaptive_avg_pool2d((rgb.amax(1, keepdim=True) > 2 / 255).float(), GRID)
    mean = rgb.new_tensor([.485, .456, .406])[None, :, None, None]
    spread = rgb.new_tensor([.229, .224, .225])[None, :, None, None]
    image = F.interpolate((rgb - mean) / spread, size=(256, 256), mode='bilinear', align_corners=False)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        levels = encoder(image)['backbone_fpn']
    maps = [F.interpolate(level.float(), size=(GRID, GRID), mode='bilinear', align_corners=False)
            for level in levels]
    rgb_mean = F.adaptive_avg_pool2d(rgb, GRID)
    texture = (F.adaptive_avg_pool2d(rgb.square(), GRID) - rgb_mean.square()).clamp_min(0).sqrt()
    return torch.cat([*maps, rgb_mean, texture], dim=1).permute(0, 2, 3, 1), support[:, 0]


def grid_xy(device):
    positions = (torch.arange(GRID, device=device) + .5) / GRID
    y, x = torch.meshgrid(positions, positions, indexing='ij')
    return x, y


def region_masks(row, support, x, y):
    kind = row['kind']
    foreground = support >= .90
    if kind == 'visible_food_only' or kind == 'visible_vessel_only':
        empty = torch.zeros_like(foreground)
        return (foreground, empty) if kind == 'visible_food_only' else (empty, foreground)
    if kind != 'interior_points':
        raise ValueError(f'Unrecognized annotation type {kind}.')
    masks = [torch.zeros_like(foreground), torch.zeros_like(foreground)]
    for mark in row['marks']:
        delta = (x - mark['x']).square() + (y - mark['y']).square()
        region = torch.logical_and(delta <= mark['radius'] ** 2, foreground)
        # A narrow rim can be smaller than one grid cell.
        if not bool(region.any()):
            pos = (min(int(mark['y'] * GRID), GRID - 1), min(int(mark['x'] * GRID), GRID - 1))
            region[pos] = support[pos] >= .66
        masks[('food', 'vessel').index(mark['region'])] |= region
    overlap = masks[0] & masks[1]
    return masks[0] & ~overlap, masks[1] & ~overlap


def fit_segmenter(encoder, pixels, rows, device, seed):
    rng = np.random.default_rng(seed)
    x, y = grid_xy(device)
    rows = {i: row for i, row in rows.items() if row['partition'] == 'mask_fit'}
    pools = {(region, interior): [] for region in range(2) for interior in (False, True)}
    indices = np.asarray(sorted(rows))
    for batch in np.array_split(indices, (len(indices) + BATCH - 1) // BATCH):
        dense, support = encode(encoder, pixels[batch], device)
        for j, pos in enumerate(batch):
            row = rows[pos]
            for region, mask in enumerate(region_masks(row, support[j], x, y)):
                examples = dense[j][mask]
                if len(examples):
                    selected = rng.choice(len(examples), size=min(160, len(examples)), replace=False)
                    pools[region, row['kind'] == 'interior_points'].append(examples[selected])
    counts = {f'{("food", "vessel")[region]}_{"interior" if interior else "whole"}':
              sum(map(len, samples)) for (region, interior), samples in pools.items()}
    samples = [torch.cat(group) for group in pools.values()]
    balanced_mean = torch.stack([group.mean(0) for group in samples]).mean(0)
    balanced_std = torch.stack([(group - balanced_mean).square().mean(0) for group in samples]).mean(0).sqrt()
    spread = balanced_std.clamp_min(.015)
    samples = [((group - balanced_mean) / spread).clamp(-8., 8.) for group in samples]
    head = nn.Sequential(nn.Linear(len(spread), 64), nn.GELU(), nn.Dropout(.1), nn.Linear(64, 1)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0015, weight_decay=.025)
    target = torch.tensor([float(region == 0) for region, _ in pools], device=device).repeat_interleave(192)
    losses = []
    for step in range(STEPS):
        features = torch.cat([group[torch.randint(len(group), (192,), device=device)] for group in samples])
        loss = F.binary_cross_entropy_with_logits(head(features)[:, 0], target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step in (0, 29, 89, STEPS - 1):
            print(f'Region classifier update {step + 1}/{STEPS}, BCE {losses[-1]:.4f}.', flush=True)
    return head.eval(), balanced_mean, spread, counts, losses


@torch.no_grad()
def probability(model, dense):
    head, center, spread = model
    return head(((dense - center) / spread).clamp(-8., 8.))[..., 0].sigmoid()


def hit_summary(rows):
    confusion = np.zeros((2, 2), dtype=np.int64)
    for row in rows:
        confusion += np.asarray(row['confusion_food_vessel'])
    per_class = np.divide(confusion.diagonal(), confusion.sum(1), out=np.zeros(2), where=confusion.sum(1) > 0)
    precision = np.divide(confusion.diagonal(), confusion.sum(0), out=np.zeros(2), where=confusion.sum(0) > 0)
    return {'confusion_food_vessel': confusion.tolist(), 'n': int(confusion.sum()),
            'recall_food': float(per_class[0]) if confusion.sum(1)[0] > 0 else None,
            'recall_vessel': float(per_class[1]) if confusion.sum(1)[1] > 0 else None,
            'precision_food': float(precision[0]) if confusion.sum(0)[0] > 0 else None,
            'precision_vessel': float(precision[1]) if confusion.sum(0)[1] > 0 else None,
            'balanced_accuracy': float(per_class.mean()) if all(confusion.sum(1)) else None}


def mask_audit(pixels, rows, output, probability_map):
    audit_rows = []
    image_rows = []
    overlay_kinds = Counter()
    for pos, row in sorted(rows.items(), key=lambda item: (item[1]['kind'], item[0])):
        if row['partition'] != 'mask_audit':
            continue
        p = probability_map[pos]
        image = pixels[pos]
        support = image.max(-1) > 2
        mixed = row['kind'] == 'interior_points'
        large = F.interpolate(torch.from_numpy(p)[None, None], size=image.shape[:2],
                              mode='bilinear', align_corners=False)[0, 0].numpy()
        confusion = np.zeros((2, 2), dtype=np.int64)
        marks = []
        if mixed:
            height, width = image.shape[:2]
            for mark in row['marks']:
                x, y = int(mark['x'] * width), int(mark['y'] * height)
                expected = ('food', 'vessel').index(mark['region'])
                valid = bool(support[y, x])
                food_probability = float(large[y, x])
                if valid:
                    confusion[expected, int(food_probability < .5)] += 1
                marks.append({**mark, 'valid_foreground': valid, 'food_probability': food_probability})
        else:
            # Use the same spatial grid on full-label views to avoid counting interpolated pixels as evidence.
            cropped = support.reshape(GRID, image.shape[0] // GRID, GRID, image.shape[1] // GRID).mean((1, 3))
            expected = int(row['kind'] == 'visible_vessel_only')
            confusion[expected] = np.bincount((p[cropped >= .90] < .5).astype(np.int64), minlength=2)
        audit_rows.append({**row, 'confusion_food_vessel': confusion.tolist(), 'marked_points': marks,
                           'mean_food_probability': float(large[support].mean())})
        if overlay_kinds[row['kind']] < (5 if mixed else 2):
            overlay_kinds[row['kind']] += 1
            image_rows.append((row, image, large, support, marks))
    by_kind = {k: hit_summary([r for r in audit_rows if r['kind'] == k]) for k in overlay_kinds}
    summary = {'objects': len({r['object_id'] for r in audit_rows}), 'views': len(audit_rows),
               'by_kind': by_kind, 'views_detail': audit_rows}
    atomic_json(output / 'mask-audit.json', summary)
    save_overlays(output / 'region-overlays.jpg', image_rows)
    return summary


def save_overlays(path, examples):
    tile = 156
    row_height = tile + 25
    sheet = Image.new('RGB', (3 * 2 * tile, 30 + row_height * ((len(examples) + 2) // 3)), '#e6eaf0')
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 8), 'Held-out training objects   |   left: source and audit points   |   right: food (green), vessel (orange)',
              fill='#172433')
    food = np.array([39, 234, 128])
    vessel = np.array([247, 140, 54])
    for j, (row, rgb, p, support, marks) in enumerate(examples):
        x, y = 2 * tile * (j % 3), 30 + row_height * (j // 3)
        draw.text((x + 4, y), f"{row['object_id']}  /  {row['view']:02d}", fill='#172433')
        color = p[..., None] * food + (1 - p[..., None]) * vessel
        overlay = np.where(support[..., None], .56 * rgb + .44 * color, rgb).astype(np.uint8)
        sheet.paste(Image.fromarray(rgb).resize((tile, tile)), (x, y + 19))
        sheet.paste(Image.fromarray(overlay).resize((tile, tile)), (x + tile, y + 19))
        for mark in marks:
            a, b = x + mark['x'] * tile, y + 19 + mark['y'] * tile
            fill = tuple(food if mark['region'] == 'food' else vessel)
            draw.ellipse((a - 3, b - 3, a + 3, b + 3), fill=fill, outline='black', width=1)
    sheet.save(path, quality=89)


def pooled_features(dense, support, p):
    food = (((p - .1) / .8).clamp(0., 1.)) * support
    weights = torch.stack((support, food, support - food), dim=1).flatten(2, 3)
    area = weights.sum(-1)
    fraction = area / area[:, :1].clamp_min(1e-6)
    vectors = (weights @ dense.flatten(1, 2)) / area[..., None].clamp_min(1e-6)
    reliable = (fraction[..., None] / .05).clamp(0., 1.)
    vectors = reliable * vectors + (1 - reliable) * vectors[:, :1]
    x, y = grid_xy(dense.device)
    coordinates = torch.stack((x, y, x.square(), y.square()), -1).flatten(0, 1)
    moments = (weights @ coordinates) / area[..., None].clamp_min(1e-6)
    moments = reliable * moments + (1 - reliable) * moments[:, :1]
    return vectors, torch.cat((fraction[..., None], moments), -1)


@torch.no_grad()
def extract(encoder, pixels, data, model, audit_positions, device):
    appearance, geometry, audit_maps = [], [], {}
    for start in range(0, len(pixels), BATCH):
        dense, support = encode(encoder, pixels[start:start + BATCH], device)
        p = probability(model, dense)
        vectors, outline = pooled_features(dense, support, p)
        appearance.append(vectors.cpu().numpy())
        geometry.append(outline.cpu().numpy())
        for pos in audit_positions:
            if start <= pos < start + len(dense):
                audit_maps[pos] = p[pos - start].cpu().numpy()
        if start % 1536 == 0 or start + len(dense) == len(pixels):
            print(f'Food and vessel pooling {start + len(dense)}/{len(pixels)} images.', flush=True)
    arrays = [np.concatenate(parts).reshape(len(data.objects), VIEWS, 3, -1) for parts in (appearance, geometry)]
    if not all(np.isfinite(values).all() for values in arrays):
        raise ValueError('Region features are not finite.')
    return (*arrays, audit_maps)


def amount_heads(appearance, region_geometry, shape, target, train, query, penalties):
    gram, cross, states = appearance_kernel(appearance, train, query)
    geometry_states = []
    for weight, values in ((.35, shape), (.12, region_geometry[0]), (.12, region_geometry[1])):
        center, spread = mean_and_std(values[train])
        norm = ((values - center) / spread.clamp_min(.03)).clamp(-8., 8.)
        reference = norm[train].mean(1)
        gram = gram + weight * kernel_features(reference, reference, True)
        cross = cross + weight * kernel_features(norm[query], reference, True)
        geometry_states.append((center.cpu(), spread.cpu(), reference.cpu()))
    area = shape[..., 0] * AREA_EXPONENT
    residual = target[train].clone()
    residual[:, 0] -= area[train].mean(1)
    prediction, weights, offset = ridge(gram, cross, residual, penalties)
    prediction[..., 0] += area[query]
    return prediction.clamp(-6, 9).exp(), (states, geometry_states, weights, offset)


def compare(data, output, appearance, geometry, shape, crop, train_mass, folds, device):
    appearance = torch.as_tensor(appearance, device=device)
    geometry = torch.as_tensor(geometry, device=device)
    truth = torch.as_tensor(data.targets, device=device)
    mass = torch.as_tensor(train_mass, device=device)
    target = torch.zeros_like(truth)
    target[data.train, 0] = truth[data.train, 0].clamp_min(1e-6).log()
    target[data.train, 1] = (truth[data.train, 1] / mass[data.train]).clamp_min(1e-6).log()
    penalties = torch.tensor(REGULARIZATION, device=device)
    cv_objects = np.concatenate([query for _, query in folds])
    records, predictions = {}, {}
    for name, slots in ARMS.items():
        visual = [crop, *(appearance[:, :, slot] for slot in slots)]
        region_shape = [geometry[:, :, slot] for slot in slots]
        oof = torch.zeros((len(penalties), len(data.objects), VIEWS, 2), device=device)
        for train, query in folds:
            oof[:, query], _ = amount_heads(visual, region_shape, shape, target, train, query, penalties)
        # Use workbook mass only on the training folds to express density errors in kcal.
        oof[:, cv_objects, :, 1] *= mass[None, cv_objects, None]
        mae = (oof[:, cv_objects] - truth[None, cv_objects, None]).abs().mean((1, 2))
        chosen = mae.argmin(0).tolist()
        prediction, state = amount_heads(visual, region_shape, shape, target, data.train, data.val, penalties)
        selection = torch.stack([prediction[k, :, :, t] for t, k in enumerate(chosen)], -1)
        predictions[name] = selection.cpu().numpy().astype(np.float64)
        states, geometry_states, weights, offset = state
        coefficients = torch.stack([weights[k, :, t] for t, k in enumerate(chosen)], -1)
        records[name] = {'slots': list(slots), 'training_fold_volume_energy_mae': mae.tolist(),
                         'chosen_penalties': [REGULARIZATION[k] for k in chosen]}
        atomic_checkpoint(output / f'{name}-head.pt',
                          {'appearance': [(c.cpu(), a.cpu()) for c, a in states], 'geometry': geometry_states,
                           'coefficients': coefficients.cpu(), 'offset': offset.cpu(), 'record': records[name]})
    return predictions, records


def evaluate(data, output, new_amounts, geometry):
    baseline, base_mass, base_density = load_reference(data)
    prediction = {'calibrated_reference': baseline}
    for name, estimate in new_amounts.items():
        candidate = estimate.copy()
        candidate[..., 1] *= base_mass
        prediction[f'{name}_standalone'] = candidate
        prediction[f'{name}_blend'] = (1 - BLEND) * baseline + BLEND * candidate
    # Read development mass only after all models and predictions are fixed.
    validation_mass = training_mass(replace(data, train=data.val))
    summary, errors = {}, {}
    for name, values in prediction.items():
        summary[name] = validation_summary(data, values, base_mass, validation_mass, 187.)
        summary[name]['density_mae_kcal_per_g'] = float(np.abs(
            values[..., 1] / base_mass - data.targets[data.val, None, 1] / validation_mass[data.val, None]).mean())
        path = output / f'{name}-validation.csv'
        save_predictions(path, data, values, data.val)
        with path.open(encoding='utf-8', newline='') as stream:
            replay, errors[name] = independent_metrics(data, read_ledger(stream, data))
        if any(abs(replay[key] - summary[name][key]) > 1e-8 for key in replay):
            raise ValueError(f'Independent replay differs for {name}.')
        summary[name]['prediction_sha256'] = sha256(path)
        print(f"{name}: {summary[name]['selection_score']:.6f}, V {summary[name]['volume_mae_ml']:.3f}, "
              f"E {summary[name]['energy_mae_kcal']:.3f}.", flush=True)
    intervals = {f'{region}_vs_{reference}': bootstrap(data, errors[reference], errors[region])
                 for region in ('food_only_blend', 'food_and_vessel_blend')
                 for reference in ('foreground_blend', 'calibrated_reference')}
    rows = []
    for k, i in enumerate(data.val):
        for view, member in enumerate(data.objects[i]['views']):
            row = {'object_id': data.objects[i]['object_id'], 'rgb_member': member, 'view_index': view,
                   'soft_food_fraction': float(geometry[i, view, 1, 0]), 'baseline_weight_g': float(base_mass[k, view]),
                   'baseline_density_kcal_per_g': float(base_density[k, view])}
            row.update({f'{name}_density_kcal_per_g': float(values[k, view, 1]) for name, values in new_amounts.items()})
            rows.append(row)
    save_csv(output / 'region-view-diagnostics.csv', rows)
    selected = min(('calibrated_reference', 'food_only_blend', 'food_and_vessel_blend'),
                   key=lambda name: summary[name]['selection_score'])
    return summary, intervals, selected


def run(args):
    start = time.time()
    torch.set_num_threads(4)
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(args.prepared)
    args.output.mkdir(parents=True, exist_ok=True)
    annotations, partitions = label_views(data, args.annotations)
    fit_indices = [i for i, part in partitions.items() if part == 'mask_fit']
    cv_queries = [np.setdiff1d(query, fit_indices) for _, query in data.folds(args.seed)]
    folds = [(np.setdiff1d(data.train, query), query) for query in cv_queries]
    crop_path = args.assets / 'native-crops.npy'
    crop_stamp = read_json(crop_path.with_suffix('.json'))
    if crop_stamp['dataset_fingerprint'] != data.fingerprint or crop_stamp['sha256'] != sha256(crop_path):
        raise ValueError('The original native crop cache changed.')
    checkpoint = sha256(SAM_ASSETS / 'sam2.1_hiera_tiny.pt')
    if checkpoint != read_json(SAM_ASSETS / 'sources.json')['checkpoint_sha256']:
        raise ValueError('Unexpected SAM2.1 weights.')
    baseline_path = CALIBRATION / 'confirmed-validation.csv'
    crop_embedding = args.assets / 'imagenet-crop.npy'
    config = {'seed': args.seed, 'threshold': GATE, 'dataset_fingerprint': data.fingerprint,
              'training_objects': len(data.train), 'development_objects': len(data.val), 'views_per_object': VIEWS,
              'annotation_sha256': sha256(args.annotations), 'native_crops_sha256': crop_stamp['sha256'],
              'appearance_embeddings_sha256': sha256(crop_embedding), 'sam2_checkpoint_sha256': checkpoint,
              'calibrated_reference_sha256': sha256(baseline_path), 'source_sha256': sha256(Path(__file__)),
              'torch': str(torch.__version__), 'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
              'grid': GRID, 'encoder_resolution': 256, 'steps': STEPS, 'blend': BLEND,
              'penalties': REGULARIZATION, 'arm_slots': ARMS, 'mask_fit_objects': len(fit_indices),
              'training_fold_objects': [[data.objects[i]['object_id'] for i in query] for query in cv_queries]}
    atomic_json(args.output / 'protocol.json', config)
    pixels = np.load(crop_path, mmap_mode='r', allow_pickle=False)
    if pixels.shape != (len(data.objects) * VIEWS, 224, 224, 3) or pixels.dtype != np.uint8:
        raise ValueError('Unexpected native crop layout.')
    print(f"Seed {args.seed}, {len(fit_indices)} mask fit objects, {len(partitions) - len(fit_indices)} audit objects.", flush=True)
    _, predictor = dependencies()
    encoder = predictor.model.image_encoder.eval()
    head, center, spread, counts, losses = fit_segmenter(encoder, pixels, annotations, device, args.seed)
    atomic_checkpoint(args.output / 'segmenter.pt', {'head': head.state_dict(), 'center': center.cpu(),
                                                      'spread': spread.cpu(), 'protocol': config})
    audit_refs = [pos for pos, row in annotations.items() if row['partition'] == 'mask_audit']
    appearance, geometry, audit_maps = extract(encoder, pixels, data, (head, center, spread), audit_refs, device)
    audit = mask_audit(pixels, annotations, args.output, audit_maps)
    print(f"Mask audit {audit['objects']} objects, {audit['views']} views, "
          f"mixed marks {audit['by_kind']['interior_points']}.", flush=True)
    shape = torch.as_tensor(foreground_cache(data, REFERENCE), device=device)
    crop = torch.as_tensor(np.load(crop_embedding, allow_pickle=False)[..., :768], device=device)
    predictions, cv = compare(data, args.output, appearance, geometry, shape, crop, training_mass(data), folds, device)
    result, intervals, selected = evaluate(data, args.output, predictions, geometry)
    food_fraction = geometry[data.val, :, 1, 0]
    atomic_json(args.output / 'results.json',
                {'seed': args.seed, 'training_classification_bce': losses, 'mask_fit_grid_points': counts,
                 'mask_audit_summary': audit['by_kind'], 'arm_cv': cv, 'validation': result,
                 'paired_object_bootstrap': intervals, 'selected_arm': selected,
                 'validation_food_fraction_quantiles': np.quantile(food_fraction, [.05, .25, .5, .75, .95]).tolist(),
                 'evaluation_denominators': data.targets[data.train].astype(np.float64).mean(0).tolist(),
                 'elapsed_seconds': time.time() - start, 'historical_test_inference_runs': 0})
    atomic_json(args.output / 'final-gate.json',
                {'threshold': GATE, 'score': result[selected]['selection_score'], 'selected_arm': selected,
                 'passed': result[selected]['selection_score'] <= GATE, 'seed': args.seed,
                 'historical_test_inference_runs': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--annotations', type=Path, default=OUTPUT / 'region-annotations.json')
    parser.add_argument('--seed', type=int, default=SCREEN_SEED)
    run(parser.parse_args())
