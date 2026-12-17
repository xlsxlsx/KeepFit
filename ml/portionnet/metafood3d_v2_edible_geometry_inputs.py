"""Register frozen RGB food masks and surface depth on the same image grid."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_deep_portion_pairs import references
from .metafood3d_v2_direct_geometry import BATCH, GeometricQuantity, context, spatial_maps
from .metafood3d_v2_direct_geometry_labels import OUTPUT as GEOMETRY
from .metafood3d_v2_direct_geometry_labels import load_geometry
from .metafood3d_v2_regions import OUTPUT as REGIONS
from .metafood3d_v2_regions import encode, pooled_features, probability
from .metafood3d_v2_regions_refine import GUARD_START, GUARD_WIDTH, guard_score, restore_segmenter
from .metafood3d_v2_under25 import ASSETS, OUTPUT as PREVIOUS, PREPARED, SCRATCH as DEPTH_CACHE, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_validation import independent_metrics
from .nutrition5k_sam2_foreground import dependencies


OUTPUT = Path('research/portionnet/metafood3d-v2-edible-geometry-v1')
SCRATCH = Path('.cache/metafood3d-v2-edible-geometry')
MAP_SIZE = 28
MASKS = ('foreground', 'food', 'area_matched')
AREA_FLOOR = .08
FEATURES = ('log_area', 'center_x', 'center_y', 'spread_x', 'spread_y', 'correlation_xy',
            'depth_15', 'depth_50', 'depth_85', 'log_surface_span', 'log_mean_relief',
            'log_integrated_relief', 'mean_depth_gradient')


def verify_existing(root, members):
    index = read_json(root / 'evidence-manifest.json')
    files = {member: sha256(root / member) for member in members}
    if any(digest != index[path]['sha256'] for path, digest in files.items()):
        raise ValueError(f'Inputs changed since the original experiment in {root}.')
    return files


def reproject(dense, native_support, raw):
    """Invert aspect-preserving crop and centered square padding in the full RGB frame."""
    device, width = dense.device, raw.shape[1]
    full = torch.from_numpy(raw.copy()).to(device).amax(-1) > 2
    axis = torch.arange(width, device=device, dtype=torch.float32) + .5
    xs = full.any(1)
    ys = full.any(2)
    if not full.flatten(1).any(1).all():
        raise ValueError('A full-frame RGB view has no visible foreground.')
    left = torch.where(xs, axis, width).amin(1)
    right = torch.where(xs, axis, -1).amax(1)
    top = torch.where(ys, axis, width).amin(1)
    bottom = torch.where(ys, axis, -1).amax(1)
    diameter = torch.maximum(right - left, bottom - top) + 1
    cx, cy = (left + right) * .5, (top + bottom) * .5
    x = 2 * (axis - cx[:, None]) / diameter[:, None]
    y = 2 * (axis - cy[:, None]) / diameter[:, None]
    grid = torch.stack((x[:, None, :].expand(-1, width, -1), y[:, :, None].expand(-1, -1, width)), -1)
    positioned = F.grid_sample(torch.stack((dense, native_support), 1), grid,
                               mode='bilinear', padding_mode='zeros', align_corners=False)
    seen = positioned[:, 1] >= .5
    iou = ((seen & full).sum((1, 2)) / (seen | full).sum((1, 2)).clamp_min(1)).float()
    support = F.adaptive_avg_pool2d(full[:, None].float(), MAP_SIZE)[:, 0]
    edible = F.adaptive_avg_pool2d((positioned[:, 0] * full)[:, None], MAP_SIZE)[:, 0]
    return support, edible.clamp_min(0.).minimum(support), iou


def area_control(full, food):
    """Select the least food-like foreground cells while preserving the mask area."""
    original = full.flatten(1)
    cropped = food.flatten(1)
    score = cropped / original.clamp_min(1e-6)
    order = score.argsort(dim=-1, stable=True)
    ordered = original.gather(-1, order)
    used = ordered.cumsum(-1) - ordered
    selected = (cropped.sum(-1, keepdim=True) - used).clamp_min(0.).minimum(ordered)
    return torch.zeros_like(original).scatter(-1, order, selected).reshape_as(full)


@torch.no_grad()
def build_regions(study, assets):
    device, data = study.device, study.data
    files = verify_existing(REGIONS, ('segmenter.pt', 'refine/guard.pt'))
    path = assets / 'native-crops.npy'
    crop_sha = sha256(path)
    if crop_sha != read_json(REGIONS / 'protocol.json')['native_crops_sha256']:
        raise ValueError('Frozen food-region model was trained at a different crop alignment.')
    pixels = np.load(path, mmap_mode='r', allow_pickle=False)
    originals = data.rgb_cache()
    native_index = data.view_indices.ravel()
    if len(pixels) != len(native_index):
        raise ValueError('The native crop list changed length.')
    model = restore_segmenter(REGIONS / 'segmenter.pt', device)
    guard = torch.load(REGIONS / 'refine/guard.pt', weights_only=True, map_location=device)['state']
    _, handle = dependencies()
    encoder = handle.model.image_encoder.eval()
    packs, stats = [], []
    for start in range(0, len(pixels), 48):
        end = start + 48
        features, support = encode(encoder, pixels[start:end], device)
        p = probability(model, features)
        summary, _ = pooled_features(features, support, p)
        g = guard_score(summary[:, 0], guard)
        strength = ((g - GUARD_START) / GUARD_WIDTH).clamp(0., 1.)
        edible_probability = (1. - strength[:, None, None] * (1. - p) - .1).clamp(0., .8) / .8
        full, food, overlap = reproject(edible_probability, support, originals[native_index[start:end]])
        ratio = food.sum((1, 2)) / full.sum((1, 2)).clamp_min(1e-6)
        unusable = (ratio < AREA_FLOOR) | (food.sum((1, 2)) < 1.)
        food = torch.where(unusable[:, None, None], full, food)
        placebo = area_control(full, food)
        if not torch.allclose(placebo.sum((1, 2)), food.sum((1, 2)), atol=2e-4, rtol=2e-6):
            raise ValueError('Spatial control needs the same visible area as the food mask.')
        packs.append(torch.stack((full, food, placebo), dim=1).cpu().numpy())
        stats.append(torch.stack((g, ratio, overlap, unusable.float()), -1).cpu().numpy())
        if end % 1536 == 0 or end >= len(pixels):
            print(f'Projected food masks onto {min(end, len(pixels))}/{len(pixels)} full frames.', flush=True)
    return np.concatenate(packs), np.concatenate(stats), {**files, 'native_crops_sha256': crop_sha}


@torch.no_grad()
def frozen_surface_maps(study, assets, preceding):
    verified = verify_existing(GEOMETRY, ('protocol.json', 'results.json', 'box_depth_direct/final.pt'))
    model_path = GEOMETRY / 'box_depth_direct' / 'final.pt'
    config = read_json(GEOMETRY / 'protocol.json')
    if config['dataset_fingerprint'] != study.data.fingerprint or config['seed'] != SCREEN_SEED:
        raise ValueError('Wrong frozen geometry checkpoint.')
    rgb, _ = spatial_maps(study)
    features, _, stamp = context(study)
    if stamp['amount_cache_sha256'] != config['rgb_context_sha256']:
        raise ValueError('Frozen RGB geometry context differs.')
    state = torch.load(model_path, weights_only=True, map_location='cpu')
    net = GeometricQuantity(features.shape[-1]).to(study.device).eval()
    net.load_state_dict(state['model'])
    parts = [[], [], []]
    for image, vector in zip(rgb.split(BATCH), features.split(BATCH), strict=True):
        values = net(image.float(), vector, 'box_depth_direct')
        for found, target in zip(values, parts, strict=True):
            target.append(found.cpu().numpy())
    offsets, extents, z = [np.concatenate(value) for value in parts]
    difference = offsets.reshape(len(study.data.objects), VIEWS, 2)[study.data.val].astype(np.float64)
    v0, w0, e0, cafsd, _ = references(study, assets, preceding)[0]
    v, w = np.moveaxis(np.exp(.5 * difference), -1, 0)
    prediction = np.stack((v0 * v, e0 * w + cafsd * np.sqrt(v * w)), -1)
    estimate, _ = independent_metrics(study.data, prediction)
    reported = read_json(GEOMETRY / 'results.json')['validation']['box_depth_direct_half']['selection_score']
    if abs(estimate['selection_score'] - reported) > 2e-6:
        raise ValueError('Frozen geometry does not replay on original RGB.')
    normalization = state['normalization']
    geom = {'checkpoint_sha256': verified['box_depth_direct/final.pt'], 'replayed_score': estimate['selection_score'],
            'training_depth_views': config['depth_label_frames'], 'training_clouds': config['geometric_label_objects'],
            'depth_mean': normalization['depth_mean'], 'depth_std': normalization['depth_std'],
            'log_box_volume_intercept': normalization['log_box_volume_intercept']}
    return z, extents, geom


def projected_features(z, weights):
    # A surface relief index integrates visible height relative to the in-mask 85th depth percentile.
    count = weights.sum((1, 2)).clamp_min(1e-6)
    size = weights.shape[-1]
    axis = torch.linspace(-1, 1, size, dtype=z.dtype, device=z.device)
    x = (weights * axis).sum((1, 2)) / count
    y = (weights * axis[:, None]).sum((1, 2)) / count
    dx, dy = axis - x[:, None], axis[None, :, None] - y[:, None, None]
    xx = ((weights * dx[:, None].square()).sum((1, 2)) / count).clamp_min(1e-5).sqrt()
    yy = ((weights * dy.square()).sum((1, 2)) / count).clamp_min(1e-5).sqrt()
    xy = (weights * dx[:, None] * dy).sum((1, 2)) / (count * xx * yy)
    ordered, perm = z.flatten(1).sort(-1)
    cumulative = weights.flatten(1).gather(-1, perm).cumsum(-1)
    depths = []
    for q in (.15, .50, .85):
        pos = (cumulative < q * count[:, None]).sum(-1, keepdim=True).clamp_max(size * size - 1)
        depths.append(ordered.gather(-1, pos)[:, 0])
    low, med, high = depths
    relief = (weights * (high[:, None, None] - z).clamp_min(0.)).sum((1, 2)) / count
    area = count / (size * size)
    grad_x = (z[:, :, 1:] - z[:, :, :-1]).abs() * weights[:, :, 1:].minimum(weights[:, :, :-1])
    grad_y = (z[:, 1:] - z[:, :-1]).abs() * weights[:, 1:].minimum(weights[:, :-1])
    gradient = (grad_x.sum((1, 2)) + grad_y.sum((1, 2))) / count
    return torch.stack((area.log(), x, y, xx, yy, xy, low, med, high, (high - low).clamp_min(.015).log(),
                        relief.clamp_min(.008).log(), (area * relief).clamp_min(1e-5).log(), gradient), -1)


def descriptors(study, z, masks, support=None):
    output = []
    if support is None:
        support = np.ones_like(z, dtype=bool)
    for depths, region, usable in zip(np.array_split(z, (len(z) + 255) // 256),
                                      np.array_split(masks, (len(z) + 255) // 256),
                                      np.array_split(support, (len(z) + 255) // 256), strict=True):
        scope = study.tensor(region)
        usable = study.tensor(usable)
        expanded = scope * usable[:, None]
        # A thin foreground can occupy only a small fraction of a depth cell.
        expanded = torch.where(expanded.sum((2, 3), keepdim=True) >= .5, expanded, scope)
        features = [projected_features(study.tensor(depths), g) for g in expanded.unbind(1)]
        result = torch.stack(features, dim=1).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError('Invalid region features.')
        output.append(result)
    return np.concatenate(output)


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(SCREEN_SEED)
    args.scratch.mkdir(parents=True, exist_ok=True)
    data = study.data
    z, dimensions, source = frozen_surface_maps(study, args.assets, args.preceding)
    masks, registration, segmentation = build_regions(study, args.assets)
    xyz, truth, support, matched = load_geometry(study, DEPTH_CACHE)
    if source['training_depth_views'] != len(truth) or source['training_clouds'] != len(xyz):
        raise ValueError('Training geometry membership changed.')
    ids = (data.train[:, None] * VIEWS + np.arange(VIEWS)).ravel()
    observed = ((truth - source['depth_mean']) / source['depth_std']).cpu().numpy()
    predicted = descriptors(study, z, masks)
    support_train = support.cpu().numpy().astype(bool)
    # Compare predictions and targets on the same cells for the training diagnostics.
    expected = descriptors(study, observed, masks[ids], support_train)
    replay_train = descriptors(study, z[ids], masks[ids], support_train)
    shape = len(data.objects), VIEWS
    cache = args.output / 'region-geometry-descriptors.npz'
    np.savez_compressed(cache, rgb=predicted.reshape(*shape, len(MASKS), -1),
                        teacher=expected.reshape(len(data.train), VIEWS, len(MASKS), -1),
                        predicted_geometry_on_training_depth_support=replay_train.reshape(
                            len(data.train), VIEWS, len(MASKS), -1),
                        extent=dimensions.reshape(*shape, 3), registration=registration.reshape(*shape, -1),
                        cloud_log_dimensions=xyz.cpu().numpy(), train_objects=data.train, dev_objects=data.val)
    audit = args.scratch / 'region-spatial-preview.npz'
    val = (data.val[:, None] * VIEWS + np.arange(VIEWS)).ravel()
    np.savez_compressed(audit, masks=masks[val].astype('float16'), predicted_depth=z[val].astype('float16'))
    fit = registration.reshape(*shape, 4)
    record = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'source_sha256': sha256(Path(__file__)),
              'geometry': source, 'regions': segmentation, 'provenance': matched,
              'features': FEATURES, 'masks': MASKS, 'descriptor_sha256': sha256(cache),
              'registration_fields': ['vessel_score', 'original_food_fraction', 'crop_alignment_iou', 'empty_food_fallback'],
              'map_size': MAP_SIZE, 'minimum_food_fraction_before_fallback': AREA_FLOOR,
              'training_render_depth_usage': len(truth), 'development_depth_or_point_cloud_inputs': 0,
              'development_mask_registration_median_iou': float(np.median(fit[data.val, :, 2])),
              'development_mask_registration_p05_iou': float(np.quantile(fit[data.val, :, 2], .05)),
              'development_no_food_fallbacks': int(fit[data.val, :, 3].sum()),
              'area_control': 'Same area as the food mask on the 28x28 grid, prioritized by lowest edible coverage',
              'teacher_features': 'Training RGB mapped food mask and rendered visible surface depth',
              'historical_test_inference_runs': 0}
    atomic_json(args.output / 'geometry-provenance.json', record)
    print(f"Frozen geometry score {source['replayed_score']:.6f}, "
          f"development crop alignment median IoU {record['development_mask_registration_median_iou']:.3f}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--scratch', type=Path, default=SCRATCH)
    parser.add_argument('--preceding', type=Path, default=PREVIOUS)
    run(parser.parse_args())
