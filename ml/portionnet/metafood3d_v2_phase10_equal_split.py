"""Hold total food constant while rendering 1, 2, 4, or 8 physical mesh replicas."""

import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from . import metafood3d_v2_mesh_wide_render as native
from . import metafood3d_v2_phase9_physical_contrast as contrast
from . import metafood3d_v2_phase8_resize_features as image_features
from . import metafood3d_v2_phase8_additivity as fold_layout
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase10-equal-split-v1')
COUNTS = (1, 2, 4, 8)
ANGLES = ((17, 14), (197, 49))
VIEWS = sum(COUNTS)
LIMIT = 28
MIN_AREA = 65
ARMS = ('original-only', 'physical-ratio')


def camera_basis(yaw, elevation):
    yaw, elevation = np.deg2rad([yaw, elevation])
    back = np.array((np.cos(elevation) * np.sin(yaw), np.sin(elevation), np.cos(elevation) * np.cos(yaw)))
    right = np.cross((0., 1., 0.), back)
    right = right / np.linalg.norm(right)
    return right, np.cross(back, right)


def scene(raster, corners, colors, yaw, elevation, distance):
    right, up = camera_basis(yaw, elevation)
    screen_sizes = np.ptp(corners[:, :3] @ np.stack((right, up)).T, axis=0)
    rows = []
    for count, (columns, lines) in zip(COUNTS, ((1, 1), (2, 1), (2, 2), (4, 2)), strict=True):
        size = count ** (-1. / 3.)
        margin = .055
        elements = []
        for row in range(lines):
            for column in range(columns):
                x = (column - .5 * (columns - 1)) * (screen_sizes[0] * size + margin)
                y = (row - .5 * (lines - 1)) * (screen_sizes[1] * size + margin)
                mesh = corners.copy()
                mesh[:, :3] = mesh[:, :3] * size + x * right + y * up
                raster.load(mesh, colors)
                elements.append(raster.render(distance, yaw, elevation, 1.))
        rgb = np.stack(elements)
        masks = rgb.max(-1) > 2
        if (masks.sum(0) > 1).any() or (masks.sum((1, 2)) < MIN_AREA).any() or any(
                side.any() for side in (masks[:, :2], masks[:, -2:], masks[:, :, :2], masks[:, :, -2:])):
            return None
        rows.extend(rgb)
    return np.stack(rows)


def render():
    data = Development.load(PREPARED)
    sources, manifest, provenance = native.prior_sources(data)
    archive_path = native.original.verify_archive(read_json(PREPARED / 'dataset.json'))
    by_class = defaultdict(list)
    for entry in sources:
        by_class[data.objects[entry[0]]['class_name']].append(entry)
    # Choose across classes before any scoring and render an alternative only after a declared geometry failure.
    buckets = list(by_class.values())
    rng = np.random.default_rng(7)
    groups = rng.permutation(len(buckets))
    accepted, rejected, frames = [], [], []
    with ZipFile(archive_path) as archive, native.rendering.Raster() as raster:
        renderer = raster.renderer
        for group in groups:
            for pos in rng.permutation(len(buckets[group])):
                source = buckets[group][pos]
                identity, _, record = source
                corners, colors, _, texture_hash = native.source_mesh(archive, source)
                distance = max(float(record['camera_distance_in_source_lengths']), 3.8)
                per_angle = [scene(raster, corners, colors, *angle, distance) for angle in ANGLES]
                if any(x is None for x in per_angle):
                    rejected.append({'id': int(identity), 'reason': 'overlap, edge contact or too few foreground pixels'})
                    continue
                frames.append(np.stack(per_angle))
                accepted.append({'id': int(identity), 'object_id': data.objects[identity]['object_id'],
                                 'class': data.objects[identity]['class_name'], 'distance_source_lengths': distance,
                                 'texture_mtl_crc32': texture_hash, 'source_render_sha256': record['render_sha256']})
                print(f'Accepted render {len(accepted)}/{LIMIT}, {accepted[-1]["class"]}', flush=True)
                break
            if len(accepted) == LIMIT:
                break
    if len(accepted) < 20:
        raise ValueError('The camera/review eligibility check left too few fixed-camera foods.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    file = OUTPUT / 'physical-renders.npz'
    np.savez_compressed(file, ids=np.array([x['id'] for x in accepted]), rgb=np.stack(frames))
    atomic_json(OUTPUT / 'render-manifest.json', {'dataset': data.fingerprint, 'render_sha256': sha256(file),
                 'source_sha256': sha256(__file__), 'source_camera_fov_deg': manifest['fov_deg'], 'counts': list(COUNTS),
                 'angles': [list(x) for x in ANGLES], 'renderer': renderer, 'accepted': accepted, 'rejected': rejected,
                 'total_volume_rule': 'the original measured volume, divided into n replicas of linear factor n^(-1/3)',
                 'total_energy_rule': 'same-material simulation, not separately measured fragment calories',
                 'overlaps': 0, 'edge_contacts': 0, 'test_evaluations': 0, **provenance})


def render_inputs(data):
    file = OUTPUT / 'physical-renders.npz'
    spec = read_json(OUTPUT / 'render-manifest.json')
    if spec['dataset'] != data.fingerprint or spec['render_sha256'] != sha256(file) or spec['test_evaluations']:
        raise ValueError('Review rendered owner IDs and source checksums before extraction.')
    with np.load(file, allow_pickle=False) as archive:
        ids = archive['ids']
        rgb = archive['rgb']
    if not np.isin(ids, data.train).all() or not np.array_equal(ids, [x['id'] for x in spec['accepted']]):
        raise ValueError('Render outcomes must be limited to signed training owners.')
    return ids, rgb, spec


def grouped_images(images):
    parts = [images]
    cursor = 0
    for count in COUNTS[1:]:
        cursor += count // 2
        parts.append(images[:, :, cursor:cursor + count].max(2, keepdims=True))
    return np.concatenate([*parts[:1], *parts[1:]], axis=2)


@torch.inference_mode()
def extract(device_name):
    data = Development.load(PREPARED)
    ids, rgb, spec = render_inputs(data)
    images = grouped_images(rgb)
    height, width = images.shape[-3:-1]
    device = torch.device(device_name)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    checkpoint = image_features.WEIGHTS
    if sha256(checkpoint) != image_features.HF_SHA:
        raise ValueError('The pinned DINOv2 model changed.')
    model = image_features.load_model(checkpoint, image_features.SOURCE, device, dtype)
    center = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    scale = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    features = []
    for block in np.array_split(images.reshape(-1, height, width, 3), (np.prod(images.shape[:3]) + 23) // 24):
        tx = torch.from_numpy(block.copy()).to(device).permute(0, 3, 1, 2).float().div_(255.)
        _, outline = image_features.silhouette(tx)
        visual = model.forward_features(((tx - center) / scale).to(dtype))['x_norm_clstoken'].float()
        features.append(torch.cat((visual, outline), dim=-1).cpu().numpy())
    array = np.concatenate(features).reshape(*images.shape[:3], -1)
    target = OUTPUT / 'render-features.npz'
    np.savez_compressed(target, ids=ids, rows=array)
    atomic_json(OUTPUT / 'features.json', {'dataset': data.fingerprint, 'render_sha256': spec['render_sha256'],
                                          'checkpoint_sha256': image_features.HF_SHA, 'dtype': str(dtype),
                                          'feature_sha256': sha256(target), 'source_sha256': sha256(__file__),
                                          'test_evaluations': 0})
    print(f'Extracted features for {array.shape[:3]}.', flush=True)


def predictions(data, ids, rows):
    real, digital, physical, _, owners, pile_parents, scales, receipts = contrast.load(data)
    answers = {arm: np.full((*rows.shape[:3], 2), np.nan) for arm in ARMS}
    folds = []
    for i, (fit, held, _, _) in enumerate(fold_layout.object_folds(data, pile_parents), 1):
        select = np.isin(ids, held)
        fit_set = np.searchsorted(data.train, fit)
        fit_physical = np.isin(owners, fit)
        if not select.any():
            continue
        for name in answers:
            state = contrast.train_head(real[fit], data.targets[fit], digital[fit_set], physical[fit_physical], scales, contrast.ARMS[name])
            answers[name][select] = contrast.forecast(state, rows[select])
        folds.append({'fit_ids': fit.tolist(), 'held_render_ids': ids[select].tolist()})
        print(f'Compared both controls on {int(select.sum())} rendered owners (fold {i}/5).', flush=True)
    if not all(np.isfinite(x).all() for x in answers.values()):
        raise ValueError('Missing rendered-owner out-of-fold predictions.')
    return answers, folds, receipts


def score(values, gold, denom, random):
    # All arms share the identical nominal volume label of the unpartitioned owner.
    baseline_error = np.abs(values[:, :, 0] - gold[:, None])
    outputs = {}
    cursor = 0
    for number, count in enumerate(COUNTS):
        total = values[:, :, cursor:cursor + count].sum(2)
        cursor += count
        full = values[:, :, VIEWS + number - 1] if number else total
        detail = {}
        for name, estimate in (('sum-parts', total), ('whole-split-layout', full)):
            errors = np.abs(estimate - gold[:, None])
            fraction = errors / gold[:, None]
            diff = (errors - baseline_error).mean(1)
            draws = diff[random].mean(1)
            detail[name] = {'mae_ml_kcal': errors.mean((0, 1)).tolist(),
                            'composite_pct': float((errors / denom).mean() * 100.),
                            'absolute_percentage_error_median_pct_ml_kcal': (np.median(fraction, axis=(0, 1)) * 100.).tolist(),
                            'signed_mean_ml_kcal': (estimate - gold[:, None]).mean((0, 1)).tolist(),
                            'diff_volume_mae_vs_whole_ci95': np.quantile(draws[:, 0], (.025, .975)).tolist(),
                            'specimens_improved_volume_vs_whole': int((diff[:, 0] < 0).sum())}
        outputs[str(count)] = detail
    return outputs


def evaluate():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    ids, _, render_manifest = render_inputs(data)
    evidence = read_json(OUTPUT / 'features.json')
    file = OUTPUT / 'render-features.npz'
    if evidence['render_sha256'] != render_manifest['render_sha256'] or evidence['feature_sha256'] != sha256(file):
        raise ValueError('Feature cache must match the inspected render set.')
    with np.load(file, allow_pickle=False) as archive:
        np.testing.assert_array_equal(ids, archive['ids'])
        rows = archive['rows']
    answers, folds, receipts = predictions(data, ids, rows)
    gold = data.targets[ids].astype(float)
    denom = data.targets[data.train].astype(float).mean(0)
    random = np.random.default_rng(7).integers(len(ids), size=(10000, len(ids)))
    report = {name: score(values, gold, denom, random) for name, values in answers.items()}
    archive = OUTPUT / 'held-predictions.npz'
    np.savez_compressed(archive, ids=ids, target=gold, **answers)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'render_spec_sha256': sha256(OUTPUT / 'render-manifest.json'),
                 'features_sha256': evidence['feature_sha256'], 'source_sha256': sha256(__file__),
                 'prediction_sha256': sha256(archive), 'original_and_aux_inputs': receipts, 'models': report,
                 'renders_objects': len(ids), 'same_viewpoints': len(ANGLES), 'fitting_folds': folds,
                 'development_evaluations': 0, 'test_evaluations': 0})
    for name, result in report.items():
        print(name, {n: [round(v[method]['composite_pct'], 3) for method in ('sum-parts', 'whole-split-layout')]
                     for n, v in result.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('render', 'extract', 'evaluate'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.stage == 'render':
        render()
    elif args.stage == 'extract':
        extract(args.device)
    else:
        evaluate()
