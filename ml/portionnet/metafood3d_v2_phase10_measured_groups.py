"""Compare a scene once versus 2, 4, or 8 known, disjoint food groups then sum."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from . import metafood3d_v2_dino_large as dino
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_features as encoder
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, foreground_features


OUTPUT = Path('research/portionnet/metafood3d-v2-phase10-measured-groups-v1')
COUNTS = (1, 2, 4, 8)
GROUP_SLOTS = tuple((count, i) for count in COUNTS for i in range(count))
SCENES = 40
CAMERA_VIEWS = (0, 7)
FRAME = 224
STRENGTH = .6


def owners_and_folds(data):
    # One measured object belongs to one scene. Scene membership is independent of the labels.
    rng = np.random.default_rng(7)
    owners = rng.permutation(data.train)[:SCENES * 8].reshape(SCENES, 8)
    assignment = np.zeros(len(data.objects), dtype=int) - 1
    for k, (_, held) in enumerate(data.folds(7)):
        assignment[held] = k
    assignment[owners] = (np.arange(SCENES) % 5)[:, None]
    return owners, assignment


def component(image):
    keep = image.max(-1) > 2
    y, x = np.nonzero(keep)
    if not len(y):
        raise ValueError('Empty measured food portrait.')
    rgb = image[y.min():y.max() + 1, x.min():x.max() + 1].copy()
    rgb[rgb.max(-1) <= 2] = 0
    return rgb


def prepared_views(data, owners):
    raw = data.rgb_cache()
    pictures = np.zeros((len(owners), len(CAMERA_VIEWS), len(GROUP_SLOTS), FRAME, FRAME, 3), dtype=np.uint8)
    scales = np.zeros((len(owners), len(CAMERA_VIEWS)))
    # All components in one scene receive the same image-plane scaling.
    # The 224-pixel canvas, placement, and all retained RGB values persist across partitions.
    for i, ids in enumerate(owners):
        for v, angle in enumerate(CAMERA_VIEWS):
            parts = [component(raw[data.view_indices[key, angle]]) for key in ids]
            factor = min(48. / max(x.shape[1] for x in parts), 96. / max(x.shape[0] for x in parts), 1.)
            scales[i, v] = factor
            layers = np.zeros((8, FRAME, FRAME, 3), dtype=np.uint8)
            for j, crop in enumerate(parts):
                h, w = crop.shape[:2]
                size = max(1, round(w * factor)), max(1, round(h * factor))
                small = np.asarray(Image.fromarray(crop).resize(size, Image.Resampling.BICUBIC)).copy()
                small[small.max(-1) <= 2] = 0
                x = 28 + 56 * (j % 4) - size[0] // 2
                y = 56 + 112 * (j // 4) - size[1] // 2
                layers[j, y:y + size[1], x:x + size[0]] = small
            mask = layers.max(-1) > 2
            if (mask.sum(0) > 1).any() or not mask.reshape(8, -1).any(1).all():
                raise ValueError('A scene clipped, overlapped, or omitted a measured food.')
            for k, (count, j) in enumerate(GROUP_SLOTS):
                width = 8 // count
                pictures[i, v, k] = layers[j * width:(j + 1) * width].max(0)
            for count in COUNTS[1:]:
                matches = (np.asarray([c for c, _ in GROUP_SLOTS]) == count)
                np.testing.assert_array_equal(pictures[i, v, matches].max(0), pictures[i, v, 0])
    return pictures, scales


@torch.inference_mode()
def extract(data, owners, signature):
    path = OUTPUT / 'features.npz'
    lock = OUTPUT / 'features.json'
    if path.exists() or lock.exists():
        raise FileExistsError(path)
    pictures, fractions = prepared_views(data, owners)
    rows = pictures.reshape(-1, FRAME, FRAME, 3)
    device = torch.device('cuda')
    dtype = torch.bfloat16
    weights = encoder.WEIGHTS
    if sha256(weights) != dino.HF_SHA:
        raise ValueError('The verified DINOv2-L checkpoint changed.')
    model = dino.load_model(weights, dino.DEPENDENCIES / 'src' / f'MoGe-{dino.MOGE_REVISION}', device, dtype)
    center = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    batches = []
    for start in range(0, len(rows), 24):
        result = encoder.features(model, rows[start:start + 24], 'full', device, center, spread, dtype)
        batches.append(result['full'])
    rgb = np.concatenate(batches).reshape(*pictures.shape[:3], -1)
    outline = np.asarray([foreground_features(x) for x in rows]).reshape(*pictures.shape[:3], -1)
    np.savez_compressed(path, owners=owners, rgb=rgb, outline=outline, fractions=fractions)
    samples = OUTPUT / 'illustration.npz'
    np.savez_compressed(samples, frames=pictures[:1, 0])
    atomic_json(lock, {**signature, 'features_sha256': sha256(path), 'illustration_sha256': sha256(samples),
                       'checkpoint_sha256': sha256(weights), 'images': len(rows), 'no_clipping_or_overlap': True})
    print(f'Encoded {len(rows)} fixed-canvas conditions for {len(owners)} disjoint scenes.', flush=True)


def labels(data, owners):
    measurements = data.targets[owners].astype(np.float64)
    return np.stack([measurements[:, j * (8 // c):(j + 1) * (8 // c)].sum(1) for c, j in GROUP_SLOTS], axis=1)


def fit_controls(original, scene, fit, fit_scene, held_scene, target, group_target):
    kernels = {}
    for name, weight in (('rgb', 1.), ('outline', .4)):
        x = original[name][fit]
        entries = scene[name][fit_scene]
        h = scene[name][held_scene]
        size = x.shape[-1]
        if name == 'rgb':
            center = x.mean((0, 1))
            a = common.unit(np.concatenate((x.mean(1), entries.mean(1).reshape(-1, size))) - center)
            b = common.unit(h.reshape(-1, size) - center)

            def kernel(a, b):
                dot = a @ b.T
                return dot + np.exp(3. * (dot - 1.))
        else:
            q = np.quantile(x.reshape(-1, size), (.05, .50, .95), axis=0).astype(np.float32)
            spread = ((q[2] - q[0]) / 3.2897).clip(.025)

            def normalize(x):
                return ((x - q[1]) / spread).clip(-5., 5.)

            a = np.concatenate((np.median(normalize(x), axis=1), np.median(normalize(entries), axis=1).reshape(-1, size)))
            b = normalize(h).reshape(-1, size)

            def kernel(a, b):
                dot = (a @ b.T) / a.shape[-1]
                distance = (np.square(a).mean(1, keepdims=True) + np.square(b).mean(1) - 2. * dot).clip(0.)
                return .25 * dot + np.exp(-.65 * distance)
        kernels[name] = weight * kernel(a, a), weight * kernel(b, a)
    gram, cross = [np.asarray(sum(x[i] for x in kernels.values()), dtype=np.float64) for i in (0, 1)]
    n = len(fit)
    end = len(GROUP_SLOTS)
    extra = STRENGTH / np.asarray([count for count, _ in GROUP_SLOTS])
    weight = np.r_[np.ones(n), np.tile(extra, len(fit_scene))]
    y = np.log1p(np.concatenate((target[fit], group_target[fit_scene].reshape(-1, 2))))

    def solve(indices):
        system = gram[np.ix_(indices, indices)].copy()
        w = weight[indices]
        system.flat[::len(system) + 1] += common.PENALTY / w
        center = np.average(y[indices], axis=0, weights=w)
        result = cross[:, indices] @ np.linalg.solve(system, y[indices] - center) + center
        return np.expm1(result.clip(0., 11.)).reshape(*scene['rgb'][held_scene].shape[:3], 2)

    only_scene_whole = np.r_[np.arange(n), n + np.arange(len(fit_scene)) * end]
    predictions = {'single-food-trained': solve(np.arange(n)), 'whole-scene-trained': solve(only_scene_whole),
                   'all-group-sizes-trained': solve(np.arange(len(weight)))}
    group_indices = np.asarray([c for c, _ in GROUP_SLOTS])
    by_count = np.empty_like(predictions['single-food-trained'])
    for count in COUNTS:
        per_number = np.flatnonzero(group_indices == count)
        add = n + (np.arange(len(fit_scene))[:, None] * end + per_number).ravel()
        by_count[:, :, per_number] = solve(np.r_[np.arange(n), add])[:, :, per_number]
    predictions['separately-trained-by-group-count'] = by_count
    return predictions


def summarize(estimates, truth, scale):
    resample = np.random.default_rng(7).integers(len(truth), size=(10000, len(truth)))
    total = truth[:, :1]
    counts = np.asarray([c for c, _ in GROUP_SLOTS])
    tables = {}
    for key, prediction in estimates.items():
        table = {}
        ordinary = np.abs(prediction[:, :, 0] - total)
        for count in COUNTS:
            parts = prediction[:, :, counts == count]
            forecast = parts.sum(axis=2)
            residual = forecast - total
            error = np.abs(residual)
            delta = (error - ordinary).mean(1)
            nested = (delta / scale).mean(-1) * 100.
            relative = 100. * np.abs(residual / total)
            actual = truth[:, None, counts == count]
            outcome = {'mae_ml_kcal': error.mean((0, 1)).tolist(), 'signed_bias_ml_kcal': residual.mean((0, 1)).tolist(),
                       'mape_pct': relative.mean((0, 1)).tolist(), 'normalized_mae_pct': float((error / scale).mean() * 100.),
                       'paired_delta_normalized_pp_ci95': np.quantile(nested[resample].mean(1), [.025, .975]).tolist(),
                       'scenes_better_volume': int((delta[:, 0] < 0.).sum()), 'scenes_better_energy': int((delta[:, 1] < 0.).sum()),
                       'mean_sum_of_absolute_group_errors_ml_kcal': np.abs(parts - actual).sum(2).mean((0, 1)).tolist()}
            table[str(count)] = outcome
        tables[key] = table
    return tables


def score(data, owners, fold, signature):
    path, cert = OUTPUT / 'features.npz', read_json(OUTPUT / 'features.json')
    if cert['features_sha256'] != sha256(path) or any(cert[k] != v for k, v in signature.items()):
        raise ValueError('The image data or scene assignment changed.')
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['owners'], owners)
        scene = {name: z[name] for name in ('rgb', 'outline')}
    visual, outline, _ = common.rgb_inputs(data)
    original = {'rgb': visual[1], 'outline': outline}
    group_target = labels(data, owners)
    target = data.targets.astype(np.float64)
    estimates = {}
    splits = []
    for n in range(5):
        fit = data.train[fold[data.train] != n]
        fit_s = np.flatnonzero(fold[owners[:, 0]] != n)
        query = np.flatnonzero(fold[owners[:, 0]] == n)
        if np.intersect1d(fit, owners[query]).size or not np.isin(owners[fit_s], fit).all():
            raise ValueError('The source objects must be fully isolated by scene.')
        for name, block in fit_controls(original, scene, fit, fit_s, query, target, group_target).items():
            estimates.setdefault(name, np.full((*scene['rgb'].shape[:3], 2), np.nan))[query] = block
        splits.append({'fit_objects': fit.tolist(), 'fit_scenes': fit_s.tolist(), 'held_scenes': query.tolist()})
    if not all(np.isfinite(v).all() for v in estimates.values()):
        raise ValueError('A measured scene is missing a held prediction.')
    results = summarize(estimates, group_target, target[data.train].mean(0))
    ledger = OUTPUT / 'held-scenes.csv'
    with ledger.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['model', 'scene', 'view', 'groups', 'group', 'true_ml', 'true_kcal', 'pred_ml', 'pred_kcal'])
        for name, z in estimates.items():
            for i in range(len(z)):
                for j, view in enumerate(CAMERA_VIEWS):
                    for k, (count, group) in enumerate(GROUP_SLOTS):
                        writer.writerow((name, i, view, count, group, *group_target[i, k], *z[i, j, k]))
    atomic_json(OUTPUT / 'results.json', {**signature, 'results': results, 'folds': splits,
                'features_sha256': sha256(path), 'ledger_sha256': sha256(ledger), 'development_evaluations': 0})
    print({name: {c: x['mae_ml_kcal'] for c, x in rows.items()} for name, rows in results.items()}, flush=True)


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    owners, folds = owners_and_folds(data)
    signature = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'owners': owners.tolist(),
                 'groups': list(COUNTS), 'views': list(CAMERA_VIEWS), 'test_evaluations': 0,
                 'method': 'Source objects have measured quantities. Scene compositions use disjoint RGB portraits.'}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if stage == 'extract':
        extract(data, owners, signature)
    else:
        score(data, owners, folds, signature)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('extract', 'score'))
    run(parser.parse_args().stage)
