"""Verify mitigation by bringing the visible food to a consistent foreground occupancy."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_phase8_resize as readout
from . import metafood3d_v2_phase8_resize_features as raw
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-resize-canonical-v1')
READOUTS = ('canonical-only', 'canonical-augmented')
WEIGHTS = (.25, .5, .75, 1.)


def canonicalize(image):
    _, _, h, w = image.shape
    left, right, top, bottom = raw.foreground_bounds(image.amax(1, keepdim=True) > 12 / 255)
    center_x, center_y = (left + right + 1.) / w - 1., (top + bottom + 1.) / h - 1.
    # Reserve a fixed margin around the longest visible axis, without changing the aspect ratio.
    extent = torch.maximum((right - left + 1.) / w, (bottom - top + 1.) / h)
    inverse_scale = extent / .76
    theta = image.new_zeros((len(image), 2, 3))
    theta[:, 0, 0] = theta[:, 1, 1] = inverse_scale
    theta[:, 0, 2], theta[:, 1, 2] = center_x, center_y
    return F.grid_sample(image, F.affine_grid(theta, image.shape, align_corners=False), align_corners=False)


@torch.inference_mode()
def extract(data, batch, device):
    device = torch.device(device)
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    digest = sha256(raw.WEIGHTS)
    if digest != raw.HF_SHA:
        raise ValueError('The pretrained DINOv2 checkpoint changed.')
    model = raw.load_model(raw.WEIGHTS, raw.SOURCE, device, dtype)
    mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    images = data.rgb_cache()
    for split in ('train', 'dev'):
        path = OUTPUT / f'{split}-features.npz'
        if path.exists():
            raise FileExistsError(path)
        ids, slots = raw.index(data, split)
        frames = data.view_indices[ids[:, None], slots].ravel()
        n = len(frames)
        features = np.empty((len(raw.VARIANTS), n, raw.DIMENSION), dtype=np.float32)
        for kind, name in enumerate(raw.VARIANTS):
            for i in range(0, n, batch):
                stop = min(i + batch, n)
                rgb = torch.from_numpy(np.array(images[frames[i:stop]], copy=True)).to(device)
                y, _ = raw.transform(rgb.permute(0, 3, 1, 2).float().div(255), name)
                y = canonicalize(y)
                vectors = model.forward_features(((y - mean) / std).to(dtype))
                weights = F.avg_pool2d((y.amax(1, keepdim=True) > 12 / 255).float(), 14, 14).flatten(1)
                foreground = (vectors['x_norm_patchtokens'].float() * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(.01)
                features[kind, i:stop] = ((vectors['x_norm_clstoken'].float() + foreground) * .5).cpu().numpy()
            print(f'Canonical {split} {name}: {n} images.', flush=True)
        if not np.isfinite(features).all():
            raise ValueError('The canonical features must be finite.')
        np.savez(path, features=features.reshape(len(raw.VARIANTS), *slots.shape, -1), ids=ids, slots=slots, frames=frames)
        atomic_json(path.with_suffix('.json'), {'sha256': sha256(path), 'dataset': data.fingerprint,
                                                'checkpoint_sha256': digest, 'transform_source_sha256': sha256(raw.__file__),
                                                'canonical_source_sha256': sha256(__file__), 'test_evaluations': 0})


def load(data, split):
    path = OUTPUT / f'{split}-features.npz'
    info = read_json(path.with_suffix('.json'))
    if (info['sha256'] != sha256(path) or info['dataset'] != data.fingerprint
            or info['checkpoint_sha256'] != raw.HF_SHA or info['transform_source_sha256'] != sha256(raw.__file__)
            or info['canonical_source_sha256'] != sha256(__file__) or info['test_evaluations'] != 0):
        raise ValueError('The canonical features were produced with another protocol.')
    ids, slots = raw.index(data, split)
    with np.load(path, allow_pickle=False) as a:
        np.testing.assert_array_equal(a['ids'], ids)
        np.testing.assert_array_equal(a['slots'], slots)
        np.testing.assert_array_equal(a['frames'], data.view_indices[ids[:, None], slots].ravel())
        return a['features'], info


def forecast(fitted, held, truth):
    predictions = {}
    for method, augment in zip(READOUTS, (False, True), strict=True):
        gram, cross = readout.visual_kernel(readout.training_views(fitted, augment), held)
        values, _ = readout.kernels.readout(gram, cross, np.log1p(truth))
        predictions[method] = np.expm1(values.clip(0., 9.3)).reshape(*held.shape[:3], 2)
    return predictions


def fit_compare(data, canonical, original, target):
    predictions = {name: np.full((*canonical.shape[:3], 2), np.nan) for name in READOUTS}
    for fit, held in data.folds(readout.kernels.SEED):
        a, b = (np.searchsorted(data.train, x) for x in (fit, held))
        result = forecast(canonical[:, a], canonical[:, b], target[a])
        for name, values in result.items():
            predictions[name][:, b] = values
    predictions[readout.BASE] = readout.oof(data, original)[readout.BASE]
    table = {}
    denom = target.mean(0)
    for name in READOUTS:
        for strength in WEIGHTS:
            combined = (1. - strength) * predictions[readout.BASE] + strength * predictions[name]
            table[name, strength] = readout.comparison(combined, target, denom)
    baseline = readout.comparison(predictions[readout.BASE], target, denom)
    safe = [key for key, values in table.items() if values['scores']['original']['composite_pct'] <= baseline['scores']['original']['composite_pct']
            and values['worst_transformed_composite_pct'] <= baseline['worst_transformed_composite_pct']]
    selected = min(safe, key=lambda key: table[key]['average_zoom_drift_pp'], default=None)
    fallback = min(table, key=lambda key: table[key]['worst_transformed_composite_pct'])
    return {'without_original_regression': selected, 'minimum_worst_score': fallback,
            'baseline': baseline, 'training_only': {f'{k}-{w:g}': value for (k, w), value in table.items()}}


def run(args):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'extract':
        extract(data, args.batch, args.device)
        return
    canonical, info = load(data, 'train')
    original, _, raw_info = readout.cache(data, raw.OUTPUT, 'train')
    target = data.targets[data.train].astype(np.float64)
    lock_path = OUTPUT / 'training-lock.json'
    stamp = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'raw_feature_sha256': raw_info['sha256'],
             'canonical_feature_sha256': info['sha256'], 'test_evaluations': 0}
    if args.stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        selected = fit_compare(data, canonical, original, target)
        atomic_json(lock_path, {**stamp, **selected, 'development_evaluations': 0})
        print(f'Locked canonical robust readout {selected["without_original_regression"]}. '
              f'Minimum worst score recipe {selected["minimum_worst_score"]}.', flush=True)
        return
    lock = read_json(lock_path)
    if any(lock[k] != v for k, v in stamp.items()):
        raise ValueError('The canonical readout or training data changed.')
    dev, metadata = load(data, 'dev')
    raw_result = read_json(raw.OUTPUT / 'results.json')
    old_archive = raw.OUTPUT / 'development-predictions.npz'
    if raw_result['archive_sha256'] != sha256(old_archive) or raw_result['test_evaluations'] != 0:
        raise ValueError('The comparison readout was generated with another protocol.')
    with np.load(old_archive, allow_pickle=False) as values:
        np.testing.assert_array_equal(values['ids'], data.val)
        np.testing.assert_array_equal(values['frames'], data.view_indices[data.val])
        baseline = values[readout.BASE]
    estimates = forecast(canonical, dev, target)
    for field in ('without_original_regression', 'minimum_worst_score'):
        selection = lock[field]
        if selection:
            method, strength = selection
            estimates[field] = (1. - strength) * baseline + strength * estimates[method]
    truth = data.targets[data.val].astype(np.float64)
    scores = {name: readout.comparison(values, truth, target.mean(0)) for name, values in estimates.items()}
    path = OUTPUT / 'development-predictions.npz'
    if path.exists():
        raise FileExistsError(path)
    np.savez(path, frames=data.view_indices[data.val], ids=data.val, **estimates)
    atomic_json(OUTPUT / 'results.json', {'results': scores, 'baseline': raw_result['results'][readout.BASE],
                                         'training_lock_sha256': sha256(lock_path), 'feature_sha256': metadata['sha256'],
                                         'predictions_sha256': sha256(path), 'test_evaluations': 0, 'development_images': int(dev.shape[1] * dev.shape[2])})
    for name, row in scores.items():
        print(name, 'original', row['scores']['original'], 'zoom drift', row['average_zoom_drift_pp'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('extract', 'train', 'evaluate'))
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())
