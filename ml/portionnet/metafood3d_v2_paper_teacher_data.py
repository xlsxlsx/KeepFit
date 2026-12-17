"""Development-only tensors for the controlled PortionNet teacher experiments."""

from pathlib import Path

import numpy as np
import torch

from .common import atomic_checkpoint, sha256
from .compare_frozen_students import load_backbones
from .metafood3d_v2_train import BACKBONES, ReproductionNet
from .metafood3d_v2_under30 import VIEWS


def pixels(cache, view_rows, device):
    images = torch.from_numpy(cache[view_rows]).to(device).permute(0, 3, 1, 2).float().div_(255)
    center = images.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    spread = images.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return images.sub_(center).div_(spread).contiguous(memory_format=torch.channels_last)


def initial_backbone():
    return {name: weights.get_state_dict(progress=False, check_hash=True) for name, weights in BACKBONES.items()}


@torch.no_grad()
def image_features(data, device, cache_path):
    recipe = {'dataset': data.fingerprint, 'weights': {key: value.url for key, value in BACKBONES.items()},
              'dtype': 'float32', 'source_sha256': sha256(Path(__file__))}
    if cache_path.exists():
        cached = torch.load(cache_path, map_location='cpu', weights_only=True)
        if cached['recipe'] != recipe:
            raise ValueError('The RGB feature cache provenance changed.')
        matrix = cached['features']
    else:
        model = ReproductionNet(len(data.labels))
        load_backbones(model, initial_backbone())
        model.to(device).eval()
        model.resnet.to(memory_format=torch.channels_last)
        source, ids = data.rgb_cache(), data.view_indices.ravel()
        entries = []
        for start in range(0, len(ids), 48):
            view = pixels(source, ids[start:start + 48], device)
            entries.append(model.encode(view).cpu())
            if start and start % 2400 == 0:
                print(f'Cached {start}/{len(ids)} single-view RGB representations.', flush=True)
        matrix = torch.cat(entries)
        atomic_checkpoint(cache_path, {'recipe': recipe, 'features': matrix})
    if matrix.shape != (len(data.objects) * VIEWS, 1280) or not torch.isfinite(matrix).all():
        raise ValueError('The RGB feature cache contains an invalid tensor.')
    return matrix.to(device)


def geometry(data, device):
    ids = data.view_indices[:, 0] // VIEWS
    if np.any(data.view_indices[:, 0] % VIEWS):
        raise ValueError('The point cache requires one twenty-image block per physical object.')
    with np.load(data.root / 'geometry.npz', allow_pickle=False) as cache:
        points = torch.from_numpy(cache['points'][ids]).to(device)
        bounds = torch.from_numpy(cache['extents'][ids]).to(device).log()
    center = bounds[data.train].mean(0)
    spread = bounds[data.train].std(0, unbiased=False).clamp_min(1e-6)
    return points, (bounds - center) / spread


def donors(data):
    matched = np.arange(len(data.objects))
    for label in np.unique(data.classes[data.train]):
        group = data.train[data.classes[data.train] == label]
        if len(group) > 1:
            by_volume = group[np.argsort(data.targets[group, 0], kind='stable')]
            matched[by_volume] = np.roll(by_volume, len(group) // 2)
    eligible = data.train[matched[data.train] != data.train]
    if not (np.array_equal(np.sort(matched[eligible]), eligible)
            and np.array_equal(data.classes[eligible], data.classes[matched[eligible]])
            and np.all(np.isin(matched[eligible], data.train))):
        raise ValueError('Mismatched geometry donors must be a within-class training permutation.')
    ratio = data.targets[matched[eligible], 0] / data.targets[eligible, 0]
    factor = np.maximum(ratio, 1. / ratio)
    audit = {'eligible': len(eligible), 'training_objects': len(data.train),
             'median_larger_to_smaller_volume_ratio': float(np.median(factor)),
             'above_25_percent_difference': int((factor >= 1.25).sum()),
             'pairs': [{'recipient': data.objects[i]['object_id'], 'donor': data.objects[matched[i]]['object_id'],
                        'true_volume_ml': float(data.targets[i, 0]),
                        'donor_volume_ml': float(data.targets[matched[i], 0])} for i in eligible]}
    return matched, audit
