"""Build matched same-render controls for physical scale and digital zoom."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_moge3_mesh_pairs as mesh
from . import metafood3d_v2_phase8_resize_canonical as canonical
from . import metafood3d_v2_phase8_resize_features as raw
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/portionnet-camera-factor-v1')
NAMES = ('original', 'physical-small', 'physical-large', 'zoom-small', 'zoom-large')
SIDES = (0, 2)


def warp(images, linear, cx, cy):
    matrix = images.new_zeros((len(images), 2, 3))
    inverse = linear.reciprocal()
    matrix[:, 0, 0] = matrix[:, 1, 1] = inverse
    matrix[:, 0, 2] = cx * (1. - inverse)
    matrix[:, 1, 2] = cy * (1. - inverse)
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False).mul(255).round().div(255)


def zoom_pairs(middle, physical):
    _, _, h, w = middle.shape
    background = middle.amax(1, keepdim=True) > 2 / 255
    left, right, top, bottom = raw.foreground_bounds(background)
    x = (left + right + 1.) / w - 1.
    y = (top + bottom + 1.) / h - 1.
    left_extent, right_extent = (right - left + 2.) / w, (bottom - top + 2.) / h
    safe = torch.minimum((1. - 2. / w - x.abs()) / left_extent, (1. - 2. / h - y.abs()) / right_extent)
    _, original_shape = raw.silhouette(middle)
    _, real_shape = raw.silhouette(physical)
    goal = (real_shape[:, 0] - original_shape[:, 0]) / 2.
    amount = goal.exp().minimum(safe.clamp_min(.9)).clamp_min(.55)
    for _ in range(3):
        zoom = warp(middle, amount, x, y)
        _, zoom_shape = raw.silhouette(zoom)
        error = (real_shape[:, 0] - zoom_shape[:, 0]) / 2.
        amount = (amount * error.exp()).minimum(safe.clamp_min(.9)).clamp_min(.55)
    zoom = warp(middle, amount, x, y)
    _, zoom_shape = raw.silhouette(zoom)
    error = (real_shape[:, 0] - zoom_shape[:, 0]).abs() / 2.
    return zoom, amount, error


def embed(model, images, dtype, center, spread):
    normalized = ((images - center) / spread).to(dtype)
    full = model.forward_features(normalized)['x_norm_clstoken'].float()
    crops = canonical.canonicalize(images)
    reduced = model.forward_features(((crops - center) / spread).to(dtype))
    alpha = F.avg_pool2d((crops.amax(1, keepdim=True) > 12 / 255).float(), 14, 14).flatten(1)
    parts = (reduced['x_norm_patchtokens'].float() * alpha.unsqueeze(-1)).sum(1) / alpha.sum(1, keepdim=True).clamp_min(.01)
    context = (reduced['x_norm_clstoken'].float() + parts) * .5
    _, outline = raw.silhouette(images)
    return torch.cat((full, context, outline), dim=1).cpu().numpy()


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    device = torch.device('cuda')
    dtype = torch.bfloat16
    data = Development.load(PREPARED)
    items, manifest, receipts = mesh.checked_items(data)
    weights = sha256(raw.WEIGHTS)
    if weights != raw.HF_SHA:
        raise ValueError('DINO checkpoint differs from the signed original RGB source.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    features_path = OUTPUT / 'same-render-features.npz'
    info = OUTPUT / 'same-render-features.json'
    slots = manifest['angles']
    scales = np.array(manifest['linear_scales'], dtype=np.float32)
    stamp = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'weights_sha256': weights,
             'canonical_sha256': sha256(canonical.__file__), 'transform_sha256': sha256(raw.__file__),
             'source_render_hashes': [p[2] for p in items], 'transforms': NAMES, 'test_evaluations': 0,
             'matching': 'digitally scale the unit render to match physical render foreground area; retain centered no-clipping zoom',
             **receipts}
    if features_path.exists() and info.exists():
        old = read_json(info)
        if all(old[key] == value for key, value in {**stamp, 'transforms': list(NAMES)}.items()) and old['sha256'] == sha256(features_path):
            print('Existing same-render controls verified.', flush=True)
            return
        raise ValueError('Saved control features differ from this protocol.')
    model = raw.load_model(raw.WEIGHTS, raw.SOURCE, device, dtype)
    center = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    width = 2 * raw.DIMENSION + 4
    bank = np.empty((len(items), len(NAMES), len(slots), width), np.float32)
    zoom = np.empty((len(items), 2, len(slots)), np.float32)
    error = np.empty_like(zoom)
    for start in range(0, len(items), 8):
        size = min(8, len(items) - start)
        pixels = []
        for _, path, _ in items[start:start + size]:
            with np.load(path, allow_pickle=False) as stored:
                pixels.append(stored['rgb'])
        vectors = torch.from_numpy(np.stack(pixels)).to(device).permute(1, 0, 2, 5, 3, 4)
        small, middle, large = vectors.reshape(3, size * len(slots), 3, 224, 224).float().div_(255.)
        controls, factors, errors = zip(*(zoom_pairs(middle, size_img) for size_img in (small, large)), strict=True)
        for which, images in enumerate((middle, small, large, *controls)):
            embedding = np.concatenate([embed(model, piece, dtype, center, spread) for piece in images.split(32)])
            bank[start:start + size, which] = embedding.reshape(size, len(slots), width)
        zoom[start:start + size] = torch.stack(factors, dim=1).cpu().numpy().reshape(size, len(slots), 2).transpose(0, 2, 1)
        error[start:start + size] = torch.stack(errors, dim=1).cpu().numpy().reshape(size, len(slots), 2).transpose(0, 2, 1)
        print(f'Same-render controls {start + size}/{len(items)} food objects.', flush=True)
    if not all(np.isfinite(x).all() for x in (bank, zoom, error)):
        raise ValueError('Nonfinite control features or area comparison.')
    stage = features_path.with_suffix('.tmp.npz')
    np.savez(stage, features=bank, ids=[i for i, _, _ in items], scales=scales, angles=slots, zoom=zoom, match_error=error)
    stage.replace(features_path)
    atomic_json(info, {**stamp, 'sha256': sha256(features_path), 'rows': int(np.prod(bank.shape[:-1])),
                       'median_absolute_log_linear_match_error': float(np.median(error)),
                       'pairs_within_two_percent': int((error < .02).sum()), 'all_pairs': int(error.size)})


if __name__ == '__main__':
    run()
