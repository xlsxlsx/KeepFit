"""Extract DINOv2-L responses to pure raster changes and foreground-safe digital zoom."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_dino_large import DEPENDENCIES, DIMENSION, HF_SHA, MOGE_REVISION, load_model
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-resize-v1')
WEIGHTS = Path('models/portionnet/pretrained/dinov2-large-pytorch_model.bin')
SOURCE = DEPENDENCIES / 'src' / f'MoGe-{MOGE_REVISION}'
SLOTS = Path('research/portionnet/metafood3d-v2-phase5-unidepth-v1/training-oof.npz')
VARIANTS = ('original', 'resample112', 'resample56', 'zoom-out080', 'zoom-in125')


def foreground_bounds(foreground):
    n, _, h, w = foreground.shape
    horizontal = foreground[:, 0].any(1)
    vertical = foreground[:, 0].any(2)
    if not foreground.flatten(1).any(1).all():
        raise ValueError('Every rendered RGB must contain foreground.')

    def interval(present, length):
        positions = torch.arange(length, device=present.device).expand(n, -1)
        lo = torch.where(present, positions, length).amin(1)
        hi = torch.where(present, positions, -1).amax(1)
        return lo, hi

    return *interval(horizontal, w), *interval(vertical, h)


def transform(image, kind):
    if kind == 'original':
        return image, image.new_ones(len(image))
    if kind.startswith('resample'):
        side = int(kind.removeprefix('resample'))
        reduced = F.interpolate(image, size=(side, side), mode='bicubic', align_corners=False, antialias=True)
        out = F.interpolate(reduced.clamp(0., 1.), size=image.shape[-2:], mode='bicubic', align_corners=False, antialias=True)
        return out.clamp(0., 1.).mul(255).round().div(255), image.new_ones(len(image))

    _, _, h, w = image.shape
    left, right, top, bottom = foreground_bounds(image.amax(1, keepdim=True) > 2 / 255)
    x_center, y_center = (left + right + 1.) / w - 1., (top + bottom + 1.) / h - 1.
    # Scale around the existing foreground center. Reserve a two-pixel margin
    # and one more source pixel for the bilinear kernel when computing the bound.
    x_extent, y_extent = (right - left + 2.) / w, (bottom - top + 2.) / h
    safe = torch.minimum((1. - 4. / w - x_center.abs()) / x_extent,
                         (1. - 4. / h - y_center.abs()) / y_extent)
    scale = image.new_full((len(image),), .8) if kind == 'zoom-out080' else safe.clamp(1., 1.25)
    inverse = scale.reciprocal()
    theta = image.new_zeros((len(image), 2, 3))
    theta[:, 0, 0] = theta[:, 1, 1] = inverse
    theta[:, 0, 2] = x_center * (1. - inverse)
    theta[:, 1, 2] = y_center * (1. - inverse)
    grid = F.affine_grid(theta, image.shape, align_corners=False)
    warped = F.grid_sample(image, grid, align_corners=False).mul(255).round().div(255)
    return torch.where((scale == 1.)[:, None, None, None], image, warped), scale


def silhouette(image):
    n, _, h, w = image.shape
    mask = image.amax(1, keepdim=True) > 2 / 255
    left, right, top, bottom = foreground_bounds(mask)
    alpha = mask.float().reshape(n, -1).mean(1)
    horizontal, vertical = (right - left + 1) / w, (bottom - top + 1) / h
    return mask, torch.stack((alpha, horizontal, vertical, alpha / (horizontal * vertical)), dim=1).log()


def index(data, split):
    if split == 'train':
        with np.load(SLOTS, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored['ids'], data.train)
            slots = stored['slots']
            np.testing.assert_array_equal(stored['frames'], data.view_indices[data.train[:, None], slots])
        return data.train, slots
    return data.val, np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    data = Development.load(PREPARED)
    views = data.rgb_cache()
    digest = sha256(WEIGHTS)
    if digest != HF_SHA:
        raise ValueError('The official DINOv2 checkpoint changed.')
    recipe = {'source_sha256': sha256(__file__), 'dataset': data.fingerprint, 'checkpoint_sha256': digest,
              'rgb_manifest_sha256': read_json(PREPARED / 'dataset.json')['cache_sha256']['rgb.npy'],
              'training_slots_sha256': sha256(SLOTS), 'variant_order': list(VARIANTS),
              'inference_image_size': list(views.shape[1:3]), 'precision': str(dtype), 'test_evaluations': 0}
    args.output.mkdir(parents=True, exist_ok=True)
    backbone = load_model(WEIGHTS, SOURCE, device, dtype)
    mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    splits = ('train', 'dev') if args.split == 'both' else (args.split,)
    for split in splits:
        ids, slots = index(data, split)
        indices = data.view_indices[ids[:, None], slots].ravel()
        rows = len(indices)
        archive = args.output / f'{split}-features.npz'
        info = args.output / f'{split}-features.json'
        if archive.exists() or info.exists():
            raise FileExistsError(archive)
        full = np.empty((len(VARIANTS), rows, DIMENSION), np.float32)
        part = np.empty_like(full)
        outline = np.empty((len(VARIANTS), rows, 4), np.float32)
        zoom = np.empty((len(VARIANTS), rows), np.float32)
        for arm, variant in enumerate(VARIANTS):
            for start in range(0, rows, args.batch):
                stop = min(start + args.batch, rows)
                rgb = torch.from_numpy(np.array(views[indices[start:stop]], copy=True)).to(device)
                image, scale = transform(rgb.permute(0, 3, 1, 2).float().div(255), variant)
                foreground, shape = silhouette(image)
                vectors = backbone.forward_features(((image - mean) / std).to(dtype))
                weights = F.avg_pool2d(foreground.float(), 14, 14).flatten(1)
                tokens = vectors['x_norm_patchtokens'].float()
                masked = (tokens * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(.01)
                full[arm, start:stop] = vectors['x_norm_clstoken'].float().cpu().numpy()
                part[arm, start:stop] = masked.cpu().numpy()
                outline[arm, start:stop] = shape.cpu().numpy()
                zoom[arm, start:stop] = scale.cpu().numpy()
            print(f'{split} {variant}: {rows} RGB images', flush=True)
        if not all(np.isfinite(x).all() for x in (full, part, outline, zoom)):
            raise ValueError('Image features must be finite.')
        np.savez(archive, full=full, part=part, outline=outline, zoom=zoom, ids=ids, slots=slots, frames=indices)
        atomic_json(info, {**recipe, 'split': split, 'rows_per_variant': rows, 'sha256': sha256(archive)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train', 'dev', 'both'), default='both')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
