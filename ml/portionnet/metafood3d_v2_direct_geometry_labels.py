"""Prepare training geometry and measure its contribution on held training objects."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_under25 import ASSETS, PREPARED, SCRATCH, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under25_depth import depth_cache
from .metafood3d_v2_under30 import kernel_features, mean_and_std
from .metafood3d_v2_under30_semantics import appearance_kernel, ridge


OUTPUT = Path('research/portionnet/metafood3d-v2-direct-geometry-v1')
DEPTH_WEIGHT = .22
EXTENT_WEIGHT = .35


def load_geometry(study, scratch, workers=8):
    data = study.data
    path = data.root / 'geometry.npz'
    stamp = read_json(data.root / 'dataset.json')['cache_sha256']['geometry.npz']
    if sha256(path) != stamp:
        raise ValueError('Prepared point cloud cache changed.')
    # Keep actual extent labels in training-object order, with no development rows.
    indices = data.view_indices[data.train, 0] // VIEWS
    with np.load(path, allow_pickle=False) as store:
        dimensions = np.sort(store['extents'][indices], axis=-1)
    if dimensions.shape != (len(data.train), 3) or not np.isfinite(dimensions).all() or dimensions.min() <= 0:
        raise ValueError('Original point clouds have invalid extents.')
    depth, support, depth_path = depth_cache(data, scratch, workers)
    if depth.shape != (len(data.train) * VIEWS, 28, 28) or support.shape != depth.shape:
        raise ValueError('Depth supervision unexpectedly differs from the training views.')
    visible = study.tensor(support >= 140.)
    return (study.tensor(dimensions).log(), study.tensor(depth), visible,
            {'point_archive_sha256': stamp, 'training_depth_sha256': sha256(depth_path)})


def depth_features(surface, support):
    size = surface.shape[-1]
    axis = torch.linspace(-1., 1., size, dtype=surface.dtype, device=surface.device)
    count = support.sum((-2, -1)).clamp_min(1.)
    mean = (surface * support).sum((-2, -1)) / count
    centered = surface - mean[..., None, None]
    variance = (centered.square() * support).sum((-2, -1)) / count
    x = (centered * support * axis).sum((-2, -1)) / count
    y = (centered * support * axis[:, None]).sum((-2, -1)) / count
    return torch.stack((mean, variance.clamp_min(1e-6).sqrt(), x, y), dim=-1)


def scaled_kernels(values, fitted, held):
    mean, spread = mean_and_std(values[fitted])
    x = ((values - mean) / spread.clamp_min(.025)).clamp(-7., 7.)
    pools = x[fitted].mean(1)
    return kernel_features(pools, pools, True), kernel_features(x[held], pools, True)


def geometry_diagnostic(study, assets, dimensions, maps, masks, provenance, output):
    """Cross-fit a small quantity readout with actual geometry as a positive control."""
    data = study.data
    true_volume = study.tensor(data.targets[data.train, 0])
    true_weight = study.tensor(study.labels_g[data.train])
    amounts = torch.stack((true_volume, true_weight), axis=-1)
    logs = amounts.log()
    outline = study.tensor(study.outline[data.train])
    area = 1.5 * outline[..., :1]
    box = dimensions.sum(-1)[:, None, None].expand(-1, VIEWS, -1)
    widths = (dimensions - dimensions.mean(-1, keepdim=True))[:, None].expand(-1, VIEWS, -1)
    depth = depth_features(maps, masks).reshape(len(data.train), VIEWS, -1)
    rgb = [study.tensor(np.load(assets / filename, allow_pickle=False)[data.train, :, :width])
           for filename, width in (('imagenet-crop.npy', 768), ('spatial-texture.npy', 1280))]
    ids = np.full(len(data.objects), -1)
    ids[data.train] = np.arange(len(data.train))
    results = {arm: np.zeros((len(data.train), VIEWS, 2), dtype=np.float64)
               for arm in ('rgb', 'true_extent', 'true_extent_and_depth')}
    details = []
    for fit, check in data.folds(SCREEN_SEED):
        train, held = ids[fit], ids[check]
        raw_gram, raw_cross, _ = appearance_kernel(rgb, train, held)
        shape_g, shape_x = scaled_kernels(outline, train, held)
        base_g, base_x = raw_gram + .35 * shape_g, raw_cross + .35 * shape_x
        geom_g, geom_x = scaled_kernels(widths, train, held)
        depth_g, depth_x = scaled_kernels(depth, train, held)
        for name, scaling, gram, cross in (
                ('rgb', area, base_g, base_x),
                ('true_extent', box, base_g + .24 * geom_g, base_x + .24 * geom_x),
                ('true_extent_and_depth', box, base_g + .24 * geom_g + .20 * depth_g,
                 base_x + .24 * geom_x + .20 * depth_x)):
            y = logs[train] - scaling[train].mean(1)
            prediction, *_ = ridge(gram, cross, y, gram.new_tensor([.4]))
            estimated = (prediction[0] + scaling[held]).clamp(-6., 10.).exp()
            results[name][held] = estimated.cpu().numpy()
        details.append({'held_objects': [data.objects[i]['object_id'] for i in check], 'training_objects': len(fit)})
    large = true_weight.cpu().numpy() >= 187.
    scales = amounts.cpu().numpy()
    metrics = {}
    for arm, values in results.items():
        error = np.abs(values - scales[:, None]).mean(1)
        metrics[arm] = {'volume_mae_ml': float(error[:, 0].mean()), 'weight_mae_g': float(error[:, 1].mean()),
                        'large_portion_volume_mae_ml': float(error[large, 0].mean()),
                        'large_portion_weight_mae_g': float(error[large, 1].mean())}
        print(f"Training-only geometry diagnostic {arm}: V {metrics[arm]['volume_mae_ml']:.2f} mL, "
              f"W {metrics[arm]['weight_mae_g']:.2f} g.", flush=True)
    archive = output / 'training-geometry-diagnostic.npz'
    np.savez_compressed(archive, expected=scales, original_training_indices=data.train, **results)
    atomic_json(output / 'training-geometry-diagnostic.json',
                {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'training_objects': len(data.train),
                 'views': len(data.train) * VIEWS, 'large_portion_objects': int(large.sum()), 'ridge_penalty': .4,
                 'evaluation': 'Original training split only, grouped five-fold positive control with actual geometry',
                 'development_geometry_rows_read': 0, 'historical_test_geometry_rows_read': 0,
                 'folds': details, 'metrics': metrics, 'provenance': provenance,
                 'source_sha256': sha256(Path(__file__)), 'prediction_sha256': sha256(archive)})


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(SCREEN_SEED)
    dimensions, maps, masks, provenance = load_geometry(study, args.scratch)
    geometry_diagnostic(study, args.assets, dimensions, maps, masks, provenance, args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--scratch', type=Path, default=SCRATCH)
    run(parser.parse_args())
