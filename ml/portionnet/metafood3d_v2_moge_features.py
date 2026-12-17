"""Extract single-view MoGe-2 geometric measurements from training and development RGB."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED, load_index
from .metafood3d_v2_under30 import VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-moge-v1')
DEPENDENCIES = Path('.cache/official-moge2')
WEIGHT = Path('models/portionnet/pretrained/moge-2-vits-normal.pt')
WEIGHT_HASH = '79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc'
MOGE_REVISION = 'b942f00bdc2a2a23ebb474fbe034d487e6dcceec'
UTILS_REVISION = '3fab839f0be9931dac7c8488eb0e1600c236e183'
FEATURE_NAMES = (
    'valid_fraction', 'moge_mask_coverage', 'focal_x', 'focal_y',
    'depth_log_p05', 'depth_log_p25', 'depth_log_p50', 'depth_log_p75', 'depth_log_p95',
    'depth_log_span', 'depth_log_iqr', 'depth_relative_iqr',
    'axis_log_width', 'axis_log_height', 'axis_log_depth',
    'pca_log_long', 'pca_log_middle', 'pca_log_short',
    'pca_log_box_ml', 'log_projected_area_m2', 'log_relief_volume_ml',
    'log_visible_surface_m2', 'log_centered_normal_dispersion',
)


def load_model(weights, dependencies, device):
    if sha256(weights) != WEIGHT_HASH:
        raise ValueError('The MoGe-2 checkpoint does not match the official SHA-256.')
    for relative in ('deps', 'hub-deps', f'src/MoGe-{MOGE_REVISION}', f'src/utils3d-{UTILS_REVISION}'):
        sys.path.insert(0, str((dependencies / relative).resolve()))
    from moge.model.v2 import MoGeModel

    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    model = MoGeModel(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model'], strict=True)
    model.enable_pytorch_native_sdpa()
    return model.to(device).eval()


def measure(frame, outputs, i):
    foreground = frame.max(axis=-1) > 2
    points = outputs['points'][i]
    depth = outputs['depth'][i]
    finite = np.isfinite(points).all(-1) & np.isfinite(depth) & (depth > 0)
    valid = foreground & finite
    coverage = (foreground & outputs['mask'][i]).sum() / max(1, foreground.sum())
    fx, fy = np.diag(outputs['intrinsics'][i])[:2]
    result = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    result[:4] = valid.sum() / max(1, foreground.sum()), coverage, fx, fy
    if valid.sum() < 12 or not np.isfinite(fx * fy) or min(fx, fy) <= 0:
        return np.nan_to_num(result, posinf=0, neginf=0)

    z = depth[valid].astype(np.float64)
    d05, d25, d50, d75, d95 = np.quantile(z, [.05, .25, .5, .75, .95])
    xyz = points[valid].astype(np.float64)
    xyz = xyz[::max(1, len(xyz) // 2048)]
    centered = xyz - xyz.mean(0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    axis_widths = np.subtract(*np.quantile(xyz, [.95, .05], axis=0))
    pca_widths = np.subtract(*np.quantile(centered @ axes[:, ::-1], [.95, .05], axis=0))
    pixel_area = z * z / (fx * fy * frame.shape[0] * frame.shape[1])
    # The camera sees one side. This depth-relief integral is a feature, not a watertight volume.
    relief_ml = (pixel_area * (d95 - z).clip(0, max(d95 - d05, 0))).sum() * 1e6
    tangent_x = points[1:, 1:] - points[1:, :-1]
    tangent_y = points[1:, 1:] - points[:-1, 1:]
    neighboring = valid[1:, 1:] & valid[1:, :-1] & valid[:-1, 1:]
    surface = np.linalg.norm(np.cross(tangent_x[neighboring], tangent_y[neighboring]), axis=-1)
    # Trim discontinuities at render or segmentation borders.
    surface_area = np.minimum(surface, np.quantile(surface, .985)).sum() if surface.size else 0.
    normal = outputs['normal'][i][valid]
    normals = normal[np.isfinite(normal).all(axis=-1)]
    dispersion = 1 - np.linalg.norm(normals.mean(0)) if len(normals) else 0.
    measured = [d05, d25, d50, d75, d95, d95 - d05, d75 - d25, (d75 - d25) / d50,
                *axis_widths, *pca_widths, 1e6 * pca_widths.prod(), pixel_area.sum(), relief_ml,
                surface_area, dispersion]
    result[4:] = np.log(np.clip(measured, 1e-8, 1e8))
    return np.nan_to_num(result, posinf=0, neginf=0)


def cache_part(path, value):
    temporary = path.with_suffix('.tmp.npy')
    np.save(temporary, value, allow_pickle=False)
    temporary.replace(path)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    device = torch.device(args.device)
    data = load_index(args.prepared)
    objects = [row for row in data['objects'] if row['split'] in ('train', 'val')]
    indices = (np.asarray([row['first_view'] for row in objects])[:, None] + np.arange(VIEWS)).ravel()
    if args.limit:
        indices = indices[:args.limit]
    shape = (len(indices), len(FEATURE_NAMES))
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {'dataset': data['fingerprint'], 'source_sha256': sha256(Path(__file__)),
                'input_rgb_sha256': data['cache_sha256']['rgb.npy'], 'moge_revision': MOGE_REVISION,
                'utils3d_revision': UTILS_REVISION, 'weight_sha256': WEIGHT_HASH,
                'tokens': args.tokens, 'images': len(indices), 'features': FEATURE_NAMES,
                'inference_images_per_row': 1, 'test_images': 0}
    protocol = args.output / 'feature-protocol.json'
    if protocol.exists():
        observed = read_json(protocol)
        if observed != {**metadata, 'features': list(FEATURE_NAMES)}:
            raise ValueError('The existing feature cache uses a different protocol.')
    else:
        atomic_json(protocol, metadata)

    feature_path = args.output / 'moge-features.npy'
    if feature_path.exists():
        saved = np.load(feature_path, allow_pickle=False)
        if saved.shape != shape or not np.isfinite(saved).all():
            raise ValueError('The feature cache is incomplete or malformed.')
        print(f'Already computed {len(saved)} single-view feature rows.', flush=True)
        return
    staging_path = args.output / 'moge-features-partial.npy'
    prior = np.load(staging_path, allow_pickle=False) if staging_path.exists() else np.empty((0, shape[1]))
    if prior.ndim != 2 or prior.shape[1] != shape[1] or len(prior) > len(indices):
        raise ValueError('The partial feature array is malformed.')
    result = np.empty(shape, dtype=np.float32)
    result[:len(prior)] = prior
    rgb = np.load(args.prepared / 'rgb.npy', allow_pickle=False, mmap_mode='r')
    model = load_model(args.weights, args.dependencies, device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    last_save = len(prior)
    for i in range(len(prior), len(indices), args.batch):
        images = np.ascontiguousarray(rgb[indices[i:i + args.batch]])
        tensors = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float().div_(255)
        outputs = model.infer(tensors, num_tokens=args.tokens, apply_mask=False, use_fp16=device.type == 'cuda')
        cpu = {name: tensor.to('cpu').numpy() for name, tensor in outputs.items()}
        result[i:i + len(images)] = np.stack([measure(frame, cpu, j) for j, frame in enumerate(images)])
        end = i + len(images)
        if end == len(indices) or end - last_save >= 256 or i == 0:
            cache_part(staging_path, result[:end])
            last_save = end
            print(f'Computed {end}/{len(indices)} RGB views.', flush=True)
    cache_part(feature_path, result)
    atomic_json(args.output / 'feature-summary.json', {**metadata, 'features_sha256': sha256(feature_path),
                'valid_foreground_fraction_median': float(np.median(result[:, 0])),
                'predicted_mask_foreground_coverage_median': float(np.median(result[:, 1])),
                'cuda_peak_mb': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--dependencies', type=Path, default=DEPENDENCIES)
    parser.add_argument('--weights', type=Path, default=WEIGHT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tokens', type=int, default=400)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--limit', type=int)
    run(parser.parse_args())
