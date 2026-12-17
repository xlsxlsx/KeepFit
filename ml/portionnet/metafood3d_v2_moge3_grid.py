"""Cache spatial point maps from the same single RGBs used by quantity experiments."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_moge3_dense_features import WEIGHTS, WEIGHT_SHA256, load_dense_model
from .metafood3d_v2_moge_features import DEPENDENCIES
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-moge3-grid-v1')
SEED = 7
TRAIN_VIEWS = 5
SIDE = 28
CHANNELS = ('x_centered', 'y_centered', 'z_centered', 'normal_x', 'normal_y', 'normal_z', 'coverage')


def frame_indices(data):
    rng = np.random.default_rng(SEED)
    selected = np.stack([np.sort(rng.choice(VIEWS, TRAIN_VIEWS, replace=False)) for _ in data.train])
    train = data.train[:, None] * VIEWS + selected
    val = data.val[:, None] * VIEWS + np.arange(VIEWS)
    return np.sort(np.concatenate((train.ravel(), val.ravel())))


def raster(images, points, normals):
    valid = (np.max(images, axis=-1) > 2) & np.isfinite(points).all(-1) & (points[..., 2] > 0)
    normals = np.nan_to_num(normals, nan=0., posinf=0., neginf=0.)
    position = np.where(valid[..., None], points, 0.)
    count = valid.sum((1, 2)).clip(1)[:, None]
    centroid = position.sum((1, 2)) / count
    centered = np.where(valid[..., None], position - centroid[:, None, None], 0.)
    planar = np.sqrt(np.square(centered[..., :2]).sum((1, 2, 3)) / count[:, 0]).clip(.002)
    xyz = (centered / planar[:, None, None, None]).clip(-6., 6.)
    geometry = np.concatenate((xyz, normals), axis=-1) * valid[..., None]
    shape = (len(images), SIDE, 8, SIDE, 8)
    voxels = geometry.reshape(*shape, 6).sum((2, 4))
    coverage = valid.reshape(shape).sum((2, 4))
    averages = voxels / coverage[..., None].clip(1)
    entry = np.concatenate((averages, coverage[..., None] / 64.), axis=-1)
    return entry.transpose(0, 3, 1, 2).astype(np.float16)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    if sha256(WEIGHTS) != WEIGHT_SHA256:
        raise ValueError('Official MoGe-3 checkpoint changed.')
    data = Development.load(PREPARED)
    ids = frame_indices(data)
    if (len(ids) != len(data.train) * TRAIN_VIEWS + len(data.val) * VIEWS or len(ids) != len(np.unique(ids))
            or not np.all(np.isin(ids // VIEWS, np.r_[data.train, data.val]))):
        raise ValueError('Grid extraction row selection does not match the original RGB scope.')
    manifest = read_json(data.root / 'dataset.json')
    image_ids = data.view_indices.ravel()[ids]
    shape = (len(ids), 7, SIDE, SIDE)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    protocol = {'dataset': data.fingerprint, 'seed': SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
                'train_views_per_object': TRAIN_VIEWS, 'dev_views_per_object': VIEWS, 'refine_steps': 0, 'num_tokens': 1225,
                'image_cache_sha256': manifest['cache_sha256']['rgb.npy'], 'model_sha256': WEIGHT_SHA256,
                'channels': list(CHANNELS), 'shape': list(shape), 'source_sha256': sha256(Path(__file__))}
    lock = root / 'protocol.json'
    if lock.exists() and read_json(lock) != protocol:
        raise ValueError('An incomplete grid cache uses a different source or scope.')
    atomic_json(lock, protocol)
    output, summary = root / 'maps.npz', root / 'summary.json'
    if output.exists() and summary.exists() and read_json(summary)['archive_sha256'] == sha256(output):
        print(f'Verified {len(ids)} cached single-image maps.', flush=True)
        return
    partial = root / 'maps-partial.npy'
    progress = root / 'progress.json'
    before = read_json(progress)['rows'] if progress.exists() else 0
    if before > len(ids) or (before and not partial.exists()):
        raise ValueError('Incomplete grid cache progress is invalid.')
    stage = np.lib.format.open_memmap(partial, mode='r+' if partial.exists() else 'w+', dtype=np.float16, shape=shape)
    if stage.shape != shape or stage.dtype != np.float16:
        raise ValueError('Partial map cache has changed shape.')
    cache = data.rgb_cache()
    model = load_dense_model(WEIGHTS, DEPENDENCIES, torch.device('cuda'))
    for start in range(before, len(ids), args.batch):
        stop = min(start + args.batch, len(ids))
        frames = np.array(cache[image_ids[start:stop]], copy=True)
        rgb = torch.from_numpy(frames).to('cuda').permute(0, 3, 1, 2).float().div_(255.)
        predicted = model.infer(rgb, num_tokens=1225, use_fp16=True, apply_mask=False)
        stage[start:stop] = raster(frames, predicted['points'].cpu().numpy(), predicted['normal'].cpu().numpy())
        if stop == len(ids) or stop - before >= 192:
            stage.flush()
            atomic_json(progress, {'rows': stop})
            before = stop
            print(f'MoGe-3 visible geometry grids {stop}/{len(ids)} RGB views.', flush=True)
    if not np.isfinite(stage).all() or np.any(stage[:, 6].sum((1, 2)) <= 0):
        raise ValueError('At least one per-image geometry map is invalid.')
    temporary = output.with_suffix('.tmp.npz')
    np.savez(temporary, row_ids=ids, maps=stage)
    temporary.replace(output)
    atomic_json(summary, {**protocol, 'archive_sha256': sha256(output), 'protocol_sha256': sha256(lock), 'rows': len(ids)})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, default=OUTPUT)
    cli.add_argument('--batch', type=int, default=12)
    run(cli.parse_args())
