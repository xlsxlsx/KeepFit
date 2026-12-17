"""Turn a depth relief derived from one RGB and test re-rendering it for scale estimation."""

from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter
from torch.nn import functional as F

from . import metafood3d_v2_clip_rgb as clip
from . import metafood3d_v2_moge3_grid as grids
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-single-virtual-rotation-v1')
VIRTUAL_ANGLES = ((0., 0.), (-50., 0.), (50., 0.), (0., -40.), (0., 40.))


def depth_maps(data, wanted):
    path = grids.OUTPUT / 'maps.npz'
    if sha256(path) != read_json(grids.OUTPUT / 'summary.json')['archive_sha256']:
        raise ValueError('Original depth tiles changed.')
    with np.load(path, allow_pickle=False) as z:
        bank = dict(zip(z['row_ids'], z['maps'], strict=True))
    missing = np.array([i for i in wanted if i not in bank])
    extra = OUTPUT / 'aligned-extra-depth.npz'
    if extra.is_file():
        with np.load(extra, allow_pickle=False) as z:
            np.testing.assert_array_equal(missing, z['rows'])
            bank.update(zip(z['rows'], z['maps'], strict=True))
    else:
        if sha256(grids.WEIGHTS) != grids.WEIGHT_SHA256:
            raise ValueError('Depth checkpoint changed.')
        model = grids.load_dense_model(grids.WEIGHTS, grids.DEPENDENCIES, torch.device('cuda'))
        rgb = data.rgb_cache()
        for i in range(0, len(missing), 8):
            selected = missing[i:i+8]
            pics = rgb[data.view_indices.ravel()[selected]]
            images = torch.from_numpy(pics).cuda().permute(0, 3, 1, 2).float() / 255.
            result = model.infer(images, num_tokens=1225, use_fp16=True, apply_mask=False)
            maps = grids.raster(pics, result['points'].cpu().numpy(), result['normal'].cpu().numpy())
            bank.update(zip(selected, maps, strict=True))
            if i % 192 == 0:
                print('Missing depth tiles', i, '/', len(missing), flush=True)
        np.savez_compressed(extra, rows=missing, maps=np.stack([bank[i] for i in missing]))
        del model
        torch.cuda.empty_cache()
    return np.stack([bank[i] for i in wanted])


def prototype(rgb, grid):
    mask = rgb.max(-1) > 2
    coverage = grid[6].astype(np.float32)
    index = coverage > .02
    xyz = grid[:3, index].T.astype(np.float64)
    if len(xyz) < 4:
        return np.zeros((len(VIRTUAL_ANGLES), 80, 80, 3), np.uint8), -8.
    cell_rgb = (rgb * mask[..., None]).reshape(28, 8, 28, 8, 3).sum((1, 3))
    count = mask.reshape(28, 8, 28, 8).sum((1, 3)).clip(1)
    colors = (cell_rgb/count[..., None])[index]
    zlo, zhi = np.quantile(xyz[:, 2], (.05, .95))
    xyz[:, 2] = xyz[:, 2].clip(zlo, zhi)
    xyspan = np.ptp(xyz[:, :2], axis=0).max().clip(.01)
    back = zhi + .08 * xyspan
    heights = (back - xyz[:, 2]) / xyspan
    size_proxy = np.log(max(mask.mean() ** 1.5 * np.average(heights, weights=coverage[index]), 1.e-6))
    # Layer samples close the unseen side with a flat cap. Side and rear colors are approximations.
    layers = []
    color_layers = []
    for frac in (0., .25, .5, .75, 1.):
        copy = xyz.copy()
        copy[:, 2] += frac * (back - copy[:, 2])
        layers.append(copy)
        color_layers.append(colors * (1. - .35 * frac))
    cloud = np.concatenate(layers)
    color = np.concatenate(color_layers)
    cloud -= (cloud.max(0) + cloud.min(0)) / 2
    scale = 54. / np.max(np.ptp(cloud, axis=0)).clip(.01)
    values = []
    for yaw, elev in np.deg2rad(VIRTUAL_ANGLES):
        u = np.cos(yaw) * cloud[:, 0] + np.sin(yaw) * cloud[:, 2]
        z = -np.sin(yaw) * cloud[:, 0] + np.cos(yaw) * cloud[:, 2]
        v = np.cos(elev) * cloud[:, 1] - np.sin(elev) * z
        depth = np.sin(elev) * cloud[:, 1] + np.cos(elev) * z
        x, y = (np.rint(q * scale + 39.5).astype(int).clip(0, 79) for q in (u, v))
        pixel = x + 80*y
        order = np.argsort(depth, kind='stable')
        unique, pos = np.unique(pixel[order], return_index=True)
        raster = np.zeros((80*80, 3), np.uint8)
        raster[unique] = color[order[pos]].clip(0, 255).astype(np.uint8)
        # Expand the coarse point samples to visible patches at fixed resolution in all views.
        values.append(maximum_filter(raster.reshape(80, 80, 3), size=(5, 5, 1)))
    return np.stack(values), size_proxy


@torch.inference_mode()
def run():
    data = Development.load(PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with np.load(OUTPUT.parent/'portionnet-local-patch-gallery-guard-v1/training-oof.npz') as z:
        np.testing.assert_array_equal(z['ids'], data.train)
        train = (data.train[:, None] * VIEWS + z['slots']).ravel()
    rows = np.r_[train, (data.val[:, None] * VIEWS + np.arange(VIEWS)).ravel()]
    if len(np.unique(rows)) != len(rows):
        raise ValueError('Duplicate food-photo row.')
    maps = depth_maps(data, rows)
    if sha256(clip.WEIGHTS) != clip.PUBLIC_SHA:
        raise ValueError('Image encoder changed.')
    model = torch.jit.load(str(clip.WEIGHTS), map_location='cuda').eval()
    rgb = data.rgb_cache()
    features, proxy = [], []
    for i in range(0, len(rows), 12):
        photos = rgb[data.view_indices.ravel()[rows[i:i+12]]]
        rendered, size = zip(*(prototype(pic, grid) for pic, grid in zip(photos, maps[i:i+12], strict=True)), strict=True)
        array = np.stack(rendered).reshape(-1, 80, 80, 3)
        colors = torch.from_numpy(array).cuda().permute(0, 3, 1, 2).float() / 255.
        colors = F.interpolate(colors, (224, 224), mode='bilinear', align_corners=False)
        colors = (colors-colors.new_tensor((.48145466, .4578275, .40821073))[None, :, None, None]) / colors.new_tensor(
            (.26862954, .26130258, .27577711))[None, :, None, None]
        feats = model.encode_image(colors).float().cpu().numpy().reshape(len(size), len(VIRTUAL_ANGLES), -1)
        features.append(feats)
        proxy.extend(size)
        if i % 360 == 0:
            print('Single-image render features', i, '/', len(rows), flush=True)
    features = np.concatenate(features)
    path = OUTPUT / 'virtual-views.npz'
    if not np.isfinite(features).all() or not np.isfinite(proxy).all():
        raise ValueError('Incomplete virtual renders.')
    np.savez_compressed(path, rows=rows, features=features.astype(np.float16), proxy=proxy)
    atomic_json(OUTPUT / 'features.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                'feature_sha256': sha256(path), 'additional_grid_sha256': sha256(OUTPUT/'aligned-extra-depth.npz'),
                'angles': VIRTUAL_ANGLES, 'input_photos': 1, 'historical_test_views': 0, 'count': len(rows)})


if __name__ == '__main__':
    run()
