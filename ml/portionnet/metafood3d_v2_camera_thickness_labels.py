"""Export RGB-aligned front/back spans from the existing, signed mesh renderer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import metafood3d_v2_mesh_raster as renderer
from . import metafood3d_v2_mesh_scale_data as source
from . import metafood3d_v2_mesh_wide_render as wide
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/portionnet-camera-thickness-map-v1')
GRID = 16
NEAR = .05
FAR = 80.


class ThicknessRaster(renderer.Raster):
    def setup(self, gl, enum, ptr, integer):
        super().setup(gl, enum, ptr, integer)
        self.clear_depth = renderer.bind(gl, 'glClearDepth', None, ct.c_double)
        self.depth_func = renderer.bind(gl, 'glDepthFunc', None, enum)
        shape = (renderer.RASTER_SIZE, renderer.RASTER_SIZE)
        self.front = np.empty(shape, np.float32)
        self.back = np.empty(shape, np.float32)

    def pair(self, distance, yaw, elevation, scale):
        self.clear_depth(1.)
        self.depth_func(0x0201)  # GL_LESS to select the closest triangle.
        photo = self.render(distance, yaw, elevation, scale)
        self.read(0, 0, renderer.RASTER_SIZE, renderer.RASTER_SIZE, 0x1902, 0x1406, self.front.ctypes.data)
        self.clear_depth(0.)
        self.depth_func(0x0204)  # GL_GREATER to select the farthest triangle.
        self.clear(0x0100)
        self.draw(0x0004, 0, self.count)
        self.read(0, 0, renderer.RASTER_SIZE, renderer.RASTER_SIZE, 0x1902, 0x1406, self.back.ctypes.data)
        if code := self.error():
            raise RuntimeError(f'OpenGL span readback failed with {code:#x}.')
        return photo, self.front[::-1], self.back[::-1]


def axial_depth(buffer):
    return (FAR * NEAR) / (FAR - (FAR - NEAR) * buffer.astype(np.float64))


def cells(pixels):
    width = renderer.RASTER_SIZE // GRID
    return pixels.reshape(GRID, width, GRID, width).sum((1, 3))


def topology(corners):
    _, vertex = np.unique(corners[:, :3], axis=0, return_inverse=True)
    faces = vertex.reshape(-1, 3)
    edges = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    _, pair, count = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    sign = np.sign(edges[:, 1] - edges[:, 0])
    return bool((count == 2).all() and (np.bincount(pair, weights=sign) == 0.).all() and (sign != 0).all())


def match_object(raster, record, corners, texture, prior):
    raster.load(corners, texture)
    distance = record['camera_distance_in_source_lengths']
    focal = renderer.RASTER_SIZE / (2 * math.tan(math.radians(renderer.FOV / 2)))
    shape = (len(source.SCALES), len(source.ANGLES), GRID, GRID)
    results = {name: np.zeros(shape, np.float32) for name in ('coverage', 'span', 'envelope_cell')}
    exact, overlap = [], []
    for i, scale in enumerate(source.SCALES):
        for j, (yaw, elevation) in enumerate(source.ANGLES):
            replay, raw_front, raw_back = raster.pair(distance, yaw, elevation, scale)
            expected = prior[i, j]
            replay_mask, expected_mask = (x.max(-1) > 2 for x in (replay, expected))
            exact.append(np.array_equal(replay, expected))
            overlap.append(float((replay_mask & expected_mask).sum() / (replay_mask | expected_mask).sum()))
            active = raw_front < 1.
            np.testing.assert_array_equal(active, raw_back > 0.)
            front, back = axial_depth(raw_front), axial_depth(raw_back)
            if not active.any() or np.any(back[active] < front[active] - 1.e-7):
                raise ValueError('Invalid nearest/farthest depth pair.')
            hit = cells(active)
            results['span'][i, j] = cells(np.where(active, (back - front).clip(0.), 0.)) / hit.clip(1.)
            results['envelope_cell'][i, j] = cells(np.where(active, (back ** 3 - front ** 3).clip(0.), 0.)) / (3. * focal ** 2)
            results['coverage'][i, j] = hit / (renderer.RASTER_SIZE / GRID) ** 2
    results['span_native'] = results['span'] * max(record['original_obj_extents'])
    results['closed'] = topology(corners)
    return results, exact, overlap


def generate(limit):
    data = Development.load(PREPARED)
    sources, manifest, evidence = wide.prior_sources(data)
    if limit:
        sources = sources[:limit]
    output = OUTPUT if not limit else OUTPUT / f'smoke-{limit}'
    output.mkdir(parents=True, exist_ok=True)
    path = data.root / 'dataset.json'
    filename = source.verify_archive(read_json(path))
    checkpoints = output / 'target-staging.npz'
    ids = np.asarray([idx for idx, _, _ in sources])
    spec = {'dataset': data.fingerprint, 'raster_sha256': manifest['raster_source_sha256'],
            'source_sha256': sha256(__file__), 'renderer': manifest['renderer'], 'grid': GRID,
            'objects': ids.tolist(), 'scales': list(source.SCALES), 'angles_deg': [list(i) for i in source.ANGLES],
            'projection': {'near': NEAR, 'far': FAR, 'fov': renderer.FOV, 'finest_grid': renderer.RASTER_SIZE},
            'images_per_prediction': 1, 'original_development_images_consumed': 0, 'historical_test_evaluations': 0, **evidence}
    protocol = output / 'labels-protocol.json'
    if protocol.exists() and read_json(protocol) != spec:
        raise ValueError('A different thickness-label experiment occupies this directory.')
    atomic_json(protocol, spec)
    end = output / 'targets.npz'
    if end.exists():
        if read_json(output / 'labels-results.json')['targets_sha256'] != sha256(end):
            raise ValueError('The finalized label archive changed.')
        return
    fields = ('coverage', 'span', 'span_native', 'envelope_cell', 'closed', 'rgb_exact', 'rgb_mask_iou')
    rows = {name: [] for name in fields}
    if checkpoints.exists():
        with np.load(checkpoints, allow_pickle=False) as saved:
            for name in fields:
                rows[name].extend(saved[name])
    offset = len(rows['closed'])
    with ZipFile(filename) as archive, ThicknessRaster() as raster, ThreadPoolExecutor(max_workers=3) as pool:
        for i, (item, mesh) in enumerate(zip(sources[offset:], pool.map(lambda x: wide.source_mesh(archive, x),
                                                                        sources[offset:], buffersize=3), strict=True), offset + 1):
            _, rgb_path, record = item
            with np.load(rgb_path, allow_pickle=False) as archive_rgb:
                rgb = archive_rgb['rgb']
            calculated, exact, overlap = match_object(raster, record, mesh[0], mesh[1], rgb)
            if min(overlap) < .995:
                raise ValueError(f'Per-ray labels are misaligned with the signed RGBs for {record["object_id"]}.')
            for name, value in {**calculated, 'rgb_exact': np.asarray(exact), 'rgb_mask_iou': np.asarray(overlap)}.items():
                rows[name].append(value)
            if i % 8 == 0 or i == len(sources):
                staging = checkpoints.with_suffix('.tmp.npz')
                np.savez_compressed(staging, **{name: np.asarray(value) for name, value in rows.items()})
                staging.replace(checkpoints)
                print(f'Aligned depth labels for {i}/{len(sources)} objects.', flush=True)
    stage = end.with_suffix('.tmp.npz')
    np.savez_compressed(stage, ids=ids, scales=source.SCALES, angles=source.ANGLES,
                        **{name: np.asarray(value) for name, value in rows.items()})
    stage.replace(end)
    proof = {'targets_sha256': sha256(end), 'labels_protocol_sha256': sha256(protocol), 'objects': len(ids),
             'rgb_views_identical': int(np.sum(rows['rgb_exact'])), 'rgb_views': int(np.size(rows['rgb_exact'])),
             'min_replayed_rgb_mask_iou': float(np.min(rows['rgb_mask_iou'])), 'closed_consistent_edge_meshes': int(np.sum(rows['closed']))}
    atomic_json(output / 'labels-results.json', proof)
    checkpoints.unlink(missing_ok=True)
    print(proof, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', type=int)
    generate(parser.parse_args().smoke)
