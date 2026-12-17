"""Render one larger scale of the already reviewed training meshes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

from . import metafood3d_v2_mesh_raster as rendering
from . import metafood3d_v2_mesh_scale_data as original
from . import metafood3d_v2_moge3_mesh_pairs as paired
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development


OUTPUT = Path('research/portionnet/metafood3d-v2-mesh-wide-render-v1')
RENDERS = Path('data/prepared/metafood3d-v2-mesh-wide-render-v1')
SCALE = 1.32
MIN_GROWTH = 1.05


def prior_sources(data):
    items, manifest, provenance = paired.checked_items(data)
    reviewed = read_json(paired.STUDY / 'mesh-review.json')
    rows = [row for row in manifest['accepted'] if row['object_id'] not in reviewed['exclusions']]
    if (len(rows) != 138 or len(items) != len(rows) or manifest['fov_deg'] != rendering.FOV
            or manifest['linear_scales'] != list(original.SCALES)
            or manifest['angles'] != [list(angle) for angle in original.ANGLES]
            or manifest['raster_source_sha256'] != sha256(Path(rendering.__file__))):
        raise ValueError('Expected the original 138 reviewed meshes and the original raster camera.')
    sources = []
    for (local, path, digest), row in zip(items, rows, strict=True):
        if data.objects[local]['object_id'] != row['object_id'] or digest != row['render_sha256']:
            raise ValueError('Prior render order or specimen identity changed.')
        sources.append((local, path, row))
    return sources, manifest, provenance


def source_mesh(archive, source):
    _, _, row = source
    mesh, texture = row['mesh'], row['texture']
    mtl = PurePosixPath(mesh).with_suffix('.mtl').as_posix()
    material_crc = f'{archive.getinfo(mtl).CRC:08x}'
    if (f'{archive.getinfo(mesh).CRC:08x}' != row['mesh_crc32']
            or f'{archive.getinfo(texture).CRC:08x}' != row['texture_crc32']
            or rendering.texture_member(archive, mesh) != texture):
        raise ValueError(f'Mesh or material identity changed for {row["object_id"]}.')
    corners, pixels, extents, triangles = rendering.mesh_arrays(archive, mesh, texture)
    if (triangles != row['triangles'] or not np.array_equal(extents, row['original_obj_extents'])
            or not np.isfinite(corners).all()):
        raise ValueError(f'Mesh geometry changed for {row["object_id"]}.')
    return corners, pixels, mtl, material_crc


def render_size(raster, row):
    distance = row['camera_distance_in_source_lengths']
    if not np.isfinite(distance) or distance <= 0.:
        raise ValueError('Invalid prior camera distance.')
    images, clipped = [], []
    for i, (yaw, elevation) in enumerate(original.ANGLES):
        images.append(raster.render(distance, yaw, elevation, SCALE))
        canvas = raster.canvas
        if any(np.any(edge > 2) for edge in (canvas[:1], canvas[-1:], canvas[:, :1], canvas[:, -1:])):
            clipped.append(i)
    rgb = np.stack(images)
    counts = (rgb.max(axis=-1) > 2).sum(axis=(1, 2))
    growth = counts / np.asarray(row['area_pixels'][-1])
    detail = {'clipped_angle_indices': clipped, 'area_pixels': counts.tolist(), 'area_growth_vs_1p18': growth.tolist()}
    if clipped:
        return None, {**detail, 'rejection': 'native raster foreground touched the image boundary'}
    if np.any(counts < 48) or np.any(growth < MIN_GROWTH):
        return None, {**detail, 'rejection': 'insufficient foreground or non-monotone scale sweep'}
    return rgb, detail


def run(args):
    data = Development.load(PREPARED)
    sources, prior, provenance = prior_sources(data)
    index = read_json(PREPARED / 'dataset.json')
    archive_path = original.verify_archive(index)
    args.output.mkdir(parents=True, exist_ok=False)
    args.renders.mkdir(parents=True, exist_ok=False)
    protocol = {'dataset': data.fingerprint, 'seed': 7, 'training_only': True, 'test_evaluations': 0,
                'development_evaluations': 0, 'source_sha256': sha256(Path(__file__)),
                'raster_source_sha256': prior['raster_source_sha256'], 'archive_size': index['archive_size'],
                'archive_mtime_ns': index['archive_mtime_ns'], 'attempted_object_indices': [int(s[0]) for s in sources],
                'renderer': prior['renderer'], 'fov_deg': prior['fov_deg'], 'angles': prior['angles'],
                'baseline_scales_reused': [.82, 1.], 'added_scale': SCALE, 'min_area_growth_vs_1p18': MIN_GROWTH,
                'clipping_policy': 'reject entire specimen if any angle touches the native raster boundary', **provenance}
    spec = args.output / 'protocol.json'
    atomic_json(spec, protocol)
    accepted, rejected = [], []
    with ZipFile(archive_path) as archive, rendering.Raster() as raster, ThreadPoolExecutor(max_workers=args.workers) as pool:
        if raster.renderer != prior['renderer']:
            raise ValueError(f'Original renderer is {prior["renderer"]}, current renderer is {raster.renderer}.')
        prepared = pool.map(lambda s: source_mesh(archive, s), sources, buffersize=args.workers)
        for n, ((local, _, row), (corners, pixels, mtl, crc)) in enumerate(zip(sources, prepared, strict=True), 1):
            raster.load(corners, pixels)
            rgb, details = render_size(raster, row)
            identity = {k: row[k] for k in ('object_id', 'mesh', 'texture', 'mesh_crc32', 'texture_crc32',
                                          'camera_distance_in_source_lengths', 'original_obj_extents', 'triangles')}
            record = {'local_index': local, 'global_index': row['index'], **identity, 'material': mtl,
                      'material_crc32': crc, 'prior_render_sha256': row['render_sha256'], **details}
            if rgb is None:
                rejected.append(record)
            else:
                file = args.renders / row['file']
                temporary = file.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, rgb=rgb)
                temporary.replace(file)
                accepted.append({**record, 'file': file.name, 'render_sha256': sha256(file)})
            if n % 12 == 0 or n == len(sources):
                print(f'Fixed-camera 1.32× renders {n}/{len(sources)}; {len(accepted)} accepted.', flush=True)
    if not accepted:
        raise ValueError('No specimen passed the original camera at the larger size.')
    atomic_json(args.output / 'render-manifest.json', {**protocol, 'protocol_sha256': sha256(spec),
                'accepted': accepted, 'rejected': rejected, 'rendered_rgb_count': len(accepted) * len(original.ANGLES)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--renders', type=Path, default=RENDERS)
    p.add_argument('--workers', type=int, default=4)
    run(p.parse_args())
