"""Prepare the object-disjoint MetaFood3D v2 split and cache the decoded views."""

import argparse
import hashlib
import io
import math
import random
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from plyfile import PlyData

from .common import atomic_json, fingerprint, read_json, sha256
from .geometry import separate_shape_scale
from .metafood3d_v2_smoke import index_archive, read_render

SPLIT_SEED = 42
IMAGE_SIZE = 224
ARCHIVE = Path('data/raw/archive.zip')
PREPARED = Path('data/prepared/metafood3d-v2-reproduction-v1')


def holdout(groups, ratio, rng):
    """Allocate a proportional holdout while reserving a training object per class."""
    names = sorted(groups)
    rng.shuffle(names)
    quotas = {name: len(groups[name]) * ratio for name in names}
    counts = {name: math.floor(quotas[name]) for name in names}
    remaining = round(sum(map(len, groups.values())) * ratio) - sum(counts.values())
    for name in sorted(names, key=lambda name: quotas[name] - counts[name], reverse=True):
        if remaining and counts[name] < len(groups[name]) - 1:
            counts[name] += 1
            remaining -= 1
    if remaining:
        raise ValueError('The group count is too small for the requested holdout.')
    return {row['object_id'] for name in names for row in groups[name][:counts[name]]}


def assign_objects(objects):
    by_class = defaultdict(list)
    for row in objects:
        by_class[row['class_name']].append(row)
    rng = random.Random(SPLIT_SEED)
    for group in by_class.values():
        rng.shuffle(group)
    test = holdout(by_class, 0.2, rng)
    development = {name: [row for row in group if row['object_id'] not in test] for name, group in by_class.items()}
    validation = holdout(development, 0.1, rng)
    for row in objects:
        identity = row['object_id']
        row['split'] = 'test' if identity in test else 'val' if identity in validation else 'train'


def decode_object(archive, row):
    vertices = PlyData.read(io.BytesIO(archive.read(row['cloud_member'])))['vertex']
    if vertices.count != 1024:
        raise ValueError(f"Expected 1024 vertices for {row['object_id']}")
    xyz = np.column_stack([vertices[axis] for axis in 'xyz'])
    normalized, scale, _ = separate_shape_scale(xyz)
    images = []
    for view in row['views']:
        rgb = ImageOps.exif_transpose(read_render(archive, view)).convert('RGB')
        resized = ImageOps.pad(rgb, (IMAGE_SIZE, IMAGE_SIZE), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
        images.append(np.asarray(resized))
    return np.stack(images), normalized, scale[1:]


def write_cache(archive, objects, stage, workers):
    view_count = sum(len(row['views']) for row in objects)
    shape = (view_count, IMAGE_SIZE, IMAGE_SIZE, 3)
    pixels = np.lib.format.open_memmap(stage / 'rgb.npy', mode='w+', dtype=np.uint8, shape=shape)
    decoded_by, clouds_by, clouds, extents = {}, {}, [], []
    next_image = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(objects), workers * 4):
                batch = objects[start:start + workers * 4]
                for row, decoded in zip(batch, pool.map(lambda item: decode_object(archive, item), batch), strict=True):
                    images, cloud, bounds = decoded
                    identity = row['object_id']
                    group = row['split'], identity
                    for image in images:
                        digest = hashlib.sha256(image).digest()
                        previous = decoded_by.setdefault(digest, group)
                        if previous[0] != group[0]:
                            raise ValueError(f'Identical prepared RGB across splits: {previous} and {group}')
                    point_digest = hashlib.sha256(cloud).digest()
                    previous = clouds_by.setdefault(point_digest, group)
                    if previous[0] != group[0]:
                        raise ValueError(f'Identical prepared point clouds across splits: {previous} and {group}')
                    row['first_view'] = next_image
                    row['point_crc32'] = f"{archive.getinfo(row['cloud_member']).CRC:08x}"
                    row['view_crc32'] = [f'{archive.getinfo(view).CRC:08x}' for view in row['views']]
                    pixels[next_image:next_image + len(images)] = images
                    next_image += len(images)
                    clouds.append(cloud)
                    extents.append(bounds)
                if len(clouds) % 128 == 0 or len(clouds) == len(objects):
                    print(f'Prepared {len(clouds)}/{len(objects)} objects ({next_image} views).', flush=True)
        pixels.flush()
    finally:
        del pixels
    np.savez(stage / 'geometry.npz', points=np.stack(clouds), extents=np.stack(extents))
    return {'view_count': view_count, 'distinct_decoded_views': len(decoded_by), 'distinct_clouds': len(clouds_by)}


def prepare(archive_path, output, workers):
    archive_path, output = archive_path.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    archive_stat = archive_path.stat()
    with ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(prefix='metafood3d-v2-', dir=output.parent) as temp:
        stage = Path(temp) / 'prepared'
        stage.mkdir()
        objects, audit = index_archive(archive)
        objects.sort(key=lambda row: row['object_id'])
        assign_objects(objects)
        labels = sorted({row['class_name'] for row in objects})
        counts = dict(Counter(row['split'] for row in objects))
        view_counts = {split: sum(len(row['views']) for row in objects if row['split'] == split) for split in counts}
        print(f'Preparing {len(objects)} objects, {len(labels)} classes; object splits {counts}.', flush=True)
        audit.update(write_cache(archive, objects, stage, workers))
        if archive_path.stat().st_mtime_ns != archive_stat.st_mtime_ns:
            raise RuntimeError('ZIP changed during preparation.')
        data = {'archive': str(archive_path), 'archive_size': archive_stat.st_size,
                'archive_mtime_ns': archive_stat.st_mtime_ns, 'audit': audit, 'split_seed': SPLIT_SEED,
                'split_policy': '20% test, 10% validation within remaining development objects; stratified by class',
                'objects_per_split': counts, 'views_per_split': view_counts, 'labels': labels, 'objects': objects,
                'cache_sha256': {name: sha256(stage / name) for name in ('rgb.npy', 'geometry.npz')}}
        data['fingerprint'] = fingerprint(data)
        atomic_json(stage / 'dataset.json', data)
        stage.rename(output)
    print(f'Prepared dataset: {output}', flush=True)


def load_index(root):
    data = read_json(root / 'dataset.json')
    if fingerprint({key: value for key, value in data.items() if key != 'fingerprint'}) != data['fingerprint']:
        raise ValueError('Prepared dataset manifest fingerprint mismatch.')
    for name, digest in data['cache_sha256'].items():
        if sha256(root / name) != digest:
            raise ValueError(f'Prepared tensor checksum mismatch: {name}')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--output', type=Path, default=PREPARED)
    parser.add_argument('--workers', type=int, default=8)
    options = parser.parse_args()
    if options.workers < 1:
        parser.error('--workers must be positive')
    prepare(options.archive, options.output, options.workers)
