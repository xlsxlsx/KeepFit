"""Validate an explicit object-level index and prepare metric-scale point clouds.

An explicit index is required because raw archive layouts and object IDs must be
checked against the downloaded dataset before any naming convention is assumed.
"""
import argparse
import csv
import hashlib
import math
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .common import atomic_json, fingerprint, sha256

REQUIRED = {'sample_id', 'object_id', 'class_name', 'rgb_path', 'pointcloud_path',
            'geometry_unit', 'volume_ml', 'energy_kcal', 'label_source'}
UNITS = {'m': 1.0, 'cm': 0.01, 'mm': 0.001}


def source_path(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing file or path outside data root: {value}')
    return path


def read_points(path):
    if path.suffix.lower() == '.npy':
        points = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == '.ply':
        from plyfile import PlyData
        vertices = PlyData.read(str(path))['vertex']
        points = np.column_stack([vertices[axis] for axis in ('x', 'y', 'z')])
    else:
        raise ValueError('Point clouds must be .ply or numeric .npy files.')
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 64:
        raise ValueError(f'Expected at least 64 XYZ points: {path}')
    if not np.isfinite(points).all():
        raise ValueError(f'Non-finite point coordinates: {path}')
    extent = np.ptp(points, axis=0)
    if np.any(extent <= 0):
        raise ValueError(f'Degenerate 3D object: {path}')
    return points


def assign_splits(rows, seed, provided=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row['group_id']].append(row)
    if provided:
        for group, members in groups.items():
            values = {member['split'] for member in members}
            if len(values) != 1 or not values <= {'train', 'val', 'test'}:
                raise ValueError(f'Invalid or leaking provided split: {group}')
        return
    by_class = defaultdict(list)
    for group, members in sorted(groups.items()):
        by_class[members[0]['class_name']].append(group)
    rng = random.Random(seed)
    for objects in by_class.values():
        rng.shuffle(objects)
        count = len(objects)
        # Rare classes stay in training when independent evaluation is impossible.
        test_count = max(1, round(count * 0.15)) if count >= 3 else 0
        val_count = max(1, round(count * 0.15)) if count >= 3 else 0
        for index, group in enumerate(objects):
            split = 'test' if index < test_count else 'val' if index < test_count + val_count else 'train'
            for row in groups[group]:
                row['split'] = split


def prepare(root, index, output, seed=42, provided=False, purpose='research'):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Output already exists. Use a new data version.')
    with Path(index).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED <= set(reader.fieldnames or []):
            raise ValueError(f'Index requires columns: {sorted(REQUIRED)}')
        records = list(reader)
    if not records:
        raise ValueError('Empty data index.')
    rows, ids, objects, seen_images = [], set(), {}, {}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + '.pending-', dir=output.parent))
    try:
        (stage / 'points').mkdir()
        for record in records:
            sample = record['sample_id'].strip()
            object_id = record['object_id'].strip()
            name = record['class_name'].strip()
            if not sample or sample in ids or not object_id or not name or not record['label_source'].strip():
                raise ValueError(f'Duplicate sample or missing identity/provenance: {sample}')
            ids.add(sample)
            volume, energy = float(record['volume_ml']), float(record['energy_kcal'])
            if not math.isfinite(volume + energy) or volume <= 0 or energy < 0:
                raise ValueError(f'Invalid physical labels: {sample}')
            if record['geometry_unit'] not in UNITS:
                raise ValueError(f'Explicit m/cm/mm point-cloud unit required: {sample}')
            rgb = source_path(root, record['rgb_path'])
            cloud = source_path(root, record['pointcloud_path'])
            with Image.open(rgb) as image:
                image.verify()
            image_hash, point_hash = sha256(rgb), sha256(cloud)
            group = record.get('group_id', '').strip() or object_id
            previous = seen_images.get(image_hash)
            if previous is not None and previous != group:
                raise ValueError(f'Identical image spans groups {previous} and {group}; audit identity first.')
            seen_images[image_hash] = group
            signature = (name, volume, energy, group, point_hash, record['geometry_unit'])
            if object_id in objects and objects[object_id] != signature:
                raise ValueError(f'Inconsistent object labels, geometry or group: {object_id}')
            objects[object_id] = signature
            points = read_points(cloud) * UNITS[record['geometry_unit']]
            scale = np.ptp(points, axis=0)
            centered = points - points.mean(axis=0)
            radius = float(np.linalg.norm(centered, axis=1).max())
            normalized = (centered / radius).astype(np.float32)
            key = hashlib.sha256((point_hash + record['geometry_unit']).encode()).hexdigest()
            point_relative = f'points/{key}.npy'
            if not (stage / point_relative).exists():
                np.save(stage / point_relative, normalized, allow_pickle=False)
            rows.append({
                'sample_id': sample, 'object_id': object_id, 'group_id': group,
                'class_name': name, 'rgb_path': str(rgb), 'rgb_sha256': image_hash,
                'pointcloud_path': point_relative, 'source_pointcloud_sha256': point_hash,
                'pointcloud_sha256': sha256(stage / point_relative),
                'scale_xyz_m': scale.tolist(), 'radius_m': radius,
                'volume_ml': volume, 'energy_kcal': energy,
                'label_source': record['label_source'], 'split': record.get('split', '').strip(),
            })
        group_labels = defaultdict(set)
        for row in rows:
            group_labels[row['group_id']].add(row['class_name'])
        if any(len(names) != 1 for names in group_labels.values()):
            raise ValueError('A group has inconsistent class labels.')
        assign_splits(rows, seed, provided)
        labels = sorted({row['class_name'] for row in rows})
        for row in rows:
            row['label'] = labels.index(row['class_name'])
        counts = Counter(row['split'] for row in rows)
        if set(counts) != {'train', 'val', 'test'}:
            raise ValueError('Training data needs independent train/val/test groups.')
        rows.sort(key=lambda row: row['sample_id'])
        dataset = {'schema_version': 1, 'purpose': purpose, 'labels': labels, 'rows': rows,
                   'split_seed': seed, 'split_protocol': 'provided' if provided else 'object-70-15-15'}
        dataset['fingerprint'] = fingerprint(dataset)
        atomic_json(stage / 'dataset.json', dataset)
        audit = {'samples': dict(counts), 'objects': len(objects), 'groups': len(group_labels),
                 'data_fingerprint': dataset['fingerprint'], 'purpose': purpose,
                 'classes': {name: dict(Counter(row['split'] for row in rows if row['class_name'] == name)) for name in labels}}
        atomic_json(stage / 'audit.json', audit)
        with (stage / 'samples.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(output)
        return audit
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--provided-splits', action='store_true')
    args = parser.parse_args()
    print(prepare(args.raw, args.index, args.output, args.split_seed, args.provided_splits))


if __name__ == '__main__':
    main()
