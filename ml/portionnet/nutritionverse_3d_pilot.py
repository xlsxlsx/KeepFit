"""Verify and render a small public NutritionVerse-3D weight-only training pilot."""

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import math
from pathlib import Path
import re
from zipfile import ZipFile, is_zipfile

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_mesh_raster import FACE, FOV, POSITION, SIZE, Raster, mesh_arrays, texture_member
from .metafood3d_v2_mesh_scale_data import ANGLES, spans
from .metafood3d_v2_under30 import Development


SOURCE = Path('research/portionnet/independent-volume-sources-20261122')
CATALOG = SOURCE / 'nutritionverse-files-complete.json'
METADATA = SOURCE / 'nutritionverse-3d-metadata.csv'
RAW = Path('data/raw/nutritionverse-3d-pilot')
OUTPUT = Path('data/prepared/nutritionverse-3d-pilot-v1')
SEED = 7
PILOT = {11: 'Apple', 29: 'Meatloaf', 30: 'Meatloaf', 53: 'Meatloaf', 55: 'Burger', 62: 'Lasagna'}
ALIASES = {'carrot': 'Carrot', 'chicken-breast': 'Chicken_breast', 'chicken-wing': 'Chicken_wings',
           'costco-egg': 'Egg', 'crispy-pork-rib': 'Pork_Rib', 'cucumber-piece': 'Cucumber',
           'french-fry': 'French_Fry', 'hamburger': 'Burger', 'lasagna': 'Lasagna', 'lobster': 'Lobster',
           'meatloaf': 'Meatloaf', 'red-apple': 'Apple', 'red-yellow-apple': 'Apple', 'stack-of-tofu-4pc': 'Tofu',
           'steak': 'Steak', 'steak-piece': 'Steak'}


def class_match(name):
    if re.fullmatch(r'costco-(california|cucumber|salad|shrimp)-sushi-roll-\d+', name):
        return 'Sushi'
    return ALIASES.get(name)


class CatalogAssets:
    """Verify pinned server lengths and decode plain or single-member responses."""

    def __init__(self, folder, catalog):
        self.folder = folder
        self.catalog = catalog
        self.digests = {}

    def getinfo(self, name):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name not in self.catalog:
            raise KeyError(name)
        return self.catalog[name]

    def read(self, name):
        expected = self.getinfo(name)
        path = self.folder / name
        encoded = path.read_bytes()
        source = BytesIO(encoded)
        payload = encoded
        if is_zipfile(source):
            with ZipFile(source) as container:
                objects = container.infolist()
                if len(objects) != 1 or objects[0].filename != name or objects[0].file_size != expected:
                    raise ValueError(f'Unexpected archive for {path}.')
                payload = container.read(objects[0])
        if len(payload) != expected:
            raise ValueError(f'Wrong published filesize for {path}.')
        self.digests[name] = {'download_bytes': len(encoded), 'decoded_bytes': expected,
                              'sha256': hashlib.sha256(payload).hexdigest()}
        return payload


def mesh_topology(payload):
    points = np.fromstring(b' '.join(POSITION.findall(payload)), sep=' ', dtype=np.float64).reshape(-1, 3)
    triples = np.array([[int(x.split(b'/')[0]) - 1 for x in row.split()] for row in FACE.findall(payload)])
    unique, position = np.unique(points, axis=0, return_inverse=True)
    triangles = position[triples]
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    areas = unique[triangles] - unique.mean(0)
    signed = float(np.einsum('ij,ij->i', areas[:, 0], np.cross(areas[:, 1], areas[:, 2])).sum() / 6.)
    return {'positions': len(points), 'positions_after_exact_seam_merge': len(unique), 'triangles': len(triangles),
            'distinct_boundary_edges': int((counts == 1).sum()), 'nonmanifold_edges': int((counts > 2).sum()),
            'edge_manifold_closed': bool(np.all(counts == 2)), 'signed_mesh_volume_native_cubed': signed,
            'native_bbox_extents_unverified_units': np.ptp(points, axis=0).tolist()}


def project(raster, arrays, desired):
    packed, pixels, _, _ = arrays
    raster.load(packed, pixels)
    distance = SIZE / (desired * 2 * math.tan(math.radians(FOV / 2)))
    for _ in range(4):
        images = np.stack([raster.render(distance, yaw, elev, 1.) for yaw, elev in ANGLES])
        mask = images.max(-1) > 2
        if np.any(mask.sum((1, 2)) < 48):
            raise ValueError('A rendered food has too few foreground pixels.')
        border = np.concatenate((mask[:, 0, :], mask[:, -1, :], mask[:, :, 0], mask[:, :, -1]), axis=1)
        seen = float(np.median(spans(images)))
        if not border.any() and .94 <= seen / desired <= 1.06:
            return images, distance, seen
        distance *= 1.08 if border.any() else seen / desired
    raise ValueError('Could not render stable category-calibrated foreground without clipping.')


def run(output):
    data = Development.load(PREPARED)
    with METADATA.open(encoding='utf-8', newline='') as source:
        metadata = [row for row in csv.DictReader(source) if row['id'].isdigit()]
    catalog = read_json(CATALOG)
    if len(catalog) != 633 or len(metadata) != 105 or len({row['file_name'] for row in metadata}) != 105:
        raise ValueError('NutritionVerse-3D v1 catalog or metadata count changed.')
    train_classes = Counter(data.labels[i] for i in data.classes[data.train])
    matched = [row for row in metadata if class_match(row['food_item_type']) in train_classes]
    coverage = Counter(class_match(row['food_item_type']) for row in matched)
    heavy = [{'id': int(row['id']), 'food': row['food_item_type'], 'class': class_match(row['food_item_type']),
              'mass_g': float(row['food_weight_g'])} for row in matched if float(row['food_weight_g']) >= 187.]
    source_rgb = data.rgb_cache()
    original_spans = {}
    for name in set(PILOT.values()):
        found = data.train[data.classes[data.train] == data.labels.index(name)]
        indices = data.view_indices[found].ravel()
        original_spans[name] = {'objects': len(found), 'views': len(indices),
                                'train_only_median': float(np.median(spans(source_rgb[indices])))}
    output.mkdir(parents=True, exist_ok=True)
    accepted, rejected, frames = [], [], []
    with Raster() as raster:
        renderer = raster.renderer
        for row in metadata:
            index = int(row['id'])
            if index not in PILOT:
                continue
            name = PILOT[index]
            specimen = row['file_name']
            if name != class_match(row['food_item_type']) or not re.fullmatch(r'id-[0-9]+-[a-z0-9-]+', specimen):
                raise ValueError('Invalid external pilot class or official specimen identity.')
            prefix = f'nutritionverse-3d-dataset/{specimen}/'
            files = {item['name'][len(prefix):]: item['totalBytes'] for item in catalog if item['name'].startswith(prefix)}
            packed = CatalogAssets(RAW / specimen, files)
            try:
                mesh = next(filename for filename in files if filename.endswith('.obj'))
                textile = texture_member(packed, mesh)
                if textile is None:
                    raise ValueError('Missing original albedo in the pinned catalog.')
                arrays = mesh_arrays(packed, mesh, textile)
                topology = mesh_topology(packed.read(mesh))
                desired = min(original_spans[name]['train_only_median'], 207.)
                images, distance, seen = project(raster, arrays, desired)
            except (FileNotFoundError, ValueError, StopIteration) as exc:
                rejected.append({'id': index, 'mesh_id': specimen, 'reason': str(exc)})
                print(f'Specimen {specimen} unavailable: {exc}', flush=True)
                continue
            frames.append(images)
            accepted.append({'id': index, 'mesh_id': specimen, 'class': name, 'mass_g': float(row['food_weight_g']),
                             'target_span_pixels': desired, 'rendered_span_pixels': seen,
                             'camera_distance_normalized': distance, 'topology': topology, 'files': packed.digests,
                             'rgb_sha256': hashlib.sha256(images.tobytes()).hexdigest()})
            print(f'Rendered {specimen} {name} with {len(images)} single RGB views; target {desired:.0f}, got {seen:.0f} px.', flush=True)
    if not accepted:
        raise ValueError('No NutritionVerse pilot specimens rendered successfully.')
    bundle = output / 'renders.npz'
    np.savez(bundle, rgb=np.stack(frames), mass_g=np.array([row['mass_g'] for row in accepted], np.float32),
             classes=np.array([row['class'] for row in accepted]), ids=np.array([row['mesh_id'] for row in accepted]))
    manifest = {'dataset': data.fingerprint, 'seed': SEED, 'source': 'https://www.kaggle.com/datasets/amytai/nutritionverse-3d',
                'dataset_version': 1, 'license': 'CC BY-NC-SA 4.0', 'paper': 'https://arxiv.org/abs/2304.05619',
                'research_only': True, 'training_auxiliary_only': True, 'historical_test_evaluations': 0,
                'source_sha256': sha256(Path(__file__)), 'catalog_sha256': sha256(CATALOG),
                'metadata_sha256': sha256(METADATA), 'render_bundle_sha256': sha256(bundle),
                'renderer': renderer, 'camera_fov_deg': FOV, 'angles_yaw_elevation': ANGLES,
                'canonical_projection': 'Center by native bbox and divide by longest dimension. Original axes retained. '
                    'Fit camera to median apparent foreground extent of MetaFood training category, capped at 207 px. '
                    'No specimen weight affects image scale.',
                'geometry_coordinates': 'Native photogrammetry units unverified; no metric volume targets used.',
                'train_scale_anchors': original_spans, 'original_training_scope': len(data.train),
                'external_objects_total': len(metadata), 'external_exact_or_conservative_alias_matches': len(matched),
                'matched_class_counts': coverage, 'large_matched_external_objects': heavy,
                'accepted_count': len(accepted), 'accepted_heavy_count': sum(row['mass_g'] >= 187. for row in accepted),
                'accepted': accepted, 'rejected': rejected}
    atomic_json(output / 'manifest.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
