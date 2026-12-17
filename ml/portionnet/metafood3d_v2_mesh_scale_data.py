"""Lock a large-specimen holdout and generate training-only textured mesh variants."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import math
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_mesh_raster import FOV, SIZE, Raster, mesh_arrays, texture_member
from .metafood3d_v2_smoke import XLSX_NS
from .metafood3d_v2_under30 import SCREEN_SEED, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-mesh-scale-v1')
RENDERED = Path('data/prepared/metafood3d-v2-mesh-scale-v1')
REGIONS = Path('research/portionnet/metafood3d-v2-edible-geometry-v1')
SCALES = (.82, 1., 1.18)
ANGLES = tuple((yaw, elev) for elev in (14, 49) for yaw in (17, 107, 197, 287))
LARGE_G = 187.
VESSEL_LIMIT = .5
MAX_PER_CLASS = 4
MAX_SOURCES = 144
# These scans can plausibly consist entirely of a solid food. The image-level
# vessel screen and the contact-sheet inspection provide a second and third check.
SOLIDS = frozenset((
    'Apple', 'Asparagus', 'Avocado', 'Bagel', 'Baked_Potato', 'Banana', 'Bell Pepper',
    'Biscuits', 'Breaded_Fish', 'Broccoli', 'Brownies', 'Burger', 'Burrito', 'Cabbage',
    'Carrot', 'Cauliflower', 'Cereal bars', 'Chicken_Nugget', 'Chicken_breast', 'Chicken_tender',
    'Chocolate', 'Cinnamon_Roll', 'Cookies', 'Corn_Stick', 'Corn dog', 'Crab cake',
    'Croissant', 'Cucumber', 'Doughnut', 'Falafel', 'French_toast', 'Gyoza', 'Hashbrown',
    'Kiwi', 'Mango', 'Melons', 'Muffin', 'Nutrition bars', 'Onion', 'Papaya', 'Peach',
    'Peanut butter and jelly sandwiches', 'Pineapple', 'Pizza', 'Quesadilla', 'Quickbread',
    'Salmon_Grill', 'Sandwich', 'Sausages', 'Steak', 'Strawberry', 'Sweet Potato',
    'Tofu', 'Tomato', 'Tomato_slice', 'Tortilla', 'Waffle', 'Yeast_bread',
))


def archive_weights(archive, index):
    workbook = archive.read(index['audit']['workbook_member'])
    if hashlib.sha256(workbook).hexdigest() != index['audit']['workbook_sha256']:
        raise ValueError('MetaFood3D label workbook changed')
    with ZipFile(BytesIO(workbook)) as zipbook:
        sheet = ET.fromstring(zipbook.read('xl/worksheets/sheet1.xml'))
        strings = [''.join(t.text or '' for t in row.findall('.//m:t', XLSX_NS))
                   for row in ET.fromstring(zipbook.read('xl/sharedStrings.xml'))]
    rows = sheet.findall('.//m:row', XLSX_NS)
    headings = {strings[int(c.findtext('m:v', namespaces=XLSX_NS))]: c.get('r').rstrip('0123456789')
                for c in rows[0] if c.get('t') == 's'}
    column = headings['Weight (g)']
    values = {}
    for row in rows[1:]:
        number = int(row.get('r'))
        text = row.findtext(f"m:c[@r='{column}{number}']/m:v", namespaces=XLSX_NS)
        try:
            value = float(text)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            values[number] = value
    return np.array([values.get(row['workbook_row'], np.nan) for row in index['objects']])


def verify_archive(index):
    archive = Path(index['archive'])
    stat = archive.stat()
    if (stat.st_size, stat.st_mtime_ns) != (index['archive_size'], index['archive_mtime_ns']):
        raise ValueError('Archive revision differs from the prepared study')
    return archive


def partition(index, weight):
    rows = index['objects']
    train = [i for i, row in enumerate(rows) if row['split'] == 'train']
    development = [i for i, row in enumerate(rows) if row['split'] == 'val']
    test = [i for i, row in enumerate(rows) if row['split'] == 'test']
    if not np.isfinite(weight[train + development]).all():
        raise ValueError('A training or development specimen lacks a positive weight label')
    holdout = [i for i in test if weight[i] >= LARGE_G]
    missing = [i for i in test if not np.isfinite(weight[i])]
    if not holdout or any(len(row['views']) != VIEWS for row in rows):
        raise ValueError('Expected a weight tail with twenty original perspectives per specimen')
    caps = {}
    for i in train:
        category = rows[i]['class_name']
        caps[category] = max(float(weight[i]), caps.get(category, 0.))
    return {'seed': SCREEN_SEED, 'dataset_fingerprint': index['fingerprint'], 'threshold_g': LARGE_G,
            'selection': 'Original test specimens with recorded Weight (g) >=187',
            'train': train, 'development': development, 'large_holdout': holdout,
            'historical_test_objects': len(test), 'missing_test_mass': missing,
            'above_class_training_max': [i for i in holdout if weight[i] > caps[rows[i]['class_name']]],
            'holdout_object_ids': [rows[i]['object_id'] for i in holdout],
            'gate_development_score': .25}


def candidates(index, archive, train, region_dir):
    rows = index['objects']
    metadata = read_json(region_dir / 'geometry-provenance.json')
    path = region_dir / 'region-geometry-descriptors.npz'
    if metadata['dataset_fingerprint'] != index['fingerprint'] or metadata['descriptor_sha256'] != sha256(path):
        raise ValueError('The frozen vessel-screen cache has changed')
    development_order = [i for i, row in enumerate(rows) if row['split'] != 'test']
    with np.load(path, allow_pickle=False) as source:
        if not np.array_equal(np.array(development_order)[source['train_objects']], train):
            raise ValueError('The vessel-screen cache uses a different training split')
        vessel = np.quantile(source['registration'][..., 0], .90, axis=1)
    vessel = dict(zip(development_order, vessel, strict=True))
    models = {}
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if path.parts[0] == '_MetaFood3D_new_3D_Mesh' and path.suffix.lower() == '.obj':
            key = '/'.join(path.parts[-3:-1]).casefold()
            if key in models:
                raise ValueError(f'Duplicate source mesh for {key}')
            models[key] = path.as_posix()
    available, counts = {}, Counter()
    for i in train:
        row = rows[i]
        name = row['class_name']
        if name not in SOLIDS:
            counts['category_excluded'] += 1
            continue
        if vessel[i] >= VESSEL_LIMIT:
            counts['vessel_excluded'] += 1
            continue
        mesh = models.get(row['object_id'].casefold())
        texture = texture_member(archive, mesh) if mesh else None
        if not texture:
            counts['mesh_or_texture_unavailable'] += 1
            continue
        available.setdefault(name, []).append((i, mesh, texture, float(vessel[i])))
    rng = np.random.default_rng(SCREEN_SEED)
    ordered = [rng.permutation(len(available[cat])) for cat in sorted(available)]
    pools = [[available[cat][i] for i in slots] for cat, slots in zip(sorted(available), ordered, strict=True)]
    chosen = [pool[rank] for rank in range(MAX_PER_CLASS) for pool in pools if len(pool) > rank][:MAX_SOURCES]
    return chosen, dict(counts), metadata['descriptor_sha256']


def spans(images):
    return np.array([np.ptp(np.where(image.max(axis=2) > 2), axis=1).max() + 1 for image in images])


def generate(raster, original, arrays):
    packed, texture, extents, faces = arrays
    raster.load(packed, texture)
    desired = float(np.median(spans(original)))
    distance = SIZE / (desired * 2 * math.tan(math.radians(FOV / 2)))
    pilot = np.stack([raster.render(distance, yaw, elev, 1.) for yaw, elev in ANGLES])
    distance *= float(np.median(spans(pilot)) / desired)
    images = None
    for _ in range(3):
        images = np.stack([[raster.render(distance, yaw, elev, scale) for yaw, elev in ANGLES]
                           for scale in SCALES])
        foreground = images.max(axis=-1) > 2
        edge = np.concatenate((foreground[..., 0, :], foreground[..., -1, :],
                               foreground[..., :, 0], foreground[..., :, -1]), axis=-1)
        if not edge.any():
            break
        distance *= 1.15
    else:
        raise ValueError('Projected foreground touched the image boundary after camera fitting')
    counts = foreground.sum(axis=(-2, -1))
    if counts.min() < 48 or np.any(counts[1:] / counts[:-1] < 1.08):
        raise ValueError('Insufficient foreground or a non-monotone size sweep')
    rendered_span = float(np.median(spans(images[1])))
    if not .79 <= rendered_span / desired <= 1.21:
        raise ValueError('The fixed camera does not match the original foreground span')
    return images, {'original_median_span_pixels': desired, 'rerender_median_span_pixels': rendered_span,
                    'camera_distance_in_source_lengths': distance, 'original_obj_extents': extents,
                    'triangles': faces, 'area_pixels': counts.tolist()}


def contact_sheets(output, renders, rows, pixels, accepted):
    for start in range(0, len(accepted), 36):
        items = accepted[start:start + 36]
        canvas = Image.new('RGB', (1008, math.ceil(len(items) / 6) * 115 + 24), '#edf1f6')
        draw = ImageDraw.Draw(canvas)
        draw.text((9, 7), 'Original RGB / 1.00x mesh / 1.18x mesh. Training specimens.', fill='#18242e')
        for j, item in enumerate(items):
            x, y = j % 6 * 168, j // 6 * 115 + 24
            row = rows[item['index']]
            with np.load(renders / item['file'], allow_pickle=False) as src:
                render = src['rgb']
            for k, image in enumerate((pixels[row['first_view'] + 2], render[1, 4], render[2, 4],
                                       pixels[row['first_view'] + 12], render[1, 6], render[2, 6])):
                canvas.paste(Image.fromarray(image).resize((52, 47)), (x + 3 + 54 * (k % 3), y + 14 + 48 * (k // 3)))
            draw.text((x + 3, y), f"{item['index']} {row['object_id'].split('/')[0][:20]}", fill='#18242e')
        canvas.save(output / f'mesh-contact-{start // 36 + 1:02}.jpg', quality=94)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    args.renders.mkdir(parents=True, exist_ok=True)
    index = read_json(args.prepared / 'dataset.json')
    rows = index['objects']
    pixels = np.load(args.prepared / 'rgb.npy', mmap_mode='r', allow_pickle=False)
    with ZipFile(verify_archive(index)) as archive:
        weight = archive_weights(archive, index)
        split = partition(index, weight)
        split_path = args.output / 'locked-split.json'
        if split_path.exists() and read_json(split_path) != split:
            raise ValueError('Existing large-portion holdout differs from the locked identities')
        atomic_json(split_path, split)
        selected, excluded, region_hash = candidates(index, archive, split['train'], args.regions)
        print(f"Locked {len(split['large_holdout'])} heavy test objects, "
              f"{len(split['above_class_training_max'])} exceed the category training maximum; "
              f"{len(split['missing_test_mass'])} missing test weights. "
              f"Rendering {len(selected)} training candidates.", flush=True)

        def prepare_mesh(item):
            _, obj, tex, _ = item
            try:
                return mesh_arrays(archive, obj, tex), None
            except (ValueError, KeyError, OSError) as error:
                return None, str(error)

        accepted, failed, labels = [], [], []
        with Raster() as raster, ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n, (item, (arrays, reason)) in enumerate(
                zip(selected, pool.map(prepare_mesh, selected, buffersize=args.workers), strict=True), 1
            ):
                i, obj, tex, vessel = item
                row = rows[i]
                name = row['object_id']
                try:
                    if reason:
                        raise ValueError(reason)
                    originals = pixels[row['first_view']:row['first_view'] + VIEWS]
                    images, details = generate(raster, originals, arrays)
                except ValueError as error:
                    failed.append({'index': i, 'object_id': name, 'reason': str(error)})
                    continue
                file = f'mesh-{i:03}.npz'
                temp = args.renders / f'mesh-{i:03}.tmp.npz'
                np.savez_compressed(temp, rgb=images)
                temp.replace(args.renders / file)
                v, e = row['targets']
                accepted.append({'index': i, 'object_id': name, 'mesh': obj, 'texture': tex, 'file': file,
                                 'mesh_crc32': f'{archive.getinfo(obj).CRC:08x}',
                                 'texture_crc32': f'{archive.getinfo(tex).CRC:08x}',
                                 'render_sha256': sha256(args.renders / file), 'vessel_score_q90': vessel,
                                 **details})
                for slot, scale in enumerate(SCALES):
                    for view, (yaw, elevation) in enumerate(ANGLES):
                        labels.append({'index': i, 'object_id': name, 'original_split': 'train', 'file': file,
                                       'scale_index': slot, 'view': view, 'yaw_deg': yaw, 'elevation_deg': elevation,
                                       'linear_scale': scale, 'foreground_area_px': details['area_pixels'][slot][view],
                                       'volume_ml': v * scale ** 3, 'weight_g': float(weight[i]) * scale ** 3,
                                       'energy_kcal': e * scale ** 3, 'label_kind': 'synthetic constant density'})
                if n % 12 == 0 or n == len(selected):
                    print(f'Rendered {n}/{len(selected)} candidates; {len(accepted)} usable meshes.', flush=True)
            renderer = raster.renderer
    if not accepted:
        raise ValueError('No training mesh passed the fixed-camera scale checks')
    ledger = args.output / 'generated-samples.csv'
    save_csv(ledger, labels)
    atomic_json(args.output / 'render-manifest.json',
                {'seed': SCREEN_SEED, 'dataset_fingerprint': index['fingerprint'],
                 'split_sha256': sha256(split_path), 'region_cache_sha256': region_hash,
                 'prepare_source_sha256': sha256(Path(__file__)),
                 'raster_source_sha256': sha256(Path(__file__).with_name('metafood3d_v2_mesh_raster.py')),
                 'renderer': renderer, 'fov_deg': FOV, 'linear_scales': SCALES, 'angles': ANGLES,
                 'vessel_q90_limit': VESSEL_LIMIT, 'screened_out': excluded, 'failed': failed,
                 'accepted': accepted, 'label_ledger_sha256': sha256(ledger)})
    contact_sheets(args.output, args.renders, rows, pixels, accepted)
    print(f'Saved {len(labels)} renders, including the 1.00x controls.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--renders', type=Path, default=RENDERED)
    parser.add_argument('--regions', type=Path, default=REGIONS)
    parser.add_argument('--workers', type=int, default=4)
    run(parser.parse_args())
