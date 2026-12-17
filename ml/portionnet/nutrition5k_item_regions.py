"""Prepare reviewed Nutrition5k ingredient regions without changing the pilot split."""

import argparse
import csv
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from textwrap import wrap

import numpy as np
from PIL import Image, ImageDraw

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G, load_targets
from .nutrition5k_pilot_data import OUT as PILOT, ROOT as RAW
from .nutrition5k_spatial_diagnostics import polygon_mask


OUT = Path('research/portionnet/item-region-ablation-v1')
SOURCE = RAW / 'dish_metadata_cafe1.csv'
DATASET = PILOT / 'dataset.json'
RGB_AUDIT = PILOT / 'image-depth-audit.json'
INCREMENTS = Path('research/portionnet/item-weight-v1/incremental-region-labels.json')
PLATE_ROOT = Path('models/portionnet/diagnostics/nutrition5k-auto-foreground-v1/plate-masks')
COARSE_PLATES = Path('models/portionnet/diagnostics/nutrition5k-foreground-alignment-v1/manual-rois.json')
CLASSES_BY_KEY = {key: ids for key, _, ids in CLASSES}


def read_ingredients(dishes):
    catalog = {}
    with SOURCE.open(encoding='utf-8', newline='') as stream:
        for fields in csv.reader(stream):
            if fields[0] in dishes:
                catalog[fields[0]] = [
                    {'id': fields[i], 'name': fields[i + 1], 'grams': float(fields[i + 2])}
                    for i in range(6, len(fields), 7)
                ]
    if catalog.keys() != dishes.keys():
        raise ValueError('Pilot dish metadata is incomplete')
    return catalog


def inventory():
    pilot = read_json(DATASET)
    dishes = {row['dish_id']: row for row in pilot['rows']}
    imagery = {row['dish_id']: row for row in read_json(RGB_AUDIT)}
    ingredients = read_ingredients(dishes)
    weights = load_targets(pilot)
    rows = []
    for dish, grams in zip(pilot['rows'], weights, strict=True):
        dish_id = dish['dish_id']
        image = imagery[dish_id]
        height, width, _ = image['rgb_shape']
        for index, (class_key, name, class_ids) in enumerate(CLASSES):
            if grams[index] < ITEM_MIN_G:
                continue
            matching = [
                item['id'] for item in ingredients[dish_id]
                if int(item['id'].split('_')[-1]) in class_ids
            ]
            rows.append({
                'sample_id': f'{dish_id}/{class_key}', 'dish_id': dish_id,
                'class_key': class_key, 'class_name': name, 'item_ids': matching,
                'split': dish['split'], 'date_group': dish['date_group'],
                'weight_g': float(grams[index]), 'source_ingredients': ingredients[dish_id],
                'rgb_path': (RAW / 'imagery' / dish_id / 'rgb.png').as_posix(),
                'rgb_sha256': image['rgb_sha256'], 'width': width, 'height': height,
            })
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate dish/class rows in source')
    if Counter(r['split'] for r in rows) != {'train': 76, 'val': 23}:
        raise ValueError('Expected the original eight-class 76/23 target inventory')
    return rows


def draw_contacts(rows, stem):
    directory = OUT / 'contacts'
    directory.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), 6):
        canvas = Image.new('RGB', (672, 913), '#f2f2f2')
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), f'{stem} {start // 6 + 1}  |  320x240 previews, double relative coordinates', fill='#202020')
        for card, item in enumerate(rows[start:start + 6]):
            x = 8 + card % 2 * 332
            y = 25 + card // 2 * 295
            with Image.open(item['rgb_path']) as image:
                canvas.paste(image.convert('RGB').resize((320, 240), Image.Resampling.LANCZOS), (x, y + 20))
            draw.text((x, y), f"{item['dish_id']}  {item['class_key']}  [{item['split']}]", fill='#131313')
            names = ', '.join(ingredient['name'] for ingredient in item['source_ingredients'])
            for i, line in enumerate(wrap(names, 47)[:2]):
                draw.text((x, y + 263 + 13 * i), line, fill='#363636')
        canvas.save(directory / f'{stem}-{start // 6 + 1:02d}.jpg', quality=91)


def strict_increment_candidates(rows):
    """Queue metadata-supported pairs for visual review. No RGB difference masks."""
    pilot = read_json(DATASET)
    dishes = {r['dish_id']: r for r in pilot['rows']}
    ingredients = read_ingredients(dishes)
    by_after = {r['dish_id']: [] for r in rows}
    for row in rows:
        by_after[row['dish_id']].append(row)
    candidates = []
    for after_id, items in sorted(by_after.items()):
        after = dishes[after_id]
        later = Counter()
        for ingredient in ingredients[after_id]:
            later[ingredient['id']] += ingredient['grams']
        for before_id, before in dishes.items():
            elapsed = int(after_id.split('_')[1]) - int(before_id.split('_')[1])
            if not 0 < elapsed <= 180 or before['date_group'] != after['date_group']:
                continue
            if before['split'] != after['split']:
                raise ValueError('Pilot capture day appears in two splits')
            earlier = Counter()
            for ingredient in ingredients[before_id]:
                earlier[ingredient['id']] += ingredient['grams']
            added = later.keys() - earlier.keys()
            if len(added) != 1 or earlier.keys() - later.keys():
                continue
            if any(abs(later[key] - grams) > .01 for key, grams in earlier.items()):
                continue
            item_id = next(iter(added))
            if abs(after['targets'][1] - before['targets'][1] - later[item_id]) > .01:
                continue
            for row in items:
                if row['item_ids'] == [item_id]:
                    candidates.append({
                        'sample_id': row['sample_id'], 'before_dish_id': before_id,
                        'after_dish_id': after_id, 'added_item_id': item_id,
                        'elapsed_seconds': elapsed, 'split': row['split'],
                        'date_group': row['date_group'], 'status': 'needs_visual_pair_review',
                    })
    return candidates


def write_inventory(rows):
    atomic_json(OUT / 'candidates.json', {
        'sources_sha256': {p.as_posix(): sha256(p) for p in (DATASET, SOURCE, RGB_AUDIT)},
        'split_support': dict(Counter(row['split'] for row in rows)),
        'rows': rows,
    })
    atomic_json(OUT / 'increment-proposals.json', {
        'status': 'metadata_pair_candidates_for_review_only',
        'rows': strict_increment_candidates(rows),
    })
    draw_contacts([row for row in rows if row['split'] == 'val'], 'val')
    for class_key, _, _ in CLASSES:
        draw_contacts([row for row in rows if row['class_key'] == class_key], class_key)
    for date_group in sorted({row['date_group'] for row in rows if row['split'] == 'train'}):
        draw_contacts([row for row in rows if row['date_group'] == date_group], date_group)


def validate_polygons(polygons, width, height):
    if not isinstance(polygons, list) or not polygons:
        raise ValueError('Region polygons must be a nonempty list')
    for polygon in polygons:
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ValueError('Each polygon must have at least three points')
        for point in polygon:
            if len(point) != 2 or not all(
                isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                for value in point
            ):
                raise ValueError('Invalid polygon coordinate')
            x, y = point
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f'Polygon coordinate out of bounds: {point}')


def reviewed_increments(rows):
    source = read_json(INCREMENTS)
    if source['csv_sha256'] != sha256(SOURCE) or source['pilot_manifest_sha256'] != sha256(DATASET):
        raise ValueError('Reviewed increments reference different pilot sources')
    supported = {row['sample_id']: row for row in rows}
    reviewed = []
    for entry in source['rows']:
        item = int(entry['item_id'].split('_')[-1])
        for class_key, class_ids in CLASSES_BY_KEY.items():
            if item not in class_ids:
                continue
            sample_id = f"{entry['after_dish_id']}/{class_key}"
            row = supported.get(sample_id)
            if row is None:
                continue
            if abs(row['weight_g'] - entry['added_item_g']) > .01:
                continue
            if (row['item_ids'] != [entry['item_id']] or row['rgb_sha256'] != entry['after_rgb_sha256']
                or row['split'] != entry['pilot_split'] or row['date_group'] != entry['date_group']):
                raise ValueError(f'Increment source integrity mismatch: {sample_id}')
            before = RAW / 'imagery' / entry['before_dish_id'] / 'rgb.png'
            if sha256(before) != entry['before_rgb_sha256']:
                raise ValueError(f'Increment before RGB differs: {sample_id}')
            reviewed.append({
                'sample_id': sample_id, 'region_polygons': entry['region_polygons'],
                'before_dish_id': entry['before_dish_id'], 'annotation_source': INCREMENTS.as_posix(),
                'notes': 'Previously traced added component of a reviewed incremental pair',
            })
    return reviewed


def write_manifest(rows, files):
    candidates = {row['sample_id']: row for row in rows}
    annotations = {a['sample_id']: a for a in reviewed_increments(rows)}
    manual_seen = set()
    rejected = []
    for path in files:
        source = read_json(path)
        for entry in source['rows']:
            sample_id = f"{entry['dish_id']}/{entry['class_key']}"
            if sample_id not in candidates or sample_id in manual_seen:
                raise ValueError(f'Unknown or duplicate manual annotation: {sample_id}')
            manual_seen.add(sample_id)
            if entry.get('exclude_reason'):
                if entry.get('region_polygons'):
                    raise ValueError(f'Annotation has both an exclusion and polygons: {sample_id}')
                annotations.pop(sample_id, None)
                rejected.append({'sample_id': sample_id, 'reason': entry['exclude_reason']})
                continue
            before = annotations.get(sample_id, {}).get('before_dish_id')
            annotations[sample_id] = {
                'sample_id': sample_id, 'region_polygons': entry['region_polygons'],
                'annotation_source': path.as_posix(), 'before_dish_id': before,
                'notes': entry.get('notes', ''),
            }
    masks = OUT / 'reviewed-masks'
    masks.mkdir(parents=True, exist_ok=True)
    coarse_plates = {item['dish_id']: item['plate_polygon'] for item in read_json(COARSE_PLATES)}
    plate_checks = {}
    masks_by_dish = {}
    valid = []
    for row in rows:
        annotation = annotations.get(row['sample_id'])
        if not annotation:
            continue
        height, width = row['height'], row['width']
        validate_polygons(annotation['region_polygons'], width, height)
        mask = polygon_mask((height, width), annotation['region_polygons']) > 0
        ys, xs = np.nonzero(mask)
        if len(xs) < 20:
            raise ValueError(f"Unusable food region: {row['sample_id']}")
        if sha256(row['rgb_path']) != row['rgb_sha256']:
            raise ValueError(f"RGB source changed: {row['sample_id']}")
        path = masks / f"{row['dish_id']}__{row['class_key']}.png"
        Image.fromarray(mask.astype(np.uint8) * 255).save(path)
        plate_path = PLATE_ROOT / f"{row['dish_id']}.png"
        with Image.open(plate_path) as image:
            plate = np.asarray(image.convert('L')) > 0
        if plate.shape != mask.shape or not plate.any():
            raise ValueError(f"Invalid plate proposal: {row['sample_id']}")
        num = int(mask.sum())
        denom = int(plate.sum())
        inside = int((mask & plate).sum())
        if row['dish_id'] in coarse_plates and row['dish_id'] not in plate_checks:
            coarse = polygon_mask(mask.shape, [coarse_plates[row['dish_id']]]) > 0
            plate_checks[row['dish_id']] = {
                'split': row['split'],
                'proposal_area_over_coarse_polygon': denom / int(coarse.sum()),
                'iou_vs_coarse_polygon': int((plate & coarse).sum()) / int((plate | coarse).sum()),
            }
        masks_by_dish.setdefault(row['dish_id'], []).append((row['class_key'], mask))
        valid.append({
            **row, **annotation,
            'reviewed': True,
            'mask_path': path.as_posix(), 'mask_sha256': sha256(path),
            'mask_quality': 'visually_reviewed_approximate_target_food_region',
            'mask_pixels': num, 'image_pixels': int(mask.size),
            'bbox_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            'image_area_fraction': num / mask.size,
            'plate_mask_path': plate_path.as_posix(), 'plate_mask_sha256': sha256(plate_path),
            'plate_mask_quality': 'automatic_rgb_plate_proposal_not_reviewed_plate_geometry',
            'plate_pixels': denom, 'mask_inside_plate_pixels': inside,
            'plate_retained_item_fraction': inside / num,
            'plate_area_fraction': inside / denom,
        })
    sources = {
        path.as_posix(): sha256(path) for path in (DATASET, SOURCE, RGB_AUDIT, INCREMENTS, COARSE_PLATES, *files)
    }
    manifest = {
        'format_version': 1,
        'cohort': 'original eight-class pilot, manually associated item regions only',
        'coordinate_system': 'original overhead RGB, x/y, bbox xyxy with exclusive right/bottom',
        'source_grouping': 'original UTC pilot capture-day split; same photo/date never crosses split',
        'area_scopes': {
            'image_area_fraction': 'reviewed visible item pixels / entire image pixels',
            'plate_area_fraction': 'reviewed visible item intersected with the automatic target plate / automatic target plate pixels',
        },
        'sources_sha256': sources,
        'rows': valid,
    }
    manifest['fingerprint'] = fingerprint(manifest)
    atomic_json(OUT / 'manifest.json', manifest)
    support = {
        key: {
            split: {
                'annotated': sum(row['class_key'] == key and row['split'] == split for row in valid),
                'candidates': sum(row['class_key'] == key and row['split'] == split for row in rows),
                'dates': sorted({row['date_group'] for row in valid if row['class_key'] == key and row['split'] == split}),
            } for split in ('train', 'val')
        } for key in CLASSES_BY_KEY
    }
    overlaps = []
    for dish_id, food_masks in masks_by_dish.items():
        for (left_key, left), (right_key, right) in combinations(food_masks, 2):
            intersection = int((left & right).sum())
            if intersection:
                overlaps.append({
                    'dish_id': dish_id, 'classes': [left_key, right_key], 'intersecting_pixels': intersection,
                    'intersection_share_of_smaller_region': intersection / int(min(left.sum(), right.sum())),
                })
    atomic_json(OUT / 'data-audit.json', {
        'manifest_fingerprint': manifest['fingerprint'],
        'support_by_class': support,
        'reviewed_count': len(valid),
        'manual_exclusions': rejected,
        'pending_count': len(rows) - len(valid) - len(rejected),
        'manual_review_source_counts': dict(Counter(row['annotation_source'] for row in valid)),
        'plate_proposal_below_95pct_item_containment': [
            row['sample_id'] for row in valid if row['plate_retained_item_fraction'] < .95
        ],
        'coarse_pilot_plate_checks': plate_checks,
        'plate_check_limit': 'Coarse polygons are independent visual envelopes with approximate edges',
        'within_dish_cross_class_mask_overlap': sorted(
            overlaps, key=lambda row: -row['intersection_share_of_smaller_region']
        ),
        'official_test_samples': 0,
    })
    print(f"Prepared {len(valid)} reviewed rows: {dict(Counter(r['split'] for r in valid))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contacts', action='store_true', help='Build review inventory, pair queue, and contact sheets.')
    parser.add_argument('--manifest', action='store_true', help='Build a reviewed manifest from manual-*.json.')
    args = parser.parse_args()
    if not (args.contacts or args.manifest):
        parser.error('Provide --contacts or --manifest')
    rows = inventory()
    if args.contacts:
        write_inventory(rows)
    if args.manifest:
        write_manifest(rows, sorted(OUT.glob('manual-*.json')))


if __name__ == '__main__':
    main()
