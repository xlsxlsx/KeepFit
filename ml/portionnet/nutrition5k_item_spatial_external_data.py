"""Prepare reviewed food regions for the previously evaluated coverage holdout."""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_auto_foreground import extract
from .nutrition5k_item_region_ablation import MANIFEST as TRAIN_MANIFEST
from .nutrition5k_pilot_data import ROOT
from .nutrition5k_spatial_diagnostics import polygon_mask


SOURCE = Path('research/portionnet/item-portion-coverage-v1/manifest.json')
OUTPUT = Path('research/portionnet/item-native-roi-external-v1')
ANNOTATIONS = OUTPUT / 'manual-polygons.json'


def save_overlay(rows):
    tile_width, tile_height = 320, 240
    for start in range(0, len(rows), 4):
        subset = rows[start:start + 4]
        canvas = Image.new('RGB', (2 * tile_width, (tile_height + 22) * len(subset)), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, row in enumerate(subset):
            top = (tile_height + 22) * j
            draw.text((5, top + 3), f"{row['dish_id']} / {row['class_key']}", fill='black')
            with Image.open(row['rgb_path']) as rgb_image, Image.open(row['mask_path']) as mask_image:
                rgb = np.asarray(rgb_image.convert('RGB'))
                mask = np.asarray(mask_image.convert('L')) > 0
            tint = np.array([45, 219, 183])
            highlighted = np.where(mask[:, :, None], 0.65 * rgb + 0.35 * tint, 0.56 * rgb)
            canvas.paste(Image.fromarray(rgb).resize((tile_width, tile_height)), (0, top + 22))
            canvas.paste(Image.fromarray(highlighted.astype(np.uint8)).resize((tile_width, tile_height)),
                         (tile_width, top + 22))
        canvas.save(OUTPUT / f'overlay-{start // 4 + 1}.jpg', quality=94)


def prepare():
    source = read_json(SOURCE)
    assert source['fingerprint'] == fingerprint({key: value for key, value in source.items() if key != 'fingerprint'})
    original = [row for row in source['rows'] if row['role'] == 'holdout']
    annotations = read_json(ANNOTATIONS)['rows']
    assert len(original) == len(annotations) == 12
    assert {row['dish_id'] for row in original} == annotations.keys()
    pilot = read_json(TRAIN_MANIFEST)['rows']
    assert not {row['date_group'] for row in original} & {row['date_group'] for row in pilot}
    assert not {row['dish_id'] for row in original} & {row['dish_id'] for row in pilot}
    test_ids = set((ROOT / 'depth_test_ids.txt').read_text().split()) | set((ROOT / 'rgb_test_ids.txt').read_text().split())
    train_ids = set((ROOT / 'depth_train_ids.txt').read_text().split())
    mask_dir, plate_dir = OUTPUT / 'masks', OUTPUT / 'plate-masks'
    mask_dir.mkdir(parents=True, exist_ok=True)
    plate_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in original:
        dish = row['dish_id']
        assert dish in train_ids and dish not in test_ids
        assert sha256(row['rgb_path']) == row['rgb_sha256']
        with Image.open(row['rgb_path']) as image:
            rgb = np.asarray(image.convert('RGB'))
        shape = rgb.shape[:2]
        assert shape == (480, 640)
        reviewed = annotations[dish]
        polygons = reviewed['polygons']
        assert polygons and all(len(points) >= 3 for points in polygons)
        assert all(0 <= x < shape[1] and 0 <= y < shape[0] for points in polygons for x, y in points)
        mask = polygon_mask(shape, polygons)
        plate, _ = extract(rgb)
        assert mask.any() and plate.any() and mask.shape == plate.shape
        mask_path, plate_path = mask_dir / f'{dish}.png', plate_dir / f'{dish}.png'
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        Image.fromarray(plate.astype(np.uint8) * 255).save(plate_path)
        height, width = shape
        rows.append({
            **row,
            'sample_id': f"{dish}/{row['class_key']}",
            'split': 'holdout',
            'mask_path': mask_path.as_posix(), 'mask_sha256': sha256(mask_path),
            'plate_mask_path': plate_path.as_posix(), 'plate_mask_sha256': sha256(plate_path),
            'plate_area_fraction': float((mask & plate).sum() / plate.sum()),
            'food_image_fraction': float(mask.mean()),
            'mask_covered_by_plate_proposal': float((mask & plate).sum() / mask.sum()),
            'mask_touching_boundary': bool(mask[0, :].any() or mask[height - 1, :].any()
                                           or mask[:, 0].any() or mask[:, width - 1].any()),
            'reviewed': True, 'review_notes': reviewed['notes'],
        })
    record = {
        'scope': 'Prior coverage holdout repeated as a known-class, manual-region spatial-feature diagnostic.',
        'plate_note': 'RGB plate proposal uses the pilot GrabCut extractor. Target masks are native-resolution manual polygons.',
        'sources_sha256': {path.as_posix(): sha256(path) for path in (SOURCE, ANNOTATIONS, TRAIN_MANIFEST)},
        'summary': {
            'items': len(rows), 'dates': len({row['date_group'] for row in rows}),
            'classes': dict(Counter(row['class_key'] for row in rows)),
            'boundary_touching': [row['dish_id'] for row in rows if row['mask_touching_boundary']],
        },
        'rows': rows,
    }
    record['fingerprint'] = fingerprint(record)
    atomic_json(OUTPUT / 'manifest.json', record)
    save_overlay(rows)
    print(record['summary'])


if __name__ == '__main__':
    prepare()
