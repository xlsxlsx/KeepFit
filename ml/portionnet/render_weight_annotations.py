"""Rasterize and review the single-reviewer Nutrition5k food polygons."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import atomic_json, sha256


ROOT = Path('research/portionnet/weight-foreground-v1')
DATASET = Path('data/prepared/nutrition5k-pilot-v1/dataset.json')
RAW = Path('data/raw/nutrition5k-pilot/imagery')


def rasterize(width, height, polygons):
    canvas = Image.new('L', (width, height))
    draw = ImageDraw.Draw(canvas)
    for polygon in polygons:
        assert len(polygon) >= 3
        assert all(0 <= x < width and 0 <= y < height for x, y in polygon)
        draw.polygon([tuple(point) for point in polygon], fill=255)
    return np.asarray(canvas) > 0


def run():
    os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    annotation_path = ROOT / 'annotations.json'
    annotation = json.loads(annotation_path.read_text(encoding='utf-8'))
    dataset = json.loads(DATASET.read_text(encoding='utf-8'))
    assert annotation['source_pilot_sha256'] == sha256(DATASET)
    assert [row['index'] for row in annotation['rows']] == list(range(0, 120, 10))
    assert len({row['date_group'] for row in annotation['rows']}) == 12

    mask_dir = ROOT / 'reference-masks'
    mask_dir.mkdir(exist_ok=True)
    review_dir = ROOT / 'annotation-review'
    review_dir.mkdir(exist_ok=True)
    rendered = []
    checks = []

    for row in annotation['rows']:
        expected = dataset['rows'][row['index']]
        for field in ('dish_id', 'split', 'date_group'):
            assert row[field] == expected[field]
        dish_id = row['dish_id']
        image_path = RAW / dish_id / 'rgb.png'
        assert row['rgb_sha256'] == sha256(image_path)
        with Image.open(image_path) as source:
            rgb = np.asarray(source.convert('RGB'))
        height, width = rgb.shape[:2]
        assert (width, height) == (row['width'], row['height'])
        ignore = rasterize(width, height, row['ignore_polygons'])
        food = rasterize(width, height, row['food_polygons']) & ~ignore
        assert 0 < food.sum() < food.size

        # 0 = background, 1 = visible food, 255 = ignored ambiguity.
        label = np.where(ignore, 255, food).astype(np.uint8)
        label_path = mask_dir / f'{dish_id}.png'
        Image.fromarray(label).save(label_path)
        overlay = rgb.astype(np.float32)
        overlay[food] = 0.65 * overlay[food] + 0.35 * np.array([36, 230, 150])
        overlay[ignore] = 0.50 * overlay[ignore] + 0.50 * np.array([255, 135, 20])
        rendered.append((row, rgb, overlay.astype(np.uint8)))
        checks.append({
            'dish_id': dish_id,
            'split': row['split'],
            'food_pixels': int(food.sum()),
            'ignore_pixels': int(ignore.sum()),
            'label_sha256': sha256(label_path),
        })

    for page in range(3):
        fig, axes = plt.subplots(4, 2, figsize=(10, 13))
        for ax_row, (row, rgb, overlay) in zip(axes, rendered[page * 4:page * 4 + 4]):
            for ax, data in zip(ax_row, (rgb, overlay)):
                ax.imshow(data)
                ax.axis('off')
            ax_row[0].set_title(f"{row['dish_id']} | {row['split']}", fontsize=9)
            ax_row[1].set_title('Green: visible food   Orange: uncertain', fontsize=9)
        fig.tight_layout()
        fig.savefig(review_dir / f'annotations-review-page{page + 1}.jpg', dpi=105)
        plt.close(fig)

    atomic_json(ROOT / 'annotation-verification.json', {
        'status': 'reference_files_verified',
        'annotations_sha256': sha256(annotation_path),
        'review_scope': 'single visual reviewer; no independent adjudication',
        'not_pixel_ground_truth': True,
        'original_rgb_hashes_match': True,
        'label_encoding': {'0': 'background', '1': 'visible food', '255': 'ignore'},
        'rows': checks,
    })
    print(f'Verified {len(checks)} references against original RGB hashes.')


if __name__ == '__main__':
    run()
