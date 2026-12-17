"""Compare locally predicted foreground with visually traced food references."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .common import atomic_json, fingerprint, sha256
from .compare_subset import save_csv
from .nutrition5k_pilot_data import OUT, ROOT as RAW
from .nutrition5k_spatial_diagnostics import polygon_mask


ROOT = Path('models/portionnet/diagnostics/nutrition5k-weight-foreground-v1')
ANNOTATIONS = Path('research/portionnet/weight-foreground-v1/annotations.json')
OLD = Path('models/portionnet/diagnostics/nutrition5k-auto-foreground-v1')
MASKS = {
    'plate': OLD / 'plate-masks',
    'color': OLD / 'food-candidates',
    'local_model': ROOT / 'model-masks',
}


def read_mask(path, shape):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert('L'))
    if pixels.shape != shape or not np.isin(pixels, (0, 255)).all():
        raise ValueError(f'Invalid binary mask: {path}')
    return pixels > 0


def scores(prediction, food, ignore):
    included = ~ignore
    tp = int((prediction & food & included).sum())
    fp = int((prediction & ~food & included).sum())
    fn = int((~prediction & food & included).sum())
    if tp + fn == 0:
        raise ValueError('Reference contains no scored food pixels')
    return {
        'recall': tp / (tp + fn),
        'precision': tp / (tp + fp) if tp + fp else 0.,
        'iou': tp / (tp + fp + fn),
        'tp': tp,
        'fp': fp,
        'fn': fn,
    }


def render(rows, output, methods):
    os.environ.setdefault('MPLCONFIGDIR', str(Path('.cache/matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for page, offset in enumerate(range(0, len(rows), 4), 1):
        selected = rows[offset:offset + 4]
        fig, axes = plt.subplots(len(selected), 2 + len(methods), figsize=(3.65 * (2 + len(methods)), 2.95 * len(selected)), squeeze=False)
        for row, panels in zip(selected, axes):
            rgb, food, ignore, predictions, record = row
            panels[0].imshow(rgb)
            panels[0].set_title(f'{record["dish_id"]}\n{record["split"]}', fontsize=9)
            reference = np.where(food[..., None], rgb, (rgb * .25).astype(np.uint8))
            reference[ignore] = [255, 192, 65]
            panels[1].imshow(reference)
            panels[1].set_title('Visual reference / amber = ignore', fontsize=9)
            for ax, method in zip(panels[2:], methods):
                prediction = predictions[method]
                preview = np.where(prediction[..., None], rgb, (rgb * .22).astype(np.uint8))
                # Mark scored omissions and additions separately from uncertain pixels.
                omitted = food & ~prediction & ~ignore
                added = prediction & ~food & ~ignore
                preview[omitted] = .45 * rgb[omitted] + .55 * np.array([244, 47, 78])
                preview[added] = .60 * rgb[added] + .40 * np.array([31, 161, 242])
                ax.imshow(preview)
                metrics = scores(prediction, food, ignore)
                ax.set_title(f'{method}  IoU {metrics["iou"]:.2f}\nred missed / blue extra', fontsize=9)
            for ax in panels:
                ax.axis('off')
        fig.tight_layout()
        fig.savefig(output / f'comparison-page-{page}.png', dpi=115)
        plt.close(fig)


def run(baseline_only=False):
    methods = ('plate', 'color') if baseline_only else tuple(MASKS)
    output = ROOT / ('baseline-review' if baseline_only else 'comparison')
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads((OUT / 'dataset.json').read_text(encoding='utf-8'))
    annotation_data = json.loads(ANNOTATIONS.read_text(encoding='utf-8'))
    annotations = annotation_data['rows']
    annotation_audit = json.loads((ANNOTATIONS.parent / 'annotation-verification.json').read_text(encoding='utf-8'))
    assert annotation_audit['annotations_sha256'] == sha256(ANNOTATIONS)
    label_hashes = {r['dish_id']: r['label_sha256'] for r in annotation_audit['rows']}
    dataset_rows = {r['dish_id']: r for r in data['rows']}
    assert len(annotations) == len({r['dish_id'] for r in annotations}) == 12
    assert len({dataset_rows[r['dish_id']]['date_group'] for r in annotations}) == 12
    audit = {r['dish_id']: r for r in json.loads((OUT / 'image-depth-audit.json').read_text(encoding='utf-8'))}
    model_hashes = {}
    if not baseline_only:
        manifest = json.loads((ROOT / 'model-manifest.json').read_text(encoding='utf-8'))
        protocol = json.loads((ROOT / 'model-protocol.json').read_text(encoding='utf-8'))
        assert manifest['protocol_fingerprint'] == protocol['fingerprint']
        assert protocol['fingerprint'] == fingerprint({k: v for k, v in protocol.items() if k != 'fingerprint'})
        assert protocol['dataset_fingerprint'] == data['fingerprint']
        assert len(manifest['rows']) == manifest['objects'] == len(dataset_rows)
        assert manifest['optimizer_steps'] == 0
        for row in manifest['rows']:
            dish_id = row['dish_id']
            assert row['rgb_sha256'] == audit[dish_id]['rgb_sha256']
            assert row['plate_prompt_sha256'] == sha256(MASKS['plate'] / f'{dish_id}.png')
            model_hashes[dish_id] = row['mask_sha256']
        assert model_hashes.keys() == dataset_rows.keys()
    coverage = {}
    for method in methods:
        areas = []
        for dish_id in dataset_rows:
            path = MASKS[method] / f'{dish_id}.png'
            if method == 'local_model':
                assert sha256(path) == model_hashes[dish_id]
            areas.append(float(read_mask(path, (480, 640)).mean()))
        coverage[method] = {
            'count': len(areas), 'empty_masks': sum(a == 0 for a in areas),
            'area_fraction_quantiles': np.quantile(areas, [.05, .5, .95]).tolist(),
        }

    metrics, visual_rows = [], []
    for row in annotations:
        dish_id = row['dish_id']
        source = dataset_rows[dish_id]
        assert row['split'] == source['split']
        path = RAW / 'imagery' / dish_id / 'rgb.png'
        assert sha256(path) == row['rgb_sha256'] == audit[dish_id]['rgb_sha256']
        with Image.open(path) as image:
            rgb = np.asarray(image.convert('RGB'))
        shape = rgb.shape[:2]
        food = polygon_mask(shape, row['food_polygons'])
        ignore = polygon_mask(shape, row.get('ignore_polygons', []))
        label_path = ANNOTATIONS.parent / 'reference-masks' / f'{dish_id}.png'
        assert sha256(label_path) == label_hashes[dish_id]
        expected = np.where(ignore, 255, food).astype(np.uint8)
        with Image.open(label_path) as image:
            assert np.array_equal(np.asarray(image), expected)
        predictions = {method: read_mask(MASKS[method] / f'{dish_id}.png', shape) for method in methods}
        for method, prediction in predictions.items():
            metrics.append({
                'dish_id': dish_id, 'split': source['split'], 'date_group': source['date_group'],
                'method': method, **scores(prediction, food, ignore),
                'reference_area': float(food.mean()), 'ignore_area': float(ignore.mean()),
                'prediction_area': float(prediction.mean()),
            })
        visual_rows.append((rgb, food, ignore, predictions, row))

    aggregates = []
    for method in methods:
        for split in ('all', 'train', 'val'):
            selected = [r for r in metrics if r['method'] == method and (split == 'all' or r['split'] == split)]
            aggregates.append({
                'method': method, 'split': split, 'n': len(selected),
                **{key: float(np.mean([r[key] for r in selected])) for key in ('recall', 'precision', 'iou')},
                'recall_below_90pct': sum(r['recall'] < .90 for r in selected),
                'recall_min': min(r['recall'] for r in selected),
            })
    save_csv(output / 'per-dish.csv', metrics)
    save_csv(output / 'aggregates.csv', aggregates)
    render(visual_rows, output, methods)
    atomic_json(output / 'verification.json', {
        'status': 'passed', 'annotation_sha256': sha256(ANNOTATIONS), 'dataset_fingerprint': data['fingerprint'],
        'reviewed_objects': len(annotations), 'methods': coverage, 'summary': aggregates,
        'food_reference_type': 'visual review with manual polygons, no external segmentation truth',
    })
    print(json.dumps({'coverage': coverage, 'means': aggregates}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only', action='store_true')
    run(parser.parse_args().baseline_only)
