"""Compare frozen locator peaks with approximate external visible food patches."""

import argparse
from pathlib import Path

import torch

from .common import atomic_json, read_json, sha256
from .nutrition5k_item_locator import (
    KEYS, RUN, SEEDS, THRESHOLD, checkpoint, letterbox, locator_outputs, read_data,
)
from .nutrition5k_item_locator_external import MANIFEST, OUT


MODELS = ('weak', 'spatial')


def peak_to_original(pixel, side, box, width, height):
    row, column = divmod(pixel, side)
    x, y, w, h = box
    cell = 224 / side
    left, right = max(x, column * cell), min(x + w, (column + 1) * cell)
    top, bottom = max(y, row * cell), min(y + h, (row + 1) * cell)
    assert left < right and top < bottom
    return ((left + right) / 2 - x) * width / w, ((top + bottom) / 2 - y) * height / h


def compare(args):
    torch.set_num_threads(2)
    device = torch.device('cpu')
    rows, data, rows_hash, feature_audit = read_data(args.features, device)
    sources = read_json(args.boxes)
    assert sources['manifest_sha256'] == sha256(MANIFEST)
    indices = {row['dish_id']: i for i, row in enumerate(rows)}
    points = []
    details = {}
    content, image_box = letterbox(640, 480, device)
    assert torch.equal(content, data['grid_content_fraction'])
    side = data['maps'].shape[-1]
    for annotation in sources['rows']:
        dish = annotation['dish_id']
        i = indices[dish]
        assert rows[i]['rgb_sha256'] == annotation['rgb_sha256']
        for key, boxes in annotation['visible_patch_boxes_xyxy'].items():
            k = KEYS.index(key)
            assert float(data['grams'][i, k]) >= 30
            points.append((i, k, boxes))
    assert len(points) == sum(sources['confirmed_patches_by_class'].values())
    for seed in SEEDS:
        saved = checkpoint(args.run, seed, device)
        details[str(seed)] = {}
        for name in MODELS:
            probabilities, _, _, _, positions = locator_outputs(saved[name], data['maps'], content)
            records = []
            for i, k, boxes in points:
                probability = float(probabilities[i, k])
                peak = peak_to_original(int(positions[i, k]), side, image_box, 640, 480)
                hit = any(left <= peak[0] < right and top <= peak[1] < bottom for left, top, right, bottom in boxes)
                records.append({
                    'dish_id': rows[i]['dish_id'], 'date_group': rows[i]['date_group'],
                    'class_key': KEYS[k], 'peak_x_y': list(peak), 'hit_visible_patch': hit,
                    'probability': probability, 'detected': probability >= THRESHOLD,
                })
            details[str(seed)][name] = records

    def calculate(values):
        detected = [point for point in values if point['detected']]
        hits = sum(point['hit_visible_patch'] for point in values)
        detected_hits = sum(point['hit_visible_patch'] for point in detected)
        return {
            'reviewed_targets': len(values), 'peak_hits': hits,
            'peak_hit_given_target': hits / len(values), 'correctly_detected_targets': len(detected),
            'peak_hits_when_detected': detected_hits,
            'peak_hit_given_detection': detected_hits / len(detected) if detected else None,
            'joint_detection_and_peak_hit': detected_hits / len(values),
        }

    overall = {name: calculate([row for records in details.values() for row in records[name]]) for name in MODELS}
    audit = {
        'scope': 'Approximate peak-to-visible-patch checks on held-out training dates. Each image/class is reused over three seeds.',
        'point': 'Center of peak cell after clipping to the unpadded image extent, mapped to the original RGB grid.',
        'limitations': 'Visible patches are manual approximate positive regions and may cover only part of the target. Scores are pointing checks, not segmentation or box overlap.',
        'cohort': {'eligible_targets': len(points) + sources['skipped_ambiguous_targets'],
                   'reviewed_targets': len(points), 'excluded_ambiguous_targets': sources['skipped_ambiguous_targets'],
                   'images_with_known_targets': len(sources['rows'])},
        'hashes': {'source_boxes_sha256': sha256(args.boxes), 'feature_rows_sha256': rows_hash,
                   'feature_archive_sha256': feature_audit['output_sha256'],
                   'checkpoints_sha256': {str(seed): sha256(args.run / f'seed{seed}.pt') for seed in SEEDS}},
        'rates': overall, 'rates_by_seed': {seed: {name: calculate(rows) for name, rows in entries.items()}
                                            for seed, entries in details.items()},
        'details': details,
    }
    atomic_json(args.output, audit)
    print(audit['rates'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, default=RUN)
    cli.add_argument('--features', type=Path, default=OUT / 'features')
    cli.add_argument('--boxes', type=Path, default=OUT / 'visual-box-audit.json')
    cli.add_argument('--output', type=Path, default=OUT / 'external-pointing-audit.json')
    compare(cli.parse_args())
