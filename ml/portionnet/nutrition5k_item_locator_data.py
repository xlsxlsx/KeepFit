"""Export frozen aligned RGB grids and independently scoped food-localization labels."""

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .common import atomic_json, fingerprint, read_json, sha256
from .dataset import image_tensor
from .nutrition5k_item_region_ablation import MANIFEST as REGIONS, load_cohort
from .nutrition5k_item_regions import DATASET, RGB_AUDIT, SOURCE
from .nutrition5k_item_spatial_features import (
    BAND_HEIGHT, BAND_TOP, FRAME, SOURCE_SIZE, cell_intersections, load_frozen_encoder,
    read_mask, spatial_maps, write_archive,
)
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G, RGB_RUN, load_targets
from .nutrition5k_pilot_data import ROOT, parse_row


OUT = Path('research/portionnet/item-locator-v1')
GRID = 14
WIDTH = 1280
CLASS_KEYS = [name for name, _, _ in CLASSES]
CLASS_INDEX = {key: i for i, key in enumerate(CLASS_KEYS)}


def frozen(path):
    value = read_json(path)
    body = {key: data for key, data in value.items() if key != 'fingerprint'}
    assert value['fingerprint'] == fingerprint(body), path
    assert all(sha256(source) == digest for source, digest in value.get('sources_sha256', {}).items()), path
    return value


def official_split(rows):
    dishes = {row['dish_id'] for row in rows}
    assert dishes and len(dishes) == len(rows)
    train = set((ROOT / 'depth_train_ids.txt').read_text().split())
    tests = set((ROOT / 'depth_test_ids.txt').read_text().split())
    tests.update((ROOT / 'rgb_test_ids.txt').read_text().split())
    assert dishes <= train and not dishes & tests
    for row in rows:
        timestamp = int(row['dish_id'].split('_')[-1])
        assert datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat() == row['date_group']


def original_rows(pilot):
    images = {row['dish_id']: row for row in read_json(RGB_AUDIT)}
    rows = []
    for index, item in enumerate(pilot['rows']):
        dish = item['dish_id']
        rows.append({
            **{key: item[key] for key in ('dish_id', 'date_group', 'split')},
            'source_index': index, 'rgb_path': (ROOT / 'imagery' / dish / 'rgb.png').as_posix(),
            'rgb_sha256': images[dish]['rgb_sha256'],
        })
    assert Counter(row['split'] for row in rows) == {'train': 90, 'val': 30}
    assert not {row['date_group'] for row in rows if row['split'] == 'train'} & {
        row['date_group'] for row in rows if row['split'] == 'val'}
    grams = load_targets(pilot)
    regions, excluded, dataset_fingerprint = load_cohort(REGIONS)
    assert not excluded and dataset_fingerprint == pilot['fingerprint']
    assert Counter(region['split'] for region in regions) == {'train': 68, 'val': 23}
    return rows, grams, regions


def external_rows(pilot, path):
    source = frozen(path)
    assert source['class_keys'] == CLASS_KEYS
    rows = source['rows']
    original = {row['dish_id'] for row in pilot['rows']}
    dates = {row['date_group'] for row in pilot['rows']}
    hashes = {row['rgb_sha256'] for row in read_json(RGB_AUDIT)}
    assert not ({row['dish_id'] for row in rows} & original
                or {row['date_group'] for row in rows} & dates
                or {row['rgb_sha256'] for row in rows} & hashes)
    assert all(row['split'] == 'external' for row in rows)
    selected = {row['dish_id'] for row in rows}
    metadata = {}
    with SOURCE.open(encoding='utf-8', newline='') as file:
        for fields in csv.reader(file):
            if fields[0] in selected:
                assert fields[0] not in metadata
                metadata[fields[0]] = parse_row(fields)
    assert selected == metadata.keys()
    weight_data = {
        'sources': pilot['sources'],
        'rows': [{'dish_id': row['dish_id'], 'targets': metadata[row['dish_id']]['targets']} for row in rows],
    }
    weights = load_targets(weight_data)
    np.testing.assert_allclose(weights, [row['class_grams'] for row in rows], rtol=0, atol=1e-4)
    return rows, weights, []


def mask_labels(rows, grams, regions):
    width, height = SOURCE_SIZE
    horizontal = cell_intersections(width, GRID, 0, FRAME)
    vertical = cell_intersections(height, GRID, BAND_TOP, BAND_HEIGHT)
    nominal_area = (width * FRAME / GRID / FRAME) * (height * FRAME / GRID / BAND_HEIGHT)
    content = np.outer(vertical.sum(axis=1), horizontal.sum(axis=1)) / nominal_area
    labels = np.zeros((len(rows), len(CLASS_KEYS), GRID, GRID), dtype=np.float32)
    valid = np.zeros((len(rows), len(CLASS_KEYS)), dtype=bool)
    lookup = {row['dish_id']: i for i, row in enumerate(rows)}
    for region in regions:
        i, c = lookup[region['dish_id']], CLASS_INDEX[region['class_key']]
        assert not valid[i, c] and rows[i]['split'] == region['split']
        assert grams[i, c] >= ITEM_MIN_G and np.isclose(grams[i, c], region['weight_g'], atol=1e-6, rtol=0.)
        mask = read_mask(region['mask_path'])
        cell_area = vertical @ mask @ horizontal.T
        assert mask.any() and np.isclose(cell_area.sum(), mask.sum(), rtol=0, atol=3e-9)
        labels[i, c] = cell_area / nominal_area
        valid[i, c] = True
    assert (labels >= 0).all() and (labels <= content + 1e-6).all()
    assert valid.sum() == len(regions)
    return labels, valid, content.astype(np.float32)


def encode(rows, device, batch_size):
    model, provenance = load_frozen_encoder(device)
    full = np.empty((len(rows), WIDTH), dtype=np.float32)
    maps = np.empty((len(rows), WIDTH, GRID, GRID), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            images = []
            for row in rows[start:start + batch_size]:
                assert sha256(row['rgb_path']) == row['rgb_sha256'], row['dish_id']
                with Image.open(row['rgb_path']) as image:
                    if image.size != SOURCE_SIZE or image.getexif().get(274, 1) != 1:
                        raise ValueError(f"Expected native RGB from the original camera: {row['rgb_path']}")
                    images.append(image_tensor(image))
            batch = torch.stack(images).to(device)
            whole, patches, conv = spatial_maps(model, batch)
            if start == 0:
                torch.testing.assert_close(whole, model.encode(batch))
            conv = F.interpolate(conv, size=(GRID, GRID), mode='bilinear', align_corners=False)
            maps[start:start + len(batch)] = torch.cat((patches, conv), dim=1).cpu().numpy()
            full[start:start + len(batch)] = whole.cpu().numpy()
    assert np.isfinite(full).all() and np.isfinite(maps).all()
    return full, maps, provenance


def run(args):
    if args.external_manifest and args.output == OUT:
        raise ValueError('Use a separate --output folder for external held-out images.')
    assert args.batch_size > 0
    torch.set_num_threads(4)
    pilot = frozen(DATASET)
    rows, weights, regions = external_rows(pilot, args.external_manifest) if args.external_manifest else original_rows(pilot)
    official_split(rows)
    labels, valid, grid_content = mask_labels(rows, weights, regions)
    full, maps, backbone_hashes = encode(rows, torch.device(args.device), args.batch_size)
    sources = [DATASET, SOURCE, ROOT / 'depth_train_ids.txt', ROOT / 'depth_test_ids.txt', ROOT / 'rgb_test_ids.txt']
    replay = None
    if args.external_manifest:
        sources.append(args.external_manifest)
    else:
        cache = RGB_RUN / 'rgb-features.npy'
        baseline = read_json(RGB_RUN / 'config.json')
        assert baseline['rgb_sha256'] == sha256(cache) and baseline['data_fingerprint'] == pilot['fingerprint']
        original_full = np.load(cache, allow_pickle=False)
        assert original_full.shape == full.shape and original_full.dtype == full.dtype
        difference = np.abs(full.astype(np.float64) - original_full)
        replay = {'mean_abs': float(difference.mean()), 'max_abs': float(difference.max())}
        assert replay['mean_abs'] < .0002 and replay['max_abs'] < .008
        full = original_full
        sources.extend([REGIONS, RGB_AUDIT, cache])
    arrays = {
        'dish_ids': np.array([row['dish_id'] for row in rows]),
        'full_rgb': full, 'maps': maps, 'grams': weights.astype(np.float32),
        'mask_fraction': labels, 'mask_valid': valid, 'grid_content_fraction': grid_content,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    archive, row_path = args.output / 'dataset.npz', args.output / 'rows.json'
    write_archive(archive, arrays)
    metadata = {
        'class_keys': CLASS_KEYS, 'rows': rows, 'dataset_fingerprint': pilot['fingerprint'],
        'external_manifest': args.external_manifest.as_posix() if args.external_manifest else None,
        'sources_sha256': {path.as_posix(): sha256(path) for path in sources},
        'archive_sha256': sha256(archive), 'official_test_evaluations': 0,
    }
    metadata['fingerprint'] = fingerprint(metadata)
    atomic_json(row_path, metadata)
    mask_hashes = {region['sample_id']: region['mask_sha256'] for region in regions}
    atomic_json(args.output / 'feature-audit.json', {
        'rows_sha256': sha256(row_path), 'output_sha256': sha256(archive), 'source_sha256': sha256(Path(__file__)),
        'shapes': {key: list(value.shape) for key, value in arrays.items()},
        'source_mask_sha256': mask_hashes, 'backbone_sha256': backbone_hashes,
        'n_reviewed_masks_by_split': dict(Counter(region['split'] for region in regions)),
        'n_rows_by_split': dict(Counter(row['split'] for row in rows)), 'device': args.device,
        'legacy_rgb_replay_difference': replay,
        'labels': ('Original aligned food pixels as a fraction of each full 16×16 feature cell, including letterbox padding. '
                   'Zero labels with mask_valid=false represent missing reviewed masks, not supervised background.'),
        'spatial_features': ('Frozen ViT-B/16 14×14 patch tokens followed by ResNet18 7×7 layer4 features, '
                             'bilinearly aligned to 14×14 with align_corners=false.'),
    })
    print(f'Exported {len(rows)} photographs, {int(valid.sum())} reviewed class masks to {args.output}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--external-manifest', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    run(parser.parse_args())
