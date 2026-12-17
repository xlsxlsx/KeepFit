"""Freeze the same full-image RGB representations for the linear-head control."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_item_context_external import encode_rgb
from .nutrition5k_item_portion_coverage import MANIFEST as COVERAGE, read_additions
from .nutrition5k_item_portion_ranking_external import MANIFEST as RANKING, SIDES, read_cohort
from .nutrition5k_item_region_ablation import MANIFEST as REGIONS, RUN as BASELINE, load_cohort
from .nutrition5k_item_spatial_features import write_archive
from .nutrition5k_item_weight import RGB_RUN
from .nutrition5k_pilot_data import ROOT


OUTPUT = Path('research/portionnet/item-ridge-v1')
SPLITS = ('train', 'val', 'coverage_holdout', 'ranking_holdout')
FIELDS = ('sample_id', 'dish_id', 'class_key', 'weight_g', 'split', 'date_group', 'rgb_path', 'rgb_sha256')
RGB_WIDTH = 1280


def existing_rows():
    pilot, excluded, dataset_fingerprint = load_cohort(REGIONS)
    rgb_archive = RGB_RUN / 'rgb-features.npy'
    previous = read_json(BASELINE / 'config.json')
    assert not excluded and previous['rows'] == pilot
    assert previous['dataset_fingerprint'] == dataset_fingerprint
    assert previous['rgb_cache_sha256'] == sha256(rgb_archive)
    rgb_config = read_json(RGB_RUN / 'config.json')
    assert rgb_config['data_fingerprint'] == dataset_fingerprint
    assert rgb_config['rgb_sha256'] == previous['rgb_cache_sha256']
    historical = np.load(rgb_archive, allow_pickle=False)
    assert historical.dtype == np.float32 and historical.shape == (120, RGB_WIDTH)
    assert np.isfinite(historical).all()
    return pilot, historical[[row['source_index'] for row in pilot]], dataset_fingerprint, rgb_archive


def heldout_rows():
    coverage, coverage_frames = read_additions(COVERAGE)
    ranking, ranking_frames, ordering, provenance = read_cohort(RANKING)
    coverage_rows = [{**row, 'split': 'coverage_holdout'} for row in coverage['holdout']]
    ranking_rows = []
    for row in ranking:
        for side in SIDES:
            dish_id = row[f'{side}_dish_id']
            rgb_path, rgb_hash = ranking_frames[dish_id]
            ranking_rows.append({
                'sample_id': f"{dish_id}/{row['class_key']}", 'dish_id': dish_id,
                'class_key': row['class_key'], 'weight_g': row[f'{side}_weight_g'],
                'date_group': row[f'{side}_date_group'], 'split': 'ranking_holdout',
                'rgb_path': rgb_path.as_posix(), 'rgb_sha256': rgb_hash,
                'target_ingredient_id': row['target_ingredient_id'],
                'pair_id': row['pair_id'], 'pair_side': side,
            })
    assert len(coverage_rows) == 12 and len(ranking_rows) == 32 and ordering['confirmed_pairs'] == 16
    frames = {row['dish_id']: coverage_frames[row['dish_id']] for row in coverage_rows}
    assert not set(frames) & ranking_frames.keys()
    frames.update(ranking_frames)
    return coverage_rows + ranking_rows, frames, provenance


def check_splits(rows):
    assert Counter(row['split'] for row in rows) == dict(zip(SPLITS, (68, 23, 12, 32), strict=True))
    assert len({row['sample_id'] for row in rows}) == len(rows)
    by_split = {split: [r for r in rows if r['split'] == split] for split in SPLITS}
    for left, right in combinations(by_split.values(), 2):
        for key in ('dish_id', 'date_group', 'rgb_sha256'):
            assert not {r[key] for r in left} & {r[key] for r in right}, f'Source leakage across splits: {key}'
    excluded = set((ROOT / 'depth_test_ids.txt').read_text().split())
    excluded.update((ROOT / 'rgb_test_ids.txt').read_text().split())
    train = set((ROOT / 'depth_train_ids.txt').read_text().split())
    dishes = {row['dish_id'] for row in rows}
    assert dishes <= train and not dishes & excluded
    return {split: {
        'rows': len(part), 'dishes': len({r['dish_id'] for r in part}),
        'dates': sorted({r['date_group'] for r in part}),
        'class_counts': dict(Counter(r['class_key'] for r in part)),
    } for split, part in by_split.items()}


def export(output):
    torch.set_num_threads(4)
    pilot, cached, dataset_fingerprint, rgb_archive = existing_rows()
    external, frames, rank_provenance = heldout_rows()
    coverage = check_splits(pilot + external)
    assert dataset_fingerprint == rank_provenance['pilot_fingerprint']
    encoded, encoder_hashes = encode_rgb(frames)
    external_rgb = np.stack([encoded[row['dish_id']][:RGB_WIDTH].numpy() for row in external])
    features = np.concatenate((cached, external_rgb))
    rows = [
        {**{key: row[key] for key in FIELDS},
         **{key: row[key] for key in ('source_index', 'target_ingredient_id', 'pair_id', 'pair_side') if key in row}}
        for row in pilot + external
    ]
    assert features.shape == (len(rows), RGB_WIDTH) and np.isfinite(features).all()
    assert features.dtype == np.float32 and np.array_equal(features[:len(pilot)], cached)
    output.mkdir(parents=True, exist_ok=True)
    archive, row_path = output / 'features.npz', output / 'rows.json'
    write_archive(archive, {'sample_ids': np.array([r['sample_id'] for r in rows]), 'full_rgb': features})
    sources = (REGIONS, COVERAGE, RANKING, rgb_archive, BASELINE / 'config.json')
    protocol = {
        'rows': rows, 'dataset_fingerprint': dataset_fingerprint, 'coverage': coverage,
        'independent_holdout_note': 'Held-out dates are distinct from train/val and from each other; these holdouts were already used in earlier experiments.',
        'sources_sha256': {path.as_posix(): sha256(path) for path in sources},
        'rgb_features_sha256': sha256(archive),
        'official_test_evaluations': 0,
    }
    protocol['fingerprint'] = fingerprint(protocol)
    atomic_json(row_path, protocol)
    audit = {
        'output_sha256': sha256(archive), 'rows_sha256': sha256(row_path),
        'source_sha256': sha256(Path(__file__)), 'shape': list(features.shape), 'dtype': str(features.dtype),
        'coverage': coverage, 'unique_dishes': len({r['dish_id'] for r in rows}),
        'pilot_features': 'Exact historical cached full-image features for all 91 pilot rows.',
        'external_features': 'Locally cached ViT-B/16 and ResNet18, frozen eval, CPU, same full-image letterbox preprocessing.',
        'torch_version': str(torch.__version__), 'encoder_checkpoint_sha256': encoder_hashes,
        'external_rank_provenance': rank_provenance, 'contains_masks': False, 'official_test_evaluations': 0,
    }
    atomic_json(output / 'feature-audit.json', audit)
    print(f'Exported {len(rows)} full-image feature rows ({RGB_WIDTH} dimensions) into {output}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    export(parser.parse_args().output)
