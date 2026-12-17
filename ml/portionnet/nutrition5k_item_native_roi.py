"""Ablate item pooling on frozen, spatially aligned full-image RGB features."""

import argparse
import csv
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .common import atomic_json, fingerprint, read_json, sha256
from .compare_subset import save_csv
from .nutrition5k_item_region_ablation import (
    CLASS_INDEX, EPOCHS, MANIFEST as REGIONS, REPORT_EPOCHS, RUN as LEGACY_RUN,
    encode_regions, fit, load_cohort,
)
from . import nutrition5k_item_spatial_features as spatial_extractor
from .nutrition5k_item_weight import CLASSES, RGB_RUN, SEEDS, head
from .nutrition5k_pilot_data import ROOT
from .nutrition5k_unchanged_pairs import source_snapshots
from .stability_study import log


DATA = Path('research/portionnet/item-native-roi-v1/spatial-features.npz')
RUN = Path('models/portionnet/runs/nutrition5k-item-native-roi-v1')
COVERAGE_MANIFEST = Path('research/portionnet/item-portion-coverage-v1/manifest.json')
ARMS = ('whole_rgb', 'whole_rgb_plus_roi', 'whole_rgb_area', 'whole_rgb_native', 'whole_rgb_native_shifted')
REPLAY = ARMS[:2]
WIDTH = 1280


def feature_rows(path, rows, device):
    with np.load(path, allow_pickle=False) as spatial:
        ids = spatial['sample_ids'].tolist()
        assert len(ids) == len(set(ids)) == len(rows)
        assert set(ids) == {row['sample_id'] for row in rows}
        index_by_id = {key: i for i, key in enumerate(ids)}
        indices = [index_by_id[row['sample_id']] for row in rows]
        arrays = [spatial[key][indices] for key in ('whole', 'native', 'shuffled', 'native_area')]
    whole, native, shifted, area = (torch.as_tensor(value, dtype=torch.float32, device=device) for value in arrays)
    assert all(torch.isfinite(value).all() for value in (whole, native, shifted, area))
    assert whole.shape == native.shape == shifted.shape == (len(rows), WIDTH)
    assert area.numel() == len(rows) and ((area > 0) & (area < 1)).all()
    return whole, native, shifted, area.reshape(-1, 1)


def verify_feature_sources(path, manifest, rows):
    audit_path = spatial_extractor.audit_path(path)
    audit = read_json(audit_path)
    assert audit['output_sha256'] == sha256(path) and audit['source_manifest_sha256'] == sha256(manifest)
    assert audit['implementation_sha256'] == sha256(Path(spatial_extractor.__file__))
    assert audit['same_batch_whole_forward_max_abs_difference'] <= 1e-5
    sources = {row['sample_id']: row for row in audit['inputs']}
    assert len(audit['inputs']) == len(sources) == len(rows)
    for row in rows:
        source = sources[row['sample_id']]
        assert all(source[key] == row[key] for key in ('dish_id', 'rgb_sha256', 'mask_sha256', 'plate_mask_sha256'))
    return sha256(audit_path)


def joined_inputs(whole, crop, native, shifted, area):
    blank = torch.zeros_like(crop)
    zero_area = torch.zeros_like(area)
    local = (blank, crop, blank, native, shifted)
    scale = (zero_area, zero_area, area, area, area)
    return {arm: torch.cat((whole, region, footprint), dim=1)
            for arm, region, footprint in zip(ARMS, local, scale, strict=True)}


def check_replay(run, stamp):
    audit = {}
    for arm in REPLAY:
        audit[arm] = {}
        for seed in SEEDS:
            checkpoint = f'{arm}-seed{seed}.pt'
            old = torch.load(LEGACY_RUN / checkpoint, map_location='cpu', weights_only=True)
            new = torch.load(run / checkpoint, map_location='cpu', weights_only=True)
            assert new['config_fingerprint'] == stamp
            assert new['training_class_medians_g'] == old['training_class_medians_g']
            assert torch.equal(new['mean'], old['mean']) and torch.equal(new['scale'], old['scale'])
            delta = max(float((value - old['weight'][name]).abs().max())
                        for name, value in new['weight'].items())
            assert delta == 0., (arm, seed, delta)
            audit[arm][str(seed)] = delta
    return audit


def verify_csv(run, rows, metrics):
    with (run / 'checkpoint-predictions.csv').open(encoding='utf-8', newline='') as file:
        predictions = list(csv.DictReader(file))
    expected_count = len(ARMS) * len(SEEDS) * len(REPORT_EPOCHS) * len(rows)
    assert len(predictions) == expected_count
    assert len({(r['arm'], r['seed'], r['epoch'], r['sample_id']) for r in predictions}) == expected_count
    final = [r for r in metrics if r['split'] == 'val' and r['group'] == 'all' and r['epoch'] == EPOCHS]
    reference_ids = {r['sample_id'] for r in rows if r['split'] == 'val'}
    for row in final:
        selected = [r for r in predictions if (r['arm'], r['seed'], r['epoch'], r['split'])
                    == (row['arm'], str(row['seed']), str(EPOCHS), 'val')]
        assert {r['sample_id'] for r in selected} == reference_ids
        errors = [float(r['prediction_g']) - float(r['true_g']) for r in selected]
        assert math.isclose(mean(map(abs, errors)), row['mae_g'], abs_tol=1e-8)
        assert math.isclose(mean(errors), row['bias_g'], abs_tol=1e-8)
    return expected_count, final


def train(args, device):
    rows, excluded, dataset_hash = load_cohort(REGIONS)
    reference = read_json(LEGACY_RUN / 'config.json')
    legacy_summary = read_json(LEGACY_RUN / 'summary.json')
    assert not excluded and reference['rows'] == rows
    assert reference['dataset_fingerprint'] == dataset_hash
    splits = {split: [i for i, r in enumerate(rows) if r['split'] == split] for split in ('train', 'val')}
    rgb_cache = RGB_RUN / 'rgb-features.npy'
    crop_cache = LEGACY_RUN / 'roi-features.npy'
    rgb_hash, crop_hash = sha256(rgb_cache), sha256(crop_cache)
    assert rgb_hash == reference['rgb_cache_sha256'] and crop_hash == legacy_summary['roi_cache_sha256']
    whole = torch.from_numpy(np.load(rgb_cache, allow_pickle=False)).to(device)
    full_rgb = whole[[r['source_index'] for r in rows]]
    crop = torch.from_numpy(np.load(crop_cache, allow_pickle=False)).to(device)
    feature_audit_sha256 = verify_feature_sources(args.features, REGIONS, rows)
    spatial_whole, native, shifted, area = feature_rows(args.features, rows, device)
    difference = (spatial_whole - full_rgb).abs()
    minimum_cosine = float(torch.nn.functional.cosine_similarity(spatial_whole, full_rgb).min())
    # The archived cache used a different batch layout. Same-batch exactness is verified in the extractor audit.
    assert minimum_cosine >= .99999 and float(difference.mean()) < .0002
    mask_area = torch.tensor([r['image_area_fraction'] for r in rows], dtype=area.dtype, device=device)
    torch.testing.assert_close(area[:, 0], mask_area, rtol=0., atol=1e-7)
    assert crop.shape == native.shape and torch.isfinite(crop).all()
    inputs = joined_inputs(full_rgb, crop, native, shifted, area)
    config = {
        'runs': list(ARMS), 'epochs': EPOCHS, 'report_epochs': list(REPORT_EPOCHS), 'seeds': list(SEEDS),
        'dataset_fingerprint': dataset_hash, 'manifest_sha256': sha256(REGIONS),
        'spatial_features_sha256': sha256(args.features), 'source_sha256': sha256(Path(__file__)),
        'spatial_feature_audit_sha256': feature_audit_sha256,
        'legacy_config_sha256': sha256(LEGACY_RUN / 'config.json'),
        'rgb_cache_sha256': rgb_hash, 'crop_cache_sha256': crop_hash,
        'archive_global_rgb_max_abs_difference': float(difference.max()),
        'archive_global_rgb_mean_abs_difference': float(difference.mean()),
        'archive_global_rgb_minimum_cosine': minimum_cosine,
        'official_test_evaluations': 0, 'rows': rows, 'device': str(device),
        'held_fixed': 'same images, reviewed class and mask, loss, train date split, normalization protocol, head width and budget',
        'local_feature': 'same full-frame image pass, area-weighted pooling over original-coordinate ViT and ResNet grids',
        'area': 'reviewed food-mask pixel count / original full-frame pixel count (shared by area/native/shifted)',
        'primary': 'fixed-epoch-50 development item MAE and improvement over whole, area-only, and shifted ROI',
        'promotion_gate': 'native improves mean MAE and at least two paired seeds against whole, area and shifted; corroborate with date-held-out diagnostics',
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', config)
    stamp = fingerprint(config)
    grams = np.array([r['weight_g'] for r in rows])
    classes = np.array([CLASS_INDEX[r['class_key']] for r in rows])
    tables = [[], [], []]
    paired = {}
    log(f'整图特征图逐项估重开始，使用 {len(splits["train"])} 项训练、{len(splits["val"])} 项开发验证，共五组。')
    for seed in SEEDS:
        for arm in ARMS:
            metrics, classes_by_epoch, predictions, audit = fit(
                args.run, arm, seed, inputs[arm], rows, splits, grams, classes, stamp)
            assert paired.setdefault(str(seed), audit) == audit
            for destination, source in zip(tables, (metrics, classes_by_epoch, predictions), strict=True):
                destination.extend(source)
    for name, table in zip(('epoch-metrics.csv', 'class-epoch-metrics.csv', 'checkpoint-predictions.csv'), tables, strict=True):
        save_csv(args.run / name, table)
    verified, final = verify_csv(args.run, rows, tables[0])
    atomic_json(args.run / 'summary.json', {
        'verified_predictions': verified, 'official_test_evaluations': 0, 'paired_initialization_and_batches': paired,
        'replayed_checkpoint_max_parameter_delta': check_replay(args.run, stamp),
        'archive_global_rgb_max_abs_difference': float(difference.max()), 'fixed_epoch_validation': final,
    })


def load_external(path, config):
    manifest = read_json(path)
    if 'fingerprint' in manifest:
        stored = manifest.pop('fingerprint')
        assert fingerprint(manifest) == stored
    coverage = read_json(COVERAGE_MANIFEST)
    assert coverage['fingerprint'] == fingerprint({key: value for key, value in coverage.items() if key != 'fingerprint'})
    holdout = {row['dish_id']: row for row in coverage['rows'] if row['role'] == 'holdout'}
    rows = manifest['rows']
    subjects = {r['dish_id'] for r in rows}
    assert subjects <= holdout.keys() and len(rows) == len(subjects) > 0
    assert not {r['date_group'] for r in rows} & {r['date_group'] for r in config['rows']}
    training_ids = set((ROOT / 'depth_train_ids.txt').read_text().split())
    test_ids = set((ROOT / 'depth_test_ids.txt').read_text().split()) | set((ROOT / 'rgb_test_ids.txt').read_text().split())
    assert subjects <= training_ids and not subjects & test_ids
    _, source = source_snapshots(subjects)
    ids_by_class = {key: [f'ingr_{i:010d}' for i in ids] for key, _, ids in CLASSES}
    for r in rows:
        original = holdout[r['dish_id']]
        for key in ('class_key', 'date_group', 'rgb_sha256', 'weight_g'):
            assert r[key] == original[key]
        ingredients = source[r['dish_id']][1]
        measured = sum(float(ingredients[i][1]) for i in ids_by_class[r['class_key']] if i in ingredients)
        assert math.isclose(measured, r['weight_g'], abs_tol=1e-6)
        for field in ('rgb', 'mask', 'plate_mask'):
            assert sha256(r[f'{field}_path']) == r[f'{field}_sha256']
    return rows


def evaluate(args, device):
    config = read_json(args.run / 'config.json')
    assert (tuple(config['runs']), config['epochs'], tuple(config['seeds'])) == (ARMS, EPOCHS, SEEDS)
    assert (args.run / 'summary.json').is_file()
    rows = load_external(args.external_manifest, config)
    feature_audit_sha256 = verify_feature_sources(args.features, args.external_manifest, rows)
    whole, native, shifted, area = feature_rows(args.features, rows, device)
    crop_output = args.run / 'external-crop'
    crop_output.mkdir(exist_ok=True)
    crop = encode_regions(rows, device, crop_output)
    inputs = joined_inputs(whole, crop, native, shifted, area)
    label = torch.tensor([CLASS_INDEX[r['class_key']] for r in rows], device=device)
    stamp = fingerprint(config)
    by_class = {key: [r['weight_g'] for r in config['rows'] if r['split'] == 'train' and r['class_key'] == key]
                for key, _, _ in CLASSES}
    q3 = {key: float(np.quantile(weights, .75)) for key, weights in by_class.items()}
    predictions, checkpoint_hashes = [], {}
    for seed in SEEDS:
        for arm in ARMS:
            checkpoint = args.run / f'{arm}-seed{seed}.pt'
            stored = torch.load(checkpoint, map_location=device, weights_only=True)
            assert stored['config_fingerprint'] == stamp and (stored['epoch'], stored['arm'], stored['seed']) == (EPOCHS, arm, seed)
            checkpoint_hashes[checkpoint.name] = sha256(checkpoint)
            model = head(inputs[arm].shape[1]).to(device).eval()
            model.load_state_dict(stored['weight'])
            medians = [stored['training_class_medians_g'][r['class_key']] for r in rows]
            prior = torch.as_tensor(medians, device=device, dtype=inputs[arm].dtype).log1p()
            with torch.inference_mode():
                scaled = (inputs[arm] - stored['mean']) / stored['scale']
                residual = model(scaled).gather(1, label[:, None]).squeeze(1)
                estimates = torch.expm1(prior + residual).clamp_min(0).cpu().numpy()
            assert np.isfinite(estimates).all()
            for r, prediction, median in zip(rows, estimates, medians, strict=True):
                threshold, truth = q3[r['class_key']], r['weight_g']
                predictions.append({
                    'arm': arm, 'seed': seed, 'epoch': EPOCHS, 'split': 'external', 'sample_id': r['sample_id'],
                    'dish_id': r['dish_id'], 'date_group': r['date_group'], 'class_key': r['class_key'],
                    'true_g': truth, 'train_class_median_g': median, 'prediction_g': float(prediction),
                    'error_g': float(prediction) - truth, 'train_class_q3_g': threshold,
                    'above_train_class_q3': truth > threshold, 'plate_area_fraction': r['plate_area_fraction'],
                })
    save_csv(args.run / 'external-predictions.csv', predictions)
    atomic_json(args.run / 'external-evaluation.json', {
        'scope': 'Frozen known-class and reviewed masks. Off-pilot dates previously scored for coverage development.',
        'examples': len(rows), 'classes': dict(Counter(r['class_key'] for r in rows)),
        'dates': len({r['date_group'] for r in rows}), 'manifest_sha256': sha256(args.external_manifest),
        'feature_audit_sha256': feature_audit_sha256,
        'features_sha256': sha256(args.features), 'checkpoint_sha256': checkpoint_hashes,
        'predictions_sha256': sha256(args.run / 'external-predictions.csv'), 'official_test_evaluations': 0,
    })
    log(f'整图特征图冻结复核完成，额外 {len(rows)} 项、{len({r["date_group"] for r in rows})} 个采集日期。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--features', type=Path, default=DATA)
    parser.add_argument('--external-manifest', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    os.environ.setdefault('TORCH_HOME', str(Path('.cache/portionnet-weights').resolve()))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.external_manifest:
        evaluate(args, device)
    else:
        train(args, device)
