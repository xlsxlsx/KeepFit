"""Paired Nutrition5k gram regression with an optional foreground-mask arm.

Run with no arguments for the full-image RGB baseline. After mask review,
rerun with --mask-dir pointing to the audited original-resolution binary masks.
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, ViT_B_16_Weights

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, restore_random_state, seed_everything, sha256
from .compare_frozen_students import load_backbones, state_hash
from .compare_subset import save_csv
from .dataset import image_tensor
from .generalization_controls import SmallHeadNet, budget_batches
from .nutrition5k_pilot import SEEDS, regression
from .nutrition5k_pilot_data import OUT, ROOT
from .stability_study import log

RUN = Path('models/portionnet/runs/nutrition5k-weight-foreground-v1')
PILOT = Path('models/portionnet/runs/nutrition5k-pilot-v1')
EPOCHS = 50


def metrics(prediction, truth):
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    assert np.isfinite(error).all()
    return {'n': len(error), 'mae_g': float(np.abs(error).mean()),
            'rmse_g': float(np.sqrt(np.square(error).mean())), 'bias_g': float(error.mean())}


def group_metrics(prediction, truth, groups):
    return {str(group): metrics(prediction[groups == group], truth[groups == group])
            for group in sorted(set(groups))}


def background_preserving_transform(image, mask_path, background_retention):
    """Keep image geometry fixed while attenuating pixels outside the mask."""
    reason = 'missing'
    foreground_fraction = None
    if mask_path.is_file():
        try:
            with Image.open(mask_path) as encoded:
                mask = np.array(encoded)
            reason = 'unexpected_size_or_channels'
            if mask.shape == (image.height, image.width):
                unique = set(np.unique(mask).tolist())
                reason = 'not_binary'
                if unique <= {0, 1} or unique <= {0, 255}:
                    foreground_fraction = float(np.count_nonzero(mask) / mask.size)
                    reason = 'empty_mask' if not foreground_fraction else None
                    if reason is None:
                        rgb = np.asarray(image)
                        background = np.rint(rgb * background_retention).astype(np.uint8)
                        masked = np.where(mask[..., None] > 0, rgb, background)
                        return image_tensor(Image.fromarray(masked)), foreground_fraction, None
        except (OSError, ValueError):
            reason = 'invalid_file'
    return image_tensor(image), foreground_fraction, reason


def masked_features(dataset, mask_dir, device, background_retention, donor_ids=None):
    images = []
    audit = []
    for row in dataset['rows']:
        dish_id = row['dish_id']
        rgb_path = ROOT / 'imagery' / dish_id / 'rgb.png'
        mask_id = dish_id if donor_ids is None else donor_ids[dish_id]
        mask_path = mask_dir / f'{mask_id}.png'
        with Image.open(rgb_path) as source:
            tensor, fraction, fallback = background_preserving_transform(source.convert('RGB'), mask_path, background_retention)
        images.append(tensor)
        audit.append({'dish_id': dish_id, 'split': row['split'], 'mask_sha256': sha256(mask_path) if mask_path.is_file() else None,
                      'foreground_fraction': fraction, 'whole_rgb_fallback': fallback})
        if donor_ids is not None:
            audit[-1]['donor_dish_id'] = mask_id
    if all(row['whole_rgb_fallback'] for row in audit):
        raise ValueError('No usable binary masks. The masked arm would duplicate whole RGB.')

    feature_manifest = {'mask_directory': str(mask_dir.resolve()), 'dataset_sha256': dataset['fingerprint'],
                        'preprocessing': 'multiply original 8-bit RGB outside mask by retention factor and round, keep original canvas and same 224px letterbox',
                        'background_retention': background_retention,
                        'rows': audit}
    prefix = 'masked' if donor_ids is None else 'shuffled'
    manifest_path = RUN / f'{prefix}-inputs.json'
    feature_path = RUN / f'{prefix}-features.npy'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous['inputs'] != feature_manifest or sha256(feature_path) != previous['feature_sha256']:
            raise ValueError('Mask sources or cached features changed. Use a new experiment path.')
        return np.load(feature_path, allow_pickle=False), audit

    weights = {'vit': ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
               'resnet': ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    extractor = SmallHeadNet(92)
    load_backbones(extractor, weights)
    extractor.to(device).eval()
    with torch.inference_mode():
        features = np.concatenate([extractor.encode(torch.stack(images[i:i + 16]).to(device)).cpu().numpy()
                                   for i in range(0, len(images), 16)])
    temp_path = RUN / f'{prefix}-features.part.npy'
    np.save(temp_path, features, allow_pickle=False)
    temp_path.replace(feature_path)
    atomic_json(manifest_path, {'inputs': feature_manifest, 'feature_sha256': sha256(feature_path)})
    return features, audit


def area_rank_donors(dataset, mask_audit):
    """Use the same area rank on the next capture date within the same split."""
    areas = {r['dish_id']: r['foreground_fraction'] for r in mask_audit}
    assert len(areas) == 120 and all(area is not None and area > 0 for area in areas.values())
    assignments = []
    for split in ('train', 'val'):
        days = sorted({r['date_group'] for r in dataset['rows'] if r['split'] == split})
        ranks = {
            date: sorted((r['dish_id'] for r in dataset['rows'] if r['split'] == split and r['date_group'] == date),
                         key=lambda dish: (areas[dish], dish))
            for date in days
        }
        assert len(days) >= 2 and all(len(ranks[date]) == 10 for date in days)
        for date, donor_date in zip(days, days[1:] + days[:1]):
            for rank, (dish, donor) in enumerate(zip(ranks[date], ranks[donor_date]), 1):
                assignments.append({'split': split, 'date_group': date, 'dish_id': dish, 'area_rank': rank,
                                    'original_mask_area': areas[dish], 'donor_date_group': donor_date,
                                    'donor_dish_id': donor, 'donor_mask_area': areas[donor],
                                    'absolute_area_difference': abs(areas[dish] - areas[donor])})
    donors = {row['dish_id']: row['donor_dish_id'] for row in assignments}
    assert len(assignments) == len(donors) == 120 and set(donors) == set(donors.values())
    assert all(r['dish_id'] != r['donor_dish_id'] and r['date_group'] != r['donor_date_group'] for r in assignments)
    return donors, assignments


def trial(data, features, arm, seed, config, reference_mae, bin_edges):
    folder = RUN / f'{arm}-seed{seed}'
    folder.mkdir(exist_ok=True)
    initial_config = {'protocol': config, 'arm': arm, 'seed': seed,
                      'features_sha256': state_hash({'features': features.cpu()})}
    stamp = fingerprint(initial_config)
    final_path = folder / 'summary.json'
    if final_path.exists():
        result = json.loads(final_path.read_text())
        assert result['protocol_sha256'] == stamp
        return result

    train = [i for i, row in enumerate(data['rows']) if row['split'] == 'train']
    val = [i for i, row in enumerate(data['rows']) if row['split'] == 'val']
    mass_idx = data['targets'].index('mass_g')
    truth = np.array([row['targets'][mass_idx] for row in data['rows']], dtype=np.float64)
    log_mass = torch.log1p(torch.from_numpy(truth.astype(np.float32)).to(features.device))
    seed_everything(seed)
    head = nn.Sequential(nn.Linear(1280, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1), nn.Softplus()).to(features.device)
    initialization = state_hash(head.state_dict())
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    history, orders, start, best = [], [], 0, float('inf')
    last = folder / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location=features.device, weights_only=True)
        assert saved['protocol_sha256'] == stamp
        head.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        restore_random_state(saved['rng'])
        history, orders, start, best = saved['history'], saved['orders'], saved['epoch'], saved['best_mae_g']

    for epoch in range(start, EPOCHS):
        head.train()
        batches = list(budget_batches(train, len(train), seed + epoch))
        order = [i for batch in batches for i in batch]
        assert len(order) == len(train) and set(order) == set(train)
        orders.append(order)
        losses = []
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = regression(head(features[batch]).squeeze(1), log_mass[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        head.eval()
        with torch.inference_mode():
            prediction = torch.expm1(head(features).squeeze(1)).cpu().numpy()
        val_metrics = metrics(prediction[val], truth[val])
        history.append({'epoch': epoch + 1, 'loss': float(np.mean(losses)),
                        'train': metrics(prediction[train], truth[train]), 'val': val_metrics})
        improved = val_metrics['mae_g'] < best
        best = min(best, val_metrics['mae_g'])
        saved = {'model': head.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': random_state(),
                 'epoch': epoch + 1, 'best_mae_g': best, 'history': history, 'orders': orders,
                 'protocol_sha256': stamp}
        if improved:
            atomic_checkpoint(folder / 'best.pt', saved)
        atomic_checkpoint(last, saved)
        if (epoch + 1) % 10 == 0:
            log(f'Nutrition5k 重量单任务 {arm}/种子{seed} 完成 {epoch + 1}/{EPOCHS} 轮，最佳验证 MAE {best:.2f} g。')

    saved = torch.load(folder / 'best.pt', map_location=features.device, weights_only=True)
    head.load_state_dict(saved['model'])
    head.eval()
    with torch.inference_mode():
        prediction = torch.expm1(head(features).squeeze(1)).cpu().numpy()
    selected = metrics(prediction[val], truth[val])
    assert selected['mae_g'] == best
    dates = np.array([data['rows'][i]['date_group'] for i in val])
    bins = np.array([f'Q{i}' for i in np.digitize(truth[val], bin_edges, right=True) + 1])
    result = {'arm': arm, 'seed': seed, 'best_epoch': saved['epoch'], 'protocol_sha256': stamp,
              'initial_sha256': initialization, 'order_sha256': fingerprint(orders),
              'train': metrics(prediction[train], truth[train]), 'val': selected,
              'mae_relative_to_train_median_predictor': selected['mae_g'] / reference_mae,
              'val_by_date': group_metrics(prediction[val], truth[val], dates),
              'val_by_mass_quartile': group_metrics(prediction[val], truth[val], bins)}
    atomic_json(folder / 'history.json', history)

    for name, indices in (('train', train), ('val', val)):
        path = folder / f'{name}-predictions.csv'
        save_csv(path, [{'dish_id': data['rows'][i]['dish_id'], 'date_group': data['rows'][i]['date_group'],
                         'mass_g': float(prediction[i]), 'true_mass_g': truth[i]} for i in indices])
        with path.open(newline='') as stream:
            reread = list(csv.DictReader(stream))
        assert len(reread) == len(indices)
        recalculated = metrics([float(row['mass_g']) for row in reread], [float(row['true_mass_g']) for row in reread])
        assert recalculated == result[name]

    atomic_json(final_path, result)
    return result


def run(mask_dir, background_retention, shuffled_control=False):
    torch.set_num_threads(8)
    os.environ.setdefault('TORCH_HOME', str(Path('.cache/portionnet-weights').resolve()))
    RUN.mkdir(parents=True, exist_ok=True)
    dataset = json.loads((OUT / 'dataset.json').read_text())
    assert dataset['fingerprint'] == fingerprint({k: v for k, v in dataset.items() if k != 'fingerprint'})
    date_sets = {split: {row['date_group'] for row in dataset['rows'] if row['split'] == split} for split in ('train', 'val')}
    assert set(row['split'] for row in dataset['rows']) == {'train', 'val'}
    assert not date_sets['train'] & date_sets['val']
    assert len({row['dish_id'] for row in dataset['rows']}) == len(dataset['rows']) == 120
    source_audit = json.loads((OUT / 'image-depth-audit.json').read_text())
    for row in source_audit:
        assert sha256(ROOT / 'imagery' / row['dish_id'] / 'rgb.png') == row['rgb_sha256']
    rgb_cache = PILOT / 'rgb-features.npy'
    source_config = json.loads((PILOT / 'config.json').read_text())
    assert source_config['data_fingerprint'] == dataset['fingerprint']
    assert source_config['rgb_sha256'] == sha256(rgb_cache)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = {'date': '2026-11-18', 'dataset_sha256': dataset['fingerprint'], 'source_rgb_sha256': sha256(rgb_cache),
              'official_test_evaluations': 0, 'split': '90 train/30 validation, no UTC date overlap',
              'backbones': 'ViT-B/16 + ResNet18, official pretrained ImageNet1K V1, frozen',
              'head': '1280->128->128->1, ReLU and output Softplus', 'loss': 'L1+Huber(.5) on log1p(mass g)',
              'optimizer': 'AdamW .001 lr, .01 weight decay, gradient norm clipped to 1',
              'epochs': EPOCHS, 'batch_size': 16, 'seeds': list(SEEDS), 'checkpoint_selection': 'minimum validation mass MAE in g',
              'mask_fallback': 'whole RGB on unreadable, missing, empty, nonbinary or wrong-shaped file',
              'source_sha256': sha256(Path(__file__)), 'torch': torch.__version__, 'device': str(device)}
    path = RUN / 'config.json'
    if path.exists():
        full_config = json.loads(path.read_text())
        # Masks were added after the whole-image runs. Keep those original
        # signatures and require their completed runs when replaying a reference.
        assert {k: v for k, v in full_config.items() if k != 'source_sha256'} == {
            k: v for k, v in config.items() if k != 'source_sha256'}
        if full_config['source_sha256'] != config['source_sha256']:
            assert all((RUN / f'full_rgb-seed{seed}' / 'summary.json').is_file() for seed in SEEDS)
    else:
        full_config = config
        atomic_json(path, config)

    idx = dataset['targets'].index('mass_g')
    train_masses = np.array([r['targets'][idx] for r in dataset['rows'] if r['split'] == 'train'])
    val_masses = np.array([r['targets'][idx] for r in dataset['rows'] if r['split'] == 'val'])
    assert len(train_masses) == 90 and len(val_masses) == 30
    cutoffs = np.quantile(train_masses, [.25, .5, .75])
    median = float(np.median(train_masses))
    reference = metrics(np.full(len(val_masses), median), val_masses)
    arms = {'full_rgb': np.load(rgb_cache, allow_pickle=False)}
    protocols = {'full_rgb': full_config}
    audit = []
    shuffled_audit = []
    assignments = []
    if mask_dir is not None:
        arms['masked_rgb'], audit = masked_features(dataset, mask_dir, device, background_retention)
        protocols['masked_rgb'] = dict(config, background_retention=background_retention)
        mask_protocol_path = RUN / 'mask-protocol.json'
        if mask_protocol_path.exists():
            prior = json.loads(mask_protocol_path.read_text())
            assert {k: v for k, v in prior.items() if k != 'source_sha256'} == {
                k: v for k, v in protocols['masked_rgb'].items() if k != 'source_sha256'}
            if prior['source_sha256'] != config['source_sha256']:
                assert all((RUN / f'masked_rgb-seed{seed}' / 'summary.json').is_file() for seed in SEEDS)
            protocols['masked_rgb'] = prior
        else:
            atomic_json(mask_protocol_path, protocols['masked_rgb'])

    if shuffled_control:
        assert mask_dir is not None and background_retention == .5 and not any(r['whole_rgb_fallback'] for r in audit)
        donors, assignments = area_rank_donors(dataset, audit)
        protocols['shuffled_rgb'] = dict(config, background_retention=background_retention,
                                        donor_rule='same area rank on next sorted UTC date, separately per split',
                                        donor_assignment_sha256=fingerprint(assignments))
        save_csv(RUN / 'shuffled-mask-assignments.csv', assignments)
        atomic_json(RUN / 'shuffled-mask-protocol.json', protocols['shuffled_rgb'])
        arms['shuffled_rgb'], shuffled_audit = masked_features(dataset, mask_dir, device, background_retention, donors)
        assert not any(r['whole_rgb_fallback'] for r in shuffled_audit)

    records = {}
    for arm, values in arms.items():
        assert values.shape == (120, 1280) and np.isfinite(values).all()
        features = torch.tensor(values, device=device)
        records[arm] = [trial(dataset, features, arm, seed, protocols[arm], reference['mae_g'], cutoffs) for seed in SEEDS]
    paired = []
    if mask_dir is not None:
        for full, masked in zip(records['full_rgb'], records['masked_rgb']):
            assert full['seed'] == masked['seed'] and full['order_sha256'] == masked['order_sha256']
            assert full['initial_sha256'] == masked['initial_sha256']
            paired.append({'seed': full['seed'], 'masked_minus_full_mae_g': masked['val']['mae_g'] - full['val']['mae_g'],
                           'masked_minus_full_rmse_g': masked['val']['rmse_g'] - full['val']['rmse_g']})
    shuffled_comparisons = []
    if shuffled_control:
        for full, masked, shuffled in zip(records['full_rgb'], records['masked_rgb'], records['shuffled_rgb']):
            assert full['seed'] == shuffled['seed'] and full['order_sha256'] == shuffled['order_sha256']
            assert full['initial_sha256'] == shuffled['initial_sha256']
            shuffled_comparisons.append({'seed': full['seed'],
                                         'shuffled_minus_full_mae_g': shuffled['val']['mae_g'] - full['val']['mae_g'],
                                         'masked_minus_shuffled_mae_g': masked['val']['mae_g'] - shuffled['val']['mae_g']})
    summary = {'runs': records, 'paired': paired, 'val_mean_by_arm': {
        arm: {metric: float(np.mean([run['val'][metric] for run in runs])) for metric in ('mae_g', 'rmse_g', 'bias_g')}
        for arm, runs in records.items()}, 'train_median_g': median, 'validation_train_median_predictor': reference,
        'train_mass_quartiles_g': cutoffs.tolist(), 'mask_fallbacks': [r for r in audit if r['whole_rgb_fallback']],
        'background_retention': background_retention if mask_dir is not None else None,
        'evaluation_scope': 'exploratory use of the existing 3 validation dates', 'official_test_evaluations': 0,
        'verification': {'raw_rgb_sha256_match': True, 'source_rgb_cache_sha256_match': True,
                         'date_split_has_no_overlap': True, 'saved_prediction_metrics_recomputed': True,
                         'paired_initialization_and_order_checked': bool(paired)}}
    result_path = RUN / ('summary.json' if mask_dir is not None else 'whole-rgb-summary.json')
    if shuffled_control:
        result_path = RUN / 'shuffled-area-control-summary.json'
        summary['shuffled_paired_comparisons'] = shuffled_comparisons
        summary['area_difference'] = {
            split: {f'{name}_absolute_fraction': float(function([r['absolute_area_difference'] for r in assignments if r['split'] == split]))
                    for name, function in (('median', np.median), ('mean', np.mean), ('max', np.max))}
            for split in ('train', 'val')
        }
        summary['shuffle_verification'] = {'assigned_each_donor_once': True, 'donors_never_cross_split': True,
                                           'donor_date_always_different': True, 'shuffled_fallbacks': 0}
    atomic_json(result_path, summary)
    print(json.dumps({'output': str(result_path), 'means': summary['val_mean_by_arm'], 'train_median_predictor': reference,
                      'fallbacks': len(summary['mask_fallbacks'])}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mask-dir', type=Path)
    parser.add_argument('--background-retention', type=float, default=0.0)
    parser.add_argument('--shuffled-control', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.background_retention <= 1:
        parser.error('--background-retention must be between 0 and 1.')
    if args.shuffled_control and (args.mask_dir is None or args.background_retention != .5):
        parser.error('--shuffled-control requires --mask-dir and --background-retention 0.5.')
    run(args.mask_dir, args.background_retention, args.shuffled_control)
