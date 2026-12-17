"""Per-food geometry teacher controls and cross-date RGB-only response distillation."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, seed_everything, sha256
from .compare_frozen_students import state_hash
from .compare_subset import save_csv
from .generalization_controls import budget_batches
from .nutrition5k_item_region_ablation import (
    CLASS_INDEX, EPOCHS, GRAM_COEFFICIENT, MANIFEST as REGIONS, REPORT_EPOCHS,
    load_cohort, per_split_metrics,
)
from .nutrition5k_item_weight import RGB_RUN, SEEDS, head
from .nutrition5k_item_weight_bias import BETA, individual_losses
from .stability_study import log


DATA = Path('research/portionnet/item-geometry-v1/geometry-descriptors.npz')
RUN = Path('models/portionnet/runs/nutrition5k-item-geometry-distill-v1')
TEACHERS = ('teacher_footprint', 'teacher_shuffled', 'teacher_geometry')
STUDENTS = ('whole_rgb', 'student_kd_footprint', 'student_kd_shuffled', 'student_kd_geometry')
KD = dict(zip(STUDENTS[1:], TEACHERS))
KD_WEIGHT = .25
REFERENCE_EGGS = frozenset(('dish_1567526845/egg_whites', 'dish_1567526888/egg_whites'))


def load_descriptors(path, geometry_mode):
    reviewed, unsupported, dataset_hash = load_cohort(REGIONS)
    assert not unsupported
    with np.load(path, allow_pickle=False) as values:
        ids = values['sample_ids'].tolist()
        geometry = values['geometry' if geometry_mode == 'plate' else 'raw_depth_fallback']
        footprint = values['rgb_control']
        eligible = values['eligible' if geometry_mode == 'plate' else 'raw_depth_eligible']
    assert len(set(ids)) == len(ids) == len(reviewed)
    assert set(ids) == {row['sample_id'] for row in reviewed}
    assert eligible.shape == (len(ids),) and eligible.dtype == bool
    assert geometry.shape[0] == footprint.shape[0] == len(ids)
    index = {key: i for i, key in enumerate(ids)}
    quality = [row for row in reviewed if eligible[index[row['sample_id']]]]
    class_train = {row['class_key'] for row in quality if row['split'] == 'train'}
    rows = [row for row in quality if row['class_key'] in class_train]
    included = {row['sample_id'] for row in rows}
    excluded = [row['sample_id'] for row in reviewed if row['sample_id'] not in included]
    order = [index[row['sample_id']] for row in rows]
    geom = geometry[order].astype(np.float32)
    foot = footprint[order].astype(np.float32)
    assert np.isfinite(geom).all() and np.isfinite(foot).all() and geom.ndim == foot.ndim == 2
    assert all(sum(row['split'] == split for row in rows) >= 2 for split in ('train', 'val'))
    return rows, geom, foot, excluded, dataset_hash


def shuffled_donors(rows, footprints, splits):
    result = list(range(len(rows)))
    rng = np.random.default_rng(31107)
    for split_indices in splits.values():
        order = sorted(split_indices, key=lambda i: (rows[i]['date_group'], rows[i]['dish_id'], rows[i]['class_key']))
        dishes, dates, classes = (np.array([rows[i][key] for i in order])
                                  for key in ('dish_id', 'date_group', 'class_key'))
        x = footprints[order]
        delta = np.abs(x[:, None, :] - x[None, :, :]) / x.std(axis=0).clip(min=.01)
        # Fixed priority: different dish, different date, same class, similar RGB footprint.
        cost = (1e6 * (dishes[:, None] == dishes) + 100 * (dates[:, None] == dates)
                + 10 * (classes[:, None] != classes) + np.minimum(delta.mean(axis=2), 9))
        ids = np.arange(len(order))
        donor = min((np.roll(ids, shift) for shift in range(1, len(order))),
                    key=lambda trial: cost[ids, trial].sum()).copy()
        # Improve the one-to-one assignment with deterministic two-way swaps.
        swaps = np.array(list(zip(*np.triu_indices(len(order), k=1))))
        for _ in range(12):
            for i, j in swaps[rng.permutation(len(swaps))]:
                a, b = donor[i], donor[j]
                if cost[i, b] + cost[j, a] < cost[i, a] + cost[j, b]:
                    donor[i], donor[j] = b, a
        assert not (dishes == dishes[donor]).any(), 'Each depth donor must be from a different photograph'
        assert sorted(donor.tolist()) == ids.tolist()
        for query, source in zip(order, donor):
            result[query] = order[source]
    return result


def replace_depth(footprint, geometry, donors, geometry_mode):
    null_geometry = geometry[donors].copy()
    if geometry_mode == 'plate':
        # Retain the recipient area in the volume proxy while breaking true item height.
        null_geometry[:, -1] = np.log1p(np.expm1(footprint[:, -1]) * null_geometry[:, 5])
    return null_geometry


def inputs_with_controls(rgb, footprint, geometry, donors, geometry_mode):
    device = rgb.device
    foot = torch.as_tensor(footprint, device=device, dtype=rgb.dtype)
    geom = torch.as_tensor(geometry, device=device, dtype=rgb.dtype)
    null_geom = torch.as_tensor(replace_depth(footprint, geometry, donors, geometry_mode),
                                device=device, dtype=rgb.dtype)
    zero_foot, zero_geom = torch.zeros_like(foot), torch.zeros_like(geom)
    pad = rgb.new_zeros((len(rgb), 1281 - foot.shape[1] - geom.shape[1]))
    return {
        'whole_rgb': torch.cat((rgb, zero_foot, zero_geom, pad), dim=1),
        'teacher_footprint': torch.cat((rgb, foot, zero_geom, pad), dim=1),
        'teacher_shuffled': torch.cat((rgb, foot, null_geom, pad), dim=1),
        'teacher_geometry': torch.cat((rgb, foot, geom, pad), dim=1),
    }


def fit(features, rows, train, evaluate, seed, soft_logs=None, trace=False):
    seed_everything(seed)
    device = features.device
    labels_np = np.array([CLASS_INDEX[row['class_key']] for row in rows])
    truth = np.array([row['weight_g'] for row in rows], dtype=np.float64)
    per_class = {c: truth[train][labels_np[train] == c] for c in sorted(set(labels_np[train]))}
    priors = np.array([np.median(per_class[c]) if c in per_class else 1. for c in labels_np])
    q3 = np.array([np.quantile(per_class[c], .75) if c in per_class else np.inf for c in labels_np])
    assert set(labels_np[evaluate]) <= per_class.keys()
    labels = torch.as_tensor(labels_np, device=device)
    grams = torch.as_tensor(truth, device=device, dtype=torch.float32)
    median_tensor = torch.as_tensor(priors, device=device, dtype=torch.float32)
    median_log = torch.log1p(median_tensor)
    center = features[train].mean(0)
    floor = torch.full_like(center, .001)
    floor[:1280] = .1
    scale = torch.maximum(features[train].std(0, unbiased=False), floor)
    x = (features - center) / scale
    targets = None if soft_logs is None else torch.as_tensor(soft_logs, dtype=torch.float32, device=device)
    model = head(x.shape[1]).to(device)
    torch.nn.init.zeros_(model[-1].weight)
    torch.nn.init.zeros_(model[-1].bias)
    initial = state_hash(model.state_dict()) if trace else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    ids = torch.arange(len(rows), device=device)
    split_rows = {'train': train, 'val': evaluate}
    curves, by_class, snapshots, batch_order = [], [], [], []

    def predict(index):
        return model(x[index]).gather(1, labels[index, None]).squeeze(1) + median_log[index]

    for epoch in range(1, EPOCHS + 1):
        model.train()
        batches = budget_batches(train, len(train), seed + epoch - 1)
        optimization, kd_values = [], []
        if trace:
            batch_order.append(batches)
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            pred = predict(batch)
            _, log_loss, gram_loss = individual_losses(pred, grams[batch], median_tensor[batch])
            total = (log_loss + GRAM_COEFFICIENT * gram_loss).mean()
            if targets is not None:
                teacher = targets[batch]
                usable = torch.isfinite(teacher)
                kd = F.smooth_l1_loss(pred[usable], teacher[usable], beta=BETA, reduction='sum') / len(batch)
                total = total + KD_WEIGHT * kd
                kd_values.append(float(kd.detach()))
            assert torch.isfinite(total)
            total.backward()
            optimizer.step()
            if trace:
                optimization.append(float(total.detach()))
        if not trace:
            continue
        model.eval()
        with torch.inference_mode():
            pred_log = predict(ids)
            values = tuple(x.cpu().numpy().astype(np.float64)
                           for x in individual_losses(pred_log, grams, median_tensor))
        assert all(np.isfinite(x).all() for x in values)
        for split, indices in split_rows.items():
            scores, classes = per_split_metrics(indices, values, labels_np, truth, priors, q3)
            for group, score in scores.items():
                score.setdefault('macro_class_mae_g', None)
                curves.append({'epoch': epoch, 'split': split, 'group': group, **score,
                               'optimization_loss': mean(optimization) if split == 'train' else None,
                               'kd_log_loss': mean(kd_values) if split == 'train' and kd_values else None})
            by_class.extend({'epoch': epoch, 'split': split, 'class_key': key, **score} for key, score in classes.items())
            if epoch in REPORT_EPOCHS:
                for i in indices:
                    row = rows[i]
                    snapshots.append({'epoch': epoch, 'split': split, 'sample_id': row['sample_id'],
                                      'class_key': row['class_key'], 'date_group': row['date_group'],
                                      'truth_g': truth[i], 'prediction_g': float(values[0][i]),
                                      'median_g': priors[i], 'q3_g': q3[i]})
    model.eval()
    with torch.inference_mode():
        logs = predict(evaluate).cpu().numpy()
    checkpoint = {'weight': model.state_dict(), 'mean': center.cpu(), 'scale': scale.cpu(),
                  'training_class_medians_g': {key: float(np.median(per_class[c]))
                                               for key, c in CLASS_INDEX.items() if c in per_class}}
    return logs, checkpoint, (curves, by_class, snapshots), (initial, fingerprint(batch_order))


def crossfit(rows, features, train, seed, shuffled_inputs=None):
    crossfold = np.full(len(rows), np.nan, dtype=np.float32)
    dates = sorted({rows[i]['date_group'] for i in train})
    folds = []
    for date in dates:
        other_dates = [i for i in train if rows[i]['date_group'] != date]
        class_support = {rows[i]['class_key'] for i in other_dates}
        day = [i for i in train if rows[i]['date_group'] == date]
        held = [i for i in day if rows[i]['class_key'] in class_support]
        if held:
            fold_features = features
            if shuffled_inputs is not None:
                footprint, geometry, mode = shuffled_inputs
                donors = shuffled_donors(rows, footprint, {'train': other_dates})
                std = footprint[other_dates].std(axis=0).clip(min=.01)
                for i in held:
                    donors[i] = min(other_dates, key=lambda j: (
                        rows[i]['class_key'] != rows[j]['class_key'],
                        np.abs((footprint[i] - footprint[j]) / std).mean(),
                        rows[j]['sample_id'],
                    ))
                assert set(donors[i] for i in other_dates + held) <= set(other_dates)
                shuffled = torch.as_tensor(replace_depth(footprint, geometry, donors, mode),
                                           device=features.device, dtype=features.dtype)
                fold_features = features.clone()
                offset = 1280 + footprint.shape[1]
                fold_features[:, offset:offset + geometry.shape[1]] = shuffled
            logs, _, _, _ = fit(fold_features, rows, other_dates, held, seed)
            crossfold[held] = logs
        folds.append({'held_date': date, 'train_items': len(other_dates), 'soft_items': len(held),
                      'unsupported_items': [rows[i]['sample_id'] for i in day if i not in held]})
    assert not np.isfinite(crossfold[[i for i in range(len(rows)) if i not in train]]).any()
    return crossfold, folds


def validation_summary(snapshots):
    final = [row for row in snapshots if row['split'] == 'val' and row['epoch'] == EPOCHS]
    error = np.array([row['prediction_g'] - row['truth_g'] for row in final])
    summary = {'n': len(final), 'mae_g': float(np.abs(error).mean()), 'bias_g': float(error.mean())}
    groups = {
        'large': [i for i, row in enumerate(final) if row['truth_g'] > row['q3_g']],
        'without_433g_pair': [i for i, row in enumerate(final) if row['sample_id'] not in REFERENCE_EGGS],
    }
    summary['per_date_mae_g'] = {
        date: float(np.abs(error[[row['date_group'] == date for row in final]]).mean())
        for date in sorted({row['date_group'] for row in final})
    }
    summary['macro_class_mae_g'] = mean(
        float(np.abs(error[[row['class_key'] == key for row in final]]).mean())
        for key in sorted({row['class_key'] for row in final})
    )
    for name, indices in groups.items():
        column = error[indices]
        summary[name] = {'n': len(indices), 'mae_g': float(np.abs(column).mean()) if len(column) else None,
                         'bias_g': float(column.mean()) if len(column) else None}
    return summary


def run(args):
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows, geometry, footprint, excluded, dataset_hash = load_descriptors(args.features, args.geometry_mode)
    splits = {split: [i for i, row in enumerate(rows) if row['split'] == split] for split in ('train', 'val')}
    donors = shuffled_donors(rows, footprint, splits)
    rgb_path = RGB_RUN / 'rgb-features.npy'
    rgb_hash = sha256(rgb_path)
    reference = read_json(RGB_RUN / 'config.json')
    assert rgb_hash == reference['rgb_sha256'] and dataset_hash == reference['data_fingerprint']
    rgb = torch.from_numpy(np.load(rgb_path, allow_pickle=False)).to(device)
    inputs = inputs_with_controls(rgb[[row['source_index'] for row in rows]], footprint, geometry, donors,
                                 args.geometry_mode)
    donor_checks = [
        {'sample_id': row['sample_id'], 'donor_id': rows[donors[i]]['sample_id'], 'split': row['split'],
         'same_date': row['date_group'] == rows[donors[i]]['date_group'],
         'same_class': row['class_key'] == rows[donors[i]]['class_key']}
        for i, row in enumerate(rows)
    ]
    arms = ('whole_rgb', *TEACHERS, *STUDENTS[1:])
    config = {
        'arms': dict.fromkeys(arms, True), 'student_arms': list(STUDENTS), 'teacher_arms': list(TEACHERS),
        'seeds': list(SEEDS), 'epochs': EPOCHS, 'dataset_fingerprint': dataset_hash,
        'rgb_sha256': rgb_hash, 'descriptor_sha256': sha256(args.features),
        'trainer_sha256': sha256(Path(__file__)), 'region_manifest_sha256': sha256(REGIONS),
        'geometry_mode': args.geometry_mode,
        'cohort': rows, 'excluded_samples': excluded, 'shuffled_donors': donor_checks,
        'official_test_evaluations': 0, 'device': str(device),
        'student_input': 'frozen full-frame RGB embedding and fixed zero padding; true category supplied for scoring',
        'teacher_inputs': 'whole RGB + monitored RGB item footprint + real or shuffled item depth (zero when absent)',
        'kd_loss': '0.25 * SmoothL1(student log1p grams, teacher log1p grams, beta=.2)',
        'crossfit': 'leave-one-training-date-out; train normalization and medians recomputed within fold',
        'shuffle_crossfit': 'training-fold donors only for both fold training and held-out training-date queries',
        'shuffle_proxy': 'recipient footprint area times donor mean height when plate-relative descriptors are used',
        'teacher_promotion_gate': 'validation paired MAE improves over RGB, footprint and shuffle for >=2/3 seeds each and means',
        'student_scope': 'Fixed exploratory arms run for diagnosis even if the teacher gate fails',
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', config)
    log(f'逐项几何蒸馏开始，使用质检后共同样本 {len(splits["train"])} 条训练、{len(splits["val"])} 条验证。')
    results = {arm: {} for arm in arms}
    full_tables = [[], [], []]
    crossfit_tables = []
    stamp = fingerprint(config)
    for seed in SEEDS:
        setup = None
        targets = {}
        for arm in arms:
            source = inputs[arm] if arm in inputs else inputs['whole_rgb']
            target = targets[KD[arm]] if arm in KD else None
            _, checkpoint, tables, paired = fit(source, rows, splits['train'], splits['val'], seed, target, trace=True)
            assert setup is None or setup == paired
            setup = paired
            for table, collected in zip(tables, full_tables):
                collected.extend({'arm': arm, 'seed': seed, **row} for row in table)
            results[arm][str(seed)] = validation_summary(tables[-1])
            atomic_checkpoint(args.run / f'{arm}-seed{seed}.pt', {
                **checkpoint, 'arm': arm, 'seed': seed, 'epoch': EPOCHS, 'config_fingerprint': stamp,
                'rgb_only': arm in STUDENTS,
            })
            log(f'逐项几何 {arm} 种子 {seed} 完成，验证 MAE {results[arm][str(seed)]["mae_g"]:.2f} g。')
            if arm in TEACHERS:
                shuffled = (footprint, geometry, args.geometry_mode) if arm == 'teacher_shuffled' else None
                soft, folds = crossfit(rows, source, splits['train'], seed, shuffled)
                targets[arm] = soft
                results[arm][str(seed)]['crossfit_folds'] = folds
                crossfit_tables.extend({'teacher': arm, 'seed': seed, 'sample_id': rows[i]['sample_id'],
                                        'date_group': rows[i]['date_group'], 'teacher_log1p_g': float(soft[i])}
                                       for i in splits['train'] if np.isfinite(soft[i]))
        masks = [np.isfinite(x) for x in targets.values()]
        assert masks and all(np.array_equal(masks[0], mask) for mask in masks)
    for name, table in zip(('epoch-metrics.csv', 'class-epoch-metrics.csv', 'checkpoint-predictions.csv'), full_tables):
        save_csv(args.run / name, table)
    save_csv(args.run / 'crossfit-teacher-targets.csv', crossfit_tables)
    with (args.run / 'checkpoint-predictions.csv').open(newline='', encoding='utf-8') as stream:
        restored = list(csv.DictReader(stream))
    for row in restored:
        row['epoch'] = int(row['epoch'])
        for key in ('truth_g', 'prediction_g', 'median_g', 'q3_g'):
            row[key] = float(row[key])
    assert len(restored) == len(rows) * len(arms) * len(SEEDS) * len(REPORT_EPOCHS)
    assert len(restored) == len({(x['arm'], x['seed'], x['epoch'], x['sample_id']) for x in restored})
    for arm in arms:
        for seed in SEEDS:
            prediction = [row for row in restored if row['arm'] == arm and int(row['seed']) == seed]
            assert validation_summary(prediction)['mae_g'] == results[arm][str(seed)]['mae_g']
    gate = {}
    for control in ('whole_rgb', 'teacher_footprint', 'teacher_shuffled'):
        gains = [results[control][str(seed)]['mae_g'] - results['teacher_geometry'][str(seed)]['mae_g'] for seed in SEEDS]
        gate[control] = {'mean_mae_reduction_g': mean(gains), 'improved_seeds': sum(gain > 0 for gain in gains)}
    atomic_json(args.run / 'summary.json', {
        'arms': results, 'teacher_gate': gate,
        'teacher_pass': all(x['mean_mae_reduction_g'] > 0 and x['improved_seeds'] >= 2 for x in gate.values()),
        'cohort': {split: {'items': len(ids), 'classes': dict(Counter(rows[i]['class_key'] for i in ids)),
                           'dates': len({rows[i]['date_group'] for i in ids})} for split, ids in splits.items()},
        'verified_saved_predictions': len(restored), 'verified_oof_targets': len(crossfit_tables),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=DATA)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--geometry-mode', choices=('plate', 'axial'), default='plate')
    run(parser.parse_args())
