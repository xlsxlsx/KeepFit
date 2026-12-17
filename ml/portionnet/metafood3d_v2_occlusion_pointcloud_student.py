"""Test complete 3D dimension supervision without additional images at inference."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_phase9_occlusion_consistency as precedent
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-occlusion-pointcloud-student-v1')
METHODS = ('direct', 'true-pointcloud', 'within-class-shuffle')
SEEDS = (7, 19)
STRENGTHS = (0., .125, .25, .50, 1.)
EPOCHS = 48


class Student(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.08),
                                     nn.Linear(96, 64), nn.LayerNorm(64), nn.GELU())
        self.dimensions = nn.Linear(64, 3)
        self.amounts = nn.Sequential(nn.Linear(67, 32), nn.GELU(), nn.Linear(32, 2))

    def forward(self, pixels):
        hidden = self.encoder(pixels)
        shape = self.dimensions(hidden)
        return self.amounts(torch.cat((hidden, shape), dim=-1)), shape


def signed_dimensions(data, ids):
    file = data.root / 'geometry.npz'
    digest = sha256(file)
    if read_json(data.root / 'dataset.json')['cache_sha256'][file.name] != digest:
        raise ValueError('Complete point clouds differ from the prepared data.')
    rows = data.view_indices[ids, 0] // VIEWS
    with np.load(file, allow_pickle=False) as cache:
        normalized = cache['points'][rows].astype(np.float64)
        extents = cache['extents'][rows].astype(np.float64)
    radius = np.median(extents / np.ptp(normalized, axis=1), axis=1)
    np.testing.assert_allclose(np.ptp(normalized * radius[:, None, None], axis=1), extents, rtol=1.e-5)
    principal = np.linalg.eigh(normalized.transpose(0, 2, 1) @ normalized)[1]
    dimensions = np.sort(np.ptp(normalized @ principal, axis=1), axis=1) * radius[:, None]
    return np.log(dimensions).astype(np.float32), digest


def project(fit, query):
    # Fit the projection without candidate labels or any held-object images.
    rgb = np.stack([x['rgb'] for x in fit])
    pca = PCA(n_components=64, svd_solver='randomized', random_state=7)
    pca.fit(rgb.mean(2).reshape(-1, rgb.shape[-1]))

    def merge(bank):
        fields = []
        for state in bank:
            y = state['rgb']
            compressed = pca.transform(y.reshape(-1, y.shape[-1])).reshape(*y.shape[:2], 64)
            fields.append(np.concatenate((compressed, state['outline'], state['depth']), axis=-1))
        return np.stack(fields).astype(np.float32)

    a, b = merge(fit), merge(query)
    center, spread = a.mean((0, 1, 2)), a.std((0, 1, 2)).clip(.02)
    return tuple(torch.from_numpy(((x - center) / spread).clip(-6., 6.)) for x in (a, b))


def teacher_labels(shape, labels, seed):
    rng = np.random.default_rng(seed + 4950)
    control = shape.copy()
    for title in np.unique(labels):
        representatives = rng.permutation(np.flatnonzero(labels == title))
        control[representatives] = shape[np.roll(representatives, 1)]
    return control


def fit_forecast(fit, query, amounts, dimensions, labels, methods):
    source, held = project(fit, query)
    y = torch.from_numpy(amounts.astype(np.float32))
    log_y = y.log1p()
    quantity_center, quantity_scale = log_y.mean(0), log_y.std(0).clamp_min(.15)
    scales = y.mean(0).clamp_min(1.)
    shape = torch.from_numpy(dimensions)
    shape_center, shape_scale = shape.mean(0), shape.std(0).clamp_min(.05)
    result = {}
    for method in methods:
        replicas = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            model = Student(source.shape[-1])
            adam = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.04)
            decay = torch.optim.lr_scheduler.CosineAnnealingLR(adam, EPOCHS, eta_min=.00014)
            target = torch.from_numpy(teacher_labels(dimensions, labels, seed)) if method == 'within-class-shuffle' else shape
            q = (log_y - quantity_center) / quantity_scale
            z = (target - shape_center) / shape_scale
            model.train()
            for _ in range(EPOCHS):
                owner = rng.permutation(np.tile(np.arange(len(y)), 3))
                condition = rng.integers(source.shape[0], size=len(owner))
                view = rng.integers(source.shape[2], size=len(owner))
                for start in range(0, len(owner), 192):
                    take = slice(start, start + 192)
                    ids = owner[take]
                    estimate, geometry = model(source[condition[take], ids, view[take]])
                    predicted = (estimate * quantity_scale + quantity_center).clamp(0., 9.3).expm1()
                    loss = F.smooth_l1_loss(estimate, q[ids], beta=.25) + .15 * F.l1_loss(predicted / scales, y[ids] / scales)
                    if method != 'direct':
                        loss = loss + .35 * F.smooth_l1_loss(geometry, z[ids], beta=.40)
                    adam.zero_grad(set_to_none=True)
                    loss.backward()
                    adam.step()
                decay.step()
            model.eval()
            with torch.inference_mode():
                estimate, geometry = model(held)
                replicas.append(((estimate * quantity_scale + quantity_center).clamp(0., 9.3).expm1().numpy(),
                                 (geometry * shape_scale + shape_center).numpy()))
        result[method] = tuple(np.mean([entry[index] for entry in replicas], axis=0, dtype=np.float64) for index in (0, 1))
    return result


def prior_protocol(data):
    folder = precedent.OUTPUT
    lock_path, results_path, oof_path = (folder / x for x in ('training-lock.json', 'results.json', 'training-oof.npz'))
    lock = read_json(lock_path)
    previous = read_json(results_path)
    if lock['dataset'] != data.fingerprint or previous['locked_training_sha256'] != sha256(lock_path):
        raise ValueError('Expected the signed Phase 9 comparison.')
    method = precedent.model_name(tuple(lock['selected']['configuration']))
    if lock['training_oof_sha256'] != sha256(oof_path) or method not in previous['tested_methods']:
        raise ValueError('Phase 9 did not retain the selected comparator.')
    return method, {'phase9_oof_sha256': sha256(oof_path), 'phase9_results_sha256': sha256(results_path)}


def prior_development(data, method):
    root = precedent.OUTPUT
    ledger = root / 'paired-predictions.csv'
    if sha256(ledger) != read_json(root / 'results.json')['ledger_sha256']:
        raise ValueError('Phase 9 prediction ledger changed.')
    with ledger.open(encoding='utf-8', newline='') as stream:
        by_key = {(r['condition'], r['object_id'], r['rgb_member']): (float(r['volume_ml']), float(r['energy_kcal']))
                  for r in csv.DictReader(stream) if r['method'] == method}
    return np.array([[[by_key[state, data.objects[i]['object_id'], v] for v in data.objects[i]['views']] for i in data.val]
                     for state in precedent.aug.CONDITIONS])


def correction(anchor, true, direct, strength):
    return np.expm1((np.log1p(anchor) + np.asarray(strength) * (np.log1p(true) - np.log1p(direct)).clip(-.5, .5)).clip(0., 9.3))


def lock_transfer(outcomes, anchor, truth, folds):
    tested, selected = [], []
    expected = truth[None, :, None, :]
    for endpoint in (0, 1):
        options = []
        for strength in STRENGTHS:
            result = correction(anchor, outcomes['true-pointcloud'][0], outcomes['direct'][0], strength)
            diff = (abs(result - expected) - abs(anchor - expected)).mean(2)[..., endpoint]
            fold_delta = [float(diff[1:, held].mean()) for held in folds]
            clean, blocked = float(diff[0].mean()), float(diff[1:].mean())
            passed = bool(strength == 0. or (clean <= 0. and blocked < 0. and sum(x < 0 for x in fold_delta) >= 4))
            options.append({'strength': strength, 'per_condition_delta': diff.mean(1).tolist(), 'occluded_delta': blocked,
                            'occluded_fold_delta': fold_delta, 'passes': passed})
        tested.append(options)
        selected.append(min((r for r in options if r['passes']), key=lambda r: r['occluded_delta'])['strength'])
    return selected, tested


def score(values, truth, scale):
    error = abs(values - truth[None, :, None, :])
    return {'composite_percent': (100. * (error / scale).mean((1, 2, 3))).tolist(), 'mae_ml_kcal': error.mean((1, 2)).tolist()}


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    cut = precedent.aug.cut
    train, dev, frames, sources = cut.full_banks(data)
    halves, _, stamp = cut.read_transformed(data, 'training', frames, cut.FORMS[:2])
    training = [train, *halves]
    train_shape, shape_sha = signed_dimensions(data, data.train)
    prior, signatures = prior_protocol(data)
    proof = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'geometry_sha256': shape_sha,
             'feature_sources': sources, 'train_half_rgb_sha256': stamp['archive_sha256'], 'input_images_per_prediction': 1,
             'seeds': list(SEEDS), 'historical_test_evaluations': 0, **signatures}
    target = data.targets[data.train].astype(np.float64)
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        outcomes = {method: (np.full((3, *frames.shape, 2), np.nan), np.full((3, *frames.shape, 3), np.nan)) for method in METHODS}
        folds = []
        for fit, held in data.folds(7):
            np.testing.assert_equal(np.intersect1d(fit, held).size, 0)
            a, b = (np.searchsorted(data.train, ids) for ids in (fit, held))
            folds.append(b)
            control, query = ([precedent.aug.select_rows(bank, rows) for bank in training] for rows in (a, b))
            fit_results = fit_forecast(control, query, target[a], train_shape[a], data.classes[fit], METHODS)
            for method, values in fit_results.items():
                for table, value in zip(outcomes[method], values, strict=True):
                    table[:, b] = value
            print(f'Fold {len(folds)} complete', flush=True)
        if not all(np.isfinite(table).all() for output in outcomes.values() for table in output):
            raise ValueError('Missing held-object training predictions')
        with np.load(precedent.OUTPUT / 'training-oof.npz', allow_pickle=False) as source:
            np.testing.assert_array_equal(source['ids'], data.train)
            anchor = source[prior]
        selected, tried = lock_transfer(outcomes, anchor, target, folds)
        archive = OUTPUT / 'training-oof.npz'
        np.savez_compressed(archive, ids=data.train, **{key: values[0] for key, values in outcomes.items()})
        atomic_json(lock_path, {**proof, 'phase9_method': prior, 'selected_transfer': selected, 'transfer_trials': tried,
                               'oof_sha256': sha256(archive), 'development_evaluations': 0,
                               'out_of_fold': {key: score(values[0], target, target.mean(0)) for key, values in outcomes.items()}})
        print('Training-only transfer:', selected, flush=True)
        return

    lock = read_json(lock_path)
    if any(lock[key] != value for key, value in proof.items()) or lock['oof_sha256'] != sha256(OUTPUT / 'training-oof.npz'):
        raise ValueError('The locked experiment sources have changed.')
    masked, _, dev_stamp = cut.read_transformed(data, 'development', data.view_indices[data.val], cut.FORMS)
    forecast = fit_forecast(training, [dev, *masked[:2]], target, train_shape, data.classes[data.train], METHODS)
    anchor = prior_development(data, prior)
    predictions = {'phase9-occlusion': anchor, **{name: value[0] for name, value in forecast.items()},
                   'phase9-with-transfer': correction(anchor, forecast['true-pointcloud'][0], forecast['direct'][0], lock['selected_transfer'])}
    # Read complete held points only after all fitted single-photo predictions are made.
    dev_shape, _ = signed_dimensions(data, data.val)
    truth = data.targets[data.val].astype(np.float64)
    scale = target.mean(0)
    results = {name: score(value, truth, scale) for name, value in predictions.items()}
    for name in METHODS[1:]:
        error = abs(np.expm1(forecast[name][1][..., 0] - dev_shape[None, :, None, 0])) * 100.
        results[name]['minimum_pca_extent_median_relative_error_pct'] = np.median(error, axis=(1, 2)).tolist()
    results['true-pointcloud']['paired_minus_direct'] = precedent.aug.paired_change(predictions['true-pointcloud'], predictions['direct'], truth, scale)
    results['true-pointcloud']['paired_minus_shuffled'] = precedent.aug.paired_change(predictions['true-pointcloud'], predictions['within-class-shuffle'], truth, scale)
    results['phase9-with-transfer']['paired_minus_phase9'] = precedent.aug.paired_change(predictions['phase9-with-transfer'], anchor, truth, scale)
    path = OUTPUT / 'predictions.csv'
    with path.open('w', encoding='utf-8', newline='') as out:
        emit = csv.writer(out)
        emit.writerow(('method', 'condition', 'object_id', 'first_rgb', 'true_ml', 'true_kcal', 'estimated_ml', 'estimated_kcal',
                       'true_short_extent_native', 'estimated_short_extent_native'))
        for method, raw in predictions.items():
            for i, state in enumerate(precedent.aug.CONDITIONS):
                for j, owner in enumerate(data.val):
                    entry = data.objects[owner]
                    for slot, frame in enumerate(entry['views']):
                        thickness = np.exp(forecast[method][1][i, j, slot, 0]) if method in METHODS[1:] else ''
                        emit.writerow((method, state, entry['object_id'], frame, *truth[j], *raw[i, j, slot], np.exp(dev_shape[j, 0]), thickness))
    atomic_json(OUTPUT / 'results.json', {**proof, 'lock_sha256': sha256(lock_path), 'ledger_sha256': sha256(path),
                'dev_masked_features_sha256': dev_stamp['archive_sha256'], 'conditions': precedent.aug.CONDITIONS,
                'dev_objects': len(data.val), 'images_per_condition': len(data.val) * VIEWS, 'development_evaluations': 1,
                'selected_transfer': lock['selected_transfer'], 'results': results})
    for key, values in results.items():
        print(key, values, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train', 'evaluate'))
    run(cli.parse_args().stage)
