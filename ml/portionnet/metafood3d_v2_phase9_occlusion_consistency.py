"""Penalize drift between each original RGB and its exact two simulated occlusions."""

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from . import metafood3d_v2_phase8_occlusion_aug as aug
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-phase9-occlusion-consistency-v1')
PROBES = tuple((consistency, power, 1.) for consistency in (0., .125, .5, 2., 8.) for power in (0., .5)) + (
    (0., 0., .5), (0., 0., 2.))
BASE = PROBES[0]


def model_name(config):
    return 'drift-%g-weight-%g-ridge-%g' % config


def kernels(known, query):
    left, right = aug.cut.surface.visual_kernel([known['rgb']] * 3, [query['rgb']] * 3)
    for key, weight in (('outline', .4), ('depth', .3)):
        a, b = aug.cut.kernels.numeric_kernel(known[key], query[key])
        left, right = left + weight * a, right + weight * b
    return left.astype(np.float64), right.astype(np.float64)


def fit_forecast(training, query, expected, specifications):
    fit = aug.combine(training, axis=0)
    held = aug.combine(query, axis=0)
    matrix, design = kernels(fit, held)
    _, observed = kernels(fit, fit)
    exact_frames = observed.reshape(3, len(expected) * training[0]['rgb'].shape[1], matrix.shape[0])
    change = (exact_frames[1:] - exact_frames[0]).reshape(-1, matrix.shape[0])
    drift_matrix = (change.T @ change) / training[0]['rgb'].shape[1]
    label = np.tile(expected, (3, 1)).astype(np.float64)
    logged = np.log1p(label)
    ridge = aug.cut.uni.common.PENALTY
    # Symmetrize for the positive-definite solver; all covariance terms use the same kernel basis.
    symmetric = .5 * (matrix + matrix.T)
    outputs = {}
    for weight_power in {item[1] for item in specifications}:
        variants = [item for item in specifications if item[1] == weight_power]
        weights = ((label + 1.) / (np.median(label, axis=0) + 1.)).clip(.25, 4.) ** weight_power
        centers = np.average(logged, axis=0, weights=weights)
        if weight_power == 0.:
            lhs = matrix.T @ matrix
            rhs = matrix.T @ (logged - centers)
            for config in variants:
                consistency, _, strength = config
                if consistency == 0.:
                    system = symmetric + ridge * strength * np.eye(len(matrix))
                    coefficient = solve(system, logged - centers, assume_a='pos')
                else:
                    system = lhs + ridge * strength * symmetric + consistency * drift_matrix
                    coefficient = solve(system, rhs, assume_a='pos')
                outputs[model_name(config)] = design @ coefficient + centers
        else:
            for config in variants:
                outputs[model_name(config)] = np.empty((len(design), 2))
            for endpoint in range(2):
                weighted = matrix.T * weights[:, endpoint]
                lhs = weighted @ matrix
                rhs = weighted @ (logged[:, endpoint] - centers[endpoint])
                for config in variants:
                    consistency, _, strength = config
                    system = lhs + ridge * strength * symmetric + consistency * drift_matrix
                    coefficient = solve(system, rhs, assume_a='pos')
                    outputs[model_name(config)][:, endpoint] = design @ coefficient + centers[endpoint]
    return {key: np.expm1(value.clip(0., 9.3)).reshape(3, *query[0]['rgb'].shape[:2], 2)
            for key, value in outputs.items()}


def errors(prediction, truth, scale):
    grouped, endpoint = aug.group_errors(prediction, truth, scale)
    drift = np.abs(prediction[1:] - prediction[0]).mean((1, 2))
    return {'score_pct': (100. * grouped.mean(1)).tolist(), 'mae_ml_kcal': endpoint.tolist(),
            'same_object_drift_ml_kcal': drift.tolist()}


def train(data, inputs, protocol, path):
    targets = data.targets[data.train].astype(np.float64)
    scale = targets.mean(0)
    albums = {model_name(probe): np.full((3, *inputs[0]['rgb'].shape[:2], 2), np.nan) for probe in PROBES}
    folds = []
    for fit, held in data.folds(7):
        if np.intersect1d(fit, held).size or not np.isin(np.r_[fit, held], data.train).all():
            raise ValueError('The fitting and held-out training specimens must be disjoint.')
        a, b = (np.searchsorted(data.train, ids) for ids in (fit, held))
        folds.append(b)
        values = ([aug.select_rows(x, rows) for x in inputs] for rows in (a, b))
        for name, result in fit_forecast(*values, targets[a], PROBES).items():
            albums[name][:, b] = result
        print(f'Paired view loss trained fold {len(folds)}/5.', flush=True)
    if not all(np.isfinite(x).all() for x in albums.values()):
        raise ValueError('Training has an incomplete held-object archive.')
    predecessor = aug.OUTPUT / 'training-oof.npz'
    if read_json(aug.OUTPUT / 'training-lock.json')['training_oof_sha256'] != sha256(predecessor):
        raise ValueError('The predecessor training control has changed.')
    with np.load(predecessor, allow_pickle=False) as source:
        np.testing.assert_array_equal(source['train'], data.train)
        np.testing.assert_allclose(albums[model_name(BASE)], source['1.0'], rtol=1e-8, atol=1e-8)
    reference = aug.group_errors(albums[model_name(BASE)], targets, scale)[0]
    reports = {}
    for config in PROBES:
        name = model_name(config)
        now = albums[name]
        change = (aug.group_errors(now, targets, scale)[0] - reference) * 100.
        fold_deltas = [float(change[1:, held].mean()) for held in folds]
        clean, halves = float(change[0].mean()), float(change[1:].mean())
        reports[name] = {'configuration': list(config), 'results': errors(now, targets, scale), 'clean_delta_pp': clean,
                         'half_delta_pp': halves, 'half_fold_delta_pp': fold_deltas,
                         'passes': clean <= 0. and halves < 0. and sum(x < 0. for x in fold_deltas) >= 4}
    selected = min((item for item in reports.values() if item['passes']), key=lambda x: x['half_delta_pp'], default=None)
    best_matched = min((item for item in reports.values() if item['configuration'][0] > 0),
                       key=lambda x: .5 * x['half_delta_pp'] + .5 * x['clean_delta_pp'])
    np.savez_compressed(OUTPUT / 'training-oof.npz', ids=data.train, **albums)
    atomic_json(path, {**protocol, 'candidates': reports, 'selected': selected, 'consistency_sensitivity': best_matched,
                      'training_oof_sha256': sha256(OUTPUT / 'training-oof.npz'), 'development_evaluations': 0,
                      'criterion': 'Unchanged pooled original score and improvement on at least four held-object folds.'})
    print({'selected': selected, 'consistency_sensitivity': best_matched}, flush=True)


def evaluate(data, fit, dev, protocol, path):
    locked = read_json(path)
    oof = OUTPUT / 'training-oof.npz'
    if any(locked[k] != v for k, v in protocol.items()) or locked['training_oof_sha256'] != sha256(oof) or locked['development_evaluations'] != 0:
        raise ValueError('Held-object training records did not match the experiment lock.')
    partial, _, dev_stamp = aug.cut.read_transformed(data, 'development', data.view_indices[data.val], aug.cut.FORMS)
    labels, truth = (data.targets[split].astype(np.float64) for split in (data.train, data.val))
    selected, sensitivity = (locked[key] for key in ('selected', 'consistency_sensitivity'))
    configs = [BASE, tuple(sensitivity['configuration'])]
    if selected and tuple(selected['configuration']) not in configs:
        configs.append(tuple(selected['configuration']))
    predictions = fit_forecast(fit, [dev, *partial[:2]], labels, configs)
    reference = predictions[model_name(BASE)]
    measures, ledger = {}, []
    for name, prediction in predictions.items():
        summary = errors(prediction, truth, labels.mean(0))
        measures[name] = {'condition': list(aug.CONDITIONS), **summary,
                          'paired_difference': aug.paired_change(prediction, reference, truth, labels.mean(0)),
                          'hypothetical_half_mae_ml_kcal': np.abs(prediction[1:] - .5 * truth[None, :, None]).mean((1, 2)).tolist()}
        for i, obj in enumerate(data.val):
            object_id = data.objects[obj]['object_id']
            for j, member in enumerate(data.objects[obj]['views']):
                for kind, (a, b) in zip(aug.CONDITIONS, prediction[:, i, j], strict=True):
                    ledger.append({'method': name, 'condition': kind, 'object_id': object_id, 'rgb_member': member,
                                   'volume_ml': float(a), 'energy_kcal': float(b), 'truth_ml': float(truth[i, 0]),
                                   'truth_kcal': float(truth[i, 1])})
    result_path = OUTPUT / 'paired-predictions.csv'
    save_csv(result_path, ledger)
    atomic_json(OUTPUT / 'results.json', {**protocol, 'locked_training_sha256': sha256(path),
                 'cut_features_dev_sha256': dev_stamp['archive_sha256'], 'ledger_sha256': sha256(result_path),
                 'tested_methods': measures, 'rows_per_condition': len(data.val) * VIEWS, 'development_evaluations': 1})
    print({name: {'score_pct': report['score_pct'], 'mae': report['mae_ml_kcal'],
                  'pairwise_drift': report['same_object_drift_ml_kcal']} for name, report in measures.items()}, flush=True)


def run(stage):
    data = Development.load(aug.cut.uni.common.PREPARED)
    full_train, full_dev, frames, sources = aug.cut.full_banks(data)
    halves, _, stamp = aug.cut.read_transformed(data, 'training', frames, aug.cut.FORMS[:2])
    protocol = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'images_per_prediction': 1,
                'train_cut_features_sha256': stamp['archive_sha256'], 'tested_strengths': [list(x) for x in PROBES],
                'predecessor_lock_sha256': sha256(aug.OUTPUT / 'training-lock.json'), 'original_features': sources,
                'test_evaluations': 0}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if path.exists():
            raise FileExistsError(path)
        train(data, [full_train, *halves], protocol, path)
    else:
        if (OUTPUT / 'results.json').exists():
            raise FileExistsError(OUTPUT / 'results.json')
        evaluate(data, [full_train, *halves], full_dev, protocol, path)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train', 'evaluate'))
    run(cli.parse_args().stage)
