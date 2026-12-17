"""Test whether single-view risk scores catch more large errors at the same review budget."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase3_uncertainty as prior
from . import metafood3d_v2_phase5_unidepth_reference as reference
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as inputs
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics


OUTPUT = Path('research/portionnet/metafood3d-v2-phase6-review-v1')
BUDGET = .20
SEVERE = .50
ARMS = ('phase3-risk', 'mean-error', 'large-error-probability', 'mean-error-with-shape', 'large-error-with-shape')


def get_features(ids, slots, estimates, rgb, outline, geometry):
    standard = prior.feature_rows(ids, slots, estimates, rgb, outline)
    image_shape = geometry[ids[:, None], slots][..., [0, 1, 4, 10, 17, 19, 20]]
    contrast = np.log1p(estimates[..., 1]) - np.log1p(estimates[..., 0])
    added = np.concatenate((image_shape, contrast[..., None], outline[ids[:, None], slots][..., 4:10]), axis=-1)
    return standard, np.concatenate((standard, added), axis=-1)


def ridge_risk(fit, query, target):
    fit = fit.reshape(-1, fit.shape[-1])
    center, scale = np.median(fit, 0), fit.std(0).clip(.04)
    x = ((fit - center) / scale).clip(-5., 5.)
    z = ((query - center) / scale).clip(-5., 5.)
    y = target.ravel().astype(np.float64)
    average = y.mean()
    normal = x.T @ x + .10 * len(x) * np.eye(x.shape[1])
    return average + z @ np.linalg.solve(normal, x.T @ (y - average))


def risk_family(train, test, raw_error, normalization):
    base, detailed = train
    x, z = test
    score = raw_error / normalization
    composite = score.mean(-1)
    severe = composite >= SEVERE
    # Reduce the leverage of a few outlier labels when estimating average risk.
    response = composite.clip(0., np.quantile(composite, .97))
    return {'phase3-risk': (prior.predict_scale(x, prior.fit_risk(base, raw_error)) / normalization).mean(-1),
            'mean-error': ridge_risk(base, x, response),
            'large-error-probability': ridge_risk(base, x, severe),
            'mean-error-with-shape': ridge_risk(detailed, z, response),
            'large-error-with-shape': ridge_risk(detailed, z, severe)}


def take_highest(scores, count):
    selected = np.zeros(scores.size, dtype=bool)
    order = np.argsort(-scores.ravel(), kind='stable')
    selected[order[:count]] = True
    return selected.reshape(scores.shape)


def result_for(flagged, error):
    large = error >= SEVERE
    return {'reviewed_images': int(flagged.sum()), 'review_rate': float(flagged.mean()),
            'reviewed_composite': float(error[flagged].mean()) if flagged.any() else None,
            'automatic_composite': float(error[~flagged].mean()) if (~flagged).any() else None,
            'share_of_all_error_reviewed': float(error[flagged].sum() / error.sum()),
            'severe_images': int(large.sum()), 'severe_images_reviewed': int((large & flagged).sum()),
            'severe_recall': float(flagged[large].mean()) if large.any() else None}


def held_risk(data, rows, target_error, scale):
    panels = {name: np.empty(target_error.shape[:2]) for name in ARMS}
    grouped = {name: [] for name in ARMS}
    composite = (target_error / scale).mean(-1)
    for known, query in data.folds(7):
        k, q = (np.searchsorted(data.train, x) for x in (known, query))
        options = risk_family(tuple(a[k] for a in rows), tuple(a[q] for a in rows), target_error[k], scale)
        for name, values in options.items():
            panels[name][q] = values
            flagged = take_highest(values, round(BUDGET * values.size))
            grouped[name].append(result_for(flagged, composite[q]))
    candidates = {name: {'mean_captured_error': float(np.mean([x['share_of_all_error_reviewed'] for x in grouped[name]])),
                         'threshold': float(np.quantile(panels[name], 1. - BUDGET)), 'fold_results': grouped[name]}
                  for name in ARMS}
    best = max(ARMS, key=lambda name: candidates[name]['mean_captured_error'])
    return best, candidates


def run(stage):
    data = Development.load(PREPARED)
    anchor, slots, energy = reference.updated_reference(data)
    aligned = anchor[np.arange(len(slots))[:, None], slots].copy()
    aligned[..., 1] = energy
    rgb, outline, proof = prior.sources(data)
    geometry, geometry_proof = inputs.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    source = {'script_sha256': sha256(__file__), 'dataset': data.fingerprint, 'anchor_sha256': sha256(reference.ANCHOR),
              'inputs': proof, 'geometry_sha256': geometry_proof['features_sha256'], 'target_review_budget': BUDGET,
              'severe_composite_threshold': SEVERE, 'test_evaluations': 0}
    scales = data.targets[data.train].astype(np.float64).mean(0)
    raw = np.abs(aligned - data.targets[data.train, None])
    fit = get_features(data.train, slots, aligned, rgb, outline, geometry)
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        name, candidates = held_risk(data, fit, raw, scales)
        atomic_json(lock_path, {**source, 'selected': name, 'candidates': candidates, 'development_evaluations': 0})
        print(f"Selected {name} at 20% training review. Captured error: {candidates[name]['mean_captured_error']:.2%}.")
        return
    lock = read_json(lock_path)
    if any(lock[k] != v for k, v in source.items()):
        raise ValueError('Risk scoring must match the grouped-training lock.')
    path = OUTPUT / 'review-ledger.csv'
    if path.exists():
        raise FileExistsError(path)
    forecast = open_ledger(reference.ANCHOR, data)
    frames = np.broadcast_to(np.arange(VIEWS), forecast.shape[:2])
    held = get_features(data.val, frames, forecast, rgb, outline, geometry)
    estimates = risk_family(fit, held, raw, scales)
    compare = dict.fromkeys(('phase3-risk', lock['selected']))
    abs_err = (np.abs(forecast - data.targets[data.val, None]) / scales).mean(-1)
    flags = {name: estimates[name] > lock['candidates'][name]['threshold'] for name in compare}
    exact_budget = round(BUDGET * abs_err.size)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['object_id', 'rgb_member', 'volume_ml', 'energy_kcal', *[f'review_{name}' for name in compare]])
        for i, object_id in enumerate(data.val):
            record = data.objects[object_id]
            for v, member in enumerate(record['views']):
                writer.writerow([record['object_id'], member, *forecast[i, v], *[int(mask[i, v]) for mask in flags.values()]])
    result = {'all_images': metrics(data, forecast, data.val), 'test_evaluations': 0, 'development_evaluations': 1,
              'ledger_sha256': sha256(path), 'training_lock_sha256': sha256(lock_path), 'selected': lock['selected'],
              'fixed_training_threshold': {name: result_for(flags[name], abs_err) for name in compare},
              'same_review_count': {name: result_for(take_highest(estimates[name], exact_budget), abs_err) for name in compare}}
    atomic_json(OUTPUT / 'results.json', result)
    print(result['fixed_training_threshold'], result['same_review_count'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
