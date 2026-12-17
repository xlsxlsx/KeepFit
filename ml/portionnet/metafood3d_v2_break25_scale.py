"""Calibrate projected RGB scale using only training geometry and reference foods."""

import argparse
import csv
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_tabular import load_features, normalize, scalar_targets, weighted_quantile
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-scale-v1')
PROBABILITIES = Path('research/portionnet/metafood3d-v2-focused-cafsd-v1/classification/probabilities.npz')
REFERENCE = Path('research/portionnet/metafood3d-v2-mesh-scale-v1/single-rgb-predictions.csv')
METHODS = tuple(product(('rgb_pool', 'rgb_oracle_class'), ('projected_area', 'pose_adjusted', 'predicted_box'),
                        (0., .65, 1.), (.35, .5)))


def load_box(data):
    geometry = data.root / 'geometry.npz'
    record = read_json(data.root / 'dataset.json')
    if sha256(geometry) != record['cache_sha256']['geometry.npz']:
        raise ValueError('Prepared training point cloud hash changed.')
    box = np.zeros(len(data.objects), dtype=np.float32)
    training_indices = data.view_indices[data.train, 0] // VIEWS
    with np.load(geometry, allow_pickle=False) as archive:
        box[data.train] = np.log(1e6 * archive['extents'][training_indices].prod(1))
    if not np.isfinite(box).all():
        raise ValueError('Unexpected original training scale labels.')
    return box


def class_probabilities(data):
    ledger = read_json(PROBABILITIES.with_name('results.json'))
    if ledger['dataset_fingerprint'] != data.fingerprint or ledger['oof_and_development_probabilities_sha256'] != sha256(PROBABILITIES):
        raise ValueError('Unexpected frozen RGB-only class estimates.')
    with np.load(PROBABILITIES, allow_pickle=False) as results:
        if not np.array_equal(data.train, results['train_objects']) or not np.array_equal(data.val, results['development_objects']):
            raise ValueError('RGB-only class estimates have different object identities.')
        shape = len(data.objects), VIEWS, len(data.labels)
        probabilities = np.zeros(shape, dtype=np.float32)
        probabilities[data.train] = results['focused_energy_cost_train']
        probabilities[data.val] = results['focused_energy_cost_dev']
    return probabilities


def relative_pose(outline):
    # Remove raw area and use scale-free silhouettes and their location/shape.
    aspect = outline[..., 1] - outline[..., 2]
    row_features = np.concatenate([aspect[..., None], outline[..., 3:5] - .5 * outline[..., :1],
                                  outline[..., 5:6], outline[..., 6:8] - outline[..., :1],
                                  outline[..., 8:16], outline[..., -20:]], axis=-1)
    return row_features


def build_projection(outline, box, fit, query):
    count_fit, count_query = len(fit) * VIEWS, len(query) * VIEWS
    shape = relative_pose(outline)
    standard = StandardScaler().fit(shape[fit].reshape(count_fit, -1))
    x_fit = standard.transform(shape[fit].reshape(count_fit, -1)).clip(-6, 6)
    x_query = standard.transform(shape[query].reshape(count_query, -1)).clip(-6, 6)
    fit_angles = np.tile(np.arange(VIEWS), len(fit))
    angle = LogisticRegression(C=.15, max_iter=150, tol=1e-4).fit(x_fit, fit_angles)
    expected_angle = angle.predict_proba(x_query)
    area = 1.5 * outline[..., 0]
    fit_offset = (area[fit] - area[fit].mean(1, keepdims=True)).mean(0)
    scale = area[query].reshape(-1)
    shifted = scale - expected_angle @ fit_offset
    area_anchor = area[fit].mean(1)
    ridge = Ridge(alpha=35.).fit(np.column_stack([area[fit].reshape(-1), x_fit]), np.repeat(box[fit], VIEWS))
    estimate = ridge.predict(np.column_stack([scale, x_query]))
    # The angle classifier is asked to infer the training-only view code from RGB geometry.
    # Actual held filenames and angle labels do not contribute to the outputs.
    terms = {'projected_area': scale[:, None] - area_anchor, 'pose_adjusted': shifted[:, None] - area_anchor,
             'predicted_box': estimate[:, None] - box[fit]}
    stats = {'average_correction': float(np.abs(scale - shifted).mean()),
             'pose_confidence': float(expected_angle.max(1).mean())}
    state = dict(standard=standard, angle=angle, ridge=ridge, fit_offset=fit_offset, area_anchor=area_anchor,
                 box_anchor=box[fit])
    return terms, stats, state


def reference_affinity(raw, fit, query):
    reference, affinity = [], 0.
    for source, weight in zip(raw, (.28, .22, .10, .10, .18, .12), strict=True):
        center = source[fit].mean((0, 1))
        anchors = normalize(source[fit].mean(1) - center)
        item = normalize(source[query].reshape(len(query) * VIEWS, -1) - center)
        affinity += weight * (item @ anchors.T)
        reference.append((center, anchors))
    return affinity, reference


def fit_numeric(raw, outline, box, classes, quantities, probability, fit, query):
    scale, stats, state = build_projection(outline, box, fit, query)
    visual, centers = reference_affinity(raw, fit, query)
    count = np.bincount(classes[fit], minlength=probability.shape[-1])
    pool = probability[query].reshape(len(query) * VIEWS, -1)[:, classes[fit]] / count[classes[fit]]
    # Missing classes may appear in held training folds. Fall back to the visual distribution.
    pool = np.where(pool.sum(1, keepdims=True) > 1e-8, pool, 1.)
    truth = classes[query].repeat(VIEWS)
    same = classes[fit][None, :] == truth[:, None]
    same = np.where(same.any(1, keepdims=True), same, 1.)
    affinity = softmax(visual * 9., axis=1)
    condition = {'rgb_pool': affinity * pool ** .75, 'rgb_oracle_class': affinity * same}
    target = quantities[fit]
    results = {}
    for kind, projection, exponent, q in METHODS:
        weight = condition[kind]
        top = np.argsort(-weight, axis=1)[:, :32]
        selected = np.take_along_axis(weight, top, 1)
        adjustment = np.exp((exponent * np.take_along_axis(scale[projection], top, 1)).clip(-2.3, 2.3))
        amounts = target[top, :3] * adjustment[..., None]
        density = target[top, 3]
        volume = weighted_quantile(amounts[..., 0], selected, q)
        energy = weighted_quantile(amounts[..., 1], selected, q)
        mass = weighted_quantile(amounts[..., 2], selected, q)
        density = weighted_quantile(density, selected, q)
        key = f'{kind}:{projection}:{exponent}:{q}'
        results[key] = np.column_stack([volume, energy, mass, density]).reshape(len(query), VIEWS, 4)
    state.update(centers=centers, quantities=target, classes=classes[fit], class_counts=count)
    return results, stats, state


def quantities_scored(values):
    return np.stack([values[..., :2], np.stack([values[..., 0], values[..., 2] * values[..., 3]], axis=-1)], axis=0)


def reference_arrays(data):
    ref = {}
    with REFERENCE.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['split'] == 'development' and row['arm'] == 'previous_plus_mesh_delta':
                ref[(row['object_id'], row['rgb_member'])] = (float(row['volume_ml']), float(row['weight_g']),
                                                             float(row['energy_kcal']), float(row['true_weight_g']))
    return np.array([[ref[data.objects[obj]['object_id'], name] for name in data.objects[obj]['views']] for obj in data.val])


def run(args):
    data = Development.load(args.prepared)
    raw, outline, sources = load_features(data, args.assets)
    box, probability = load_box(data), class_probabilities(data)
    quantities = scalar_targets(data)
    args.output.mkdir(parents=True, exist_ok=True)
    reference_folds, stats = {}, []
    local = np.full(len(data.objects), -1, dtype=np.int32)
    local[data.train] = np.arange(len(data.train))
    for n, (fit, held) in enumerate(data.folds(args.seed), 1):
        results, metadata, _ = fit_numeric(raw, outline, box, data.classes, quantities, probability, fit, held)
        stats.append(metadata)
        for method, values in results.items():
            array = reference_folds.setdefault(method, np.full((len(data.train), VIEWS, 4), np.nan, dtype=np.float32))
            array[local[held]] = values
        print(f'Completed held-training-fold {n}/5', flush=True)
    scores = {}
    for key, values in reference_folds.items():
        scores[key] = [metrics(data, choice, data.train) for choice in quantities_scored(values)]
    plan = {}
    for kind in ('rgb_pool', 'rgb_oracle_class'):
        for slot, name in enumerate(('direct', 'physical')):
            key = min((x for x in scores if x.split(':')[0] == kind),
                      key=lambda x: scores[x][slot]['selection_score'])
            plan[f'{kind}_{name}'] = (key, slot)
    # Model selection is fixed before any development prediction or score.
    atomic_json(args.output / 'train-only-selection.json', dict(dataset=data.fingerprint, selection=plan, scores=scores,
                model_inputs_per_prediction=1, test_used=0, source_sha256=sha256(Path(__file__)),
                input_sha256={str(p): sha256(p) for p in [*sources, PROBABILITIES]}))
    development, pose, model = fit_numeric(raw, outline, box, data.classes, quantities, probability, data.train, data.val)
    joblib.dump(model, args.output / 'model.joblib', compress=3)
    reference = reference_arrays(data)
    ref_style = reference[..., [0, 2]]
    calls = {'archived_rgb_reference': ref_style}
    for name, (key, slot) in plan.items():
        value = development[key]
        calls[name] = quantities_scored(value)[slot]
        if slot == 1:
            heat_density = value[..., 3]
            calls[f'{name}_with_reference_volume_and_weight'] = np.stack([reference[..., 0],
                                                                           reference[..., 1] * heat_density], axis=-1)
            calls[f'{name}_with_reference_volume_and_true_weight_DIAGNOSTIC'] = np.stack([reference[..., 0],
                                                                                           reference[..., 3] * heat_density], axis=-1)
    measurements = {}
    for name, values in calls.items():
        result = metrics(data, values, data.val)
        measurements[name] = result
        save_predictions(args.output / f'{name}.csv', data, values, data.val)
        print(f"{name}: {100 * result['selection_score']:.3f}%, {result['volume_mae_ml']:.2f} mL, "
              f"{result['energy_mae_kcal']:.2f} kcal", flush=True)
    atomic_json(args.output / 'results.json', dict(plan=plan, metrics=measurements,
                pose_training_folds=stats, pose_development=pose, source_sha256=sha256(Path(__file__)),
                model_sha256=sha256(args.output / 'model.joblib'), infer_features='RGB only for rgb_pool',
                oracle_category_and_true_weight='development diagnostic only', test_predictions=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    with threadpool_limits(args.threads):
        run(args)
