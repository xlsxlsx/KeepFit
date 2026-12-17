"""Separate point-cloud hull size from food fill and energy using training-only geometry."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase3_view_kernel import ANCHOR, strong_reference
from .metafood3d_v2_seed7_moge3_dense_compare import DENSE, WEIGHT_SHA256
from . import metafood3d_v2_seed7_moge_capacity as common
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-shape-v1'
ARMS = ('direct', 'frame-area', 'box', 'hull', 'hull-appearance', 'ellipsoid')
STRENGTHS = (0., .0625, .125, .25, .5, .75, 1.)
CONTROL = 'direct'


def point_targets(data):
    path = data.root / 'geometry.npz'
    digest = sha256(path)
    manifest = read_json(data.root / 'dataset.json')
    if manifest['cache_sha256'][path.name] != digest:
        raise ValueError('Prepared point cloud cache changed.')
    frame_starts = data.view_indices[data.train, 0]
    if np.any(frame_starts % VIEWS):
        raise ValueError('Training object cache is not ordered by view blocks.')
    ids = frame_starts // VIEWS
    with np.load(path, allow_pickle=False) as cloud:
        points, bounds = (cloud[k][ids].astype(np.float64) for k in ('points', 'extents'))
    scale = np.median(bounds / np.ptp(points, axis=1), axis=1)
    xyz = points * scale[:, None, None]
    hull = np.array([ConvexHull(p).volume for p in xyz])
    pca_scale = np.linalg.eigvalsh(xyz.transpose(0, 2, 1) @ xyz / xyz.shape[1])
    ellipsoid = (4. * np.pi / 3.) * np.sqrt(np.prod(5. * pca_scale, axis=-1))
    amounts = np.column_stack((bounds.prod(1), hull, ellipsoid))
    if not np.isfinite(amounts).all() or (amounts <= 0).any() or np.any(hull > amounts[:, 0] * 1.0001):
        raise ValueError('Training-only hull/box size targets are nonphysical.')
    labels = np.full((len(data.objects), amounts.shape[1]), np.nan)
    labels[data.train] = np.log(amounts)
    return labels, digest


def shape_inputs(geometry):
    footprint = geometry[..., 19]
    return np.stack((geometry[..., 0], geometry[..., 1], geometry[..., 11], geometry[..., 22],
                     geometry[..., 17] - geometry[..., 15], geometry[..., 16] - geometry[..., 15],
                     geometry[..., 18] - 1.5 * footprint, geometry[..., 20] - 1.5 * footprint,
                     geometry[..., 21] - footprint), axis=-1)


def forecasts(data, rgb, outline, geom, labels, fit, query):
    if np.intersect1d(fit, query).size or not np.all(np.isin(fit, data.train)):
        raise ValueError('A fit may read only original training labels and must exclude the query.')
    y = np.log(data.targets[fit].astype(np.float64).clip(.01))
    vis_g, vis_x = common.visual_kernel(rgb, fit, query)
    seg_g, seg_x = common.physical_kernel(outline, fit, query)
    dep_g, dep_x = common.physical_kernel(geom, fit, query)
    rel_g, rel_x = common.physical_kernel(shape_inputs(geom), fit, query)
    shape_g, shape_x = seg_g + .65 * dep_g, seg_x + .65 * dep_x
    fill_g, fill_x = vis_g + .20 * rel_g, vis_x + .20 * rel_x

    result = {}
    direct, _ = common.readout(vis_g + .4 * seg_g + common.GEO_WEIGHT * dep_g,
                               vis_x + .4 * seg_x + common.GEO_WEIGHT * dep_x, y)
    result['direct'] = direct
    frame = 1.5 * outline[..., 0]
    area_fit = np.median(frame[fit], axis=1)
    area_query = frame[query].ravel()
    fill, _ = common.readout(fill_g, fill_x, y - area_fit[:, None])
    result['frame-area'] = fill + area_query[:, None]

    size, _ = common.readout(shape_g, shape_x, labels[fit])
    prior_size, _ = common.readout(shape_g + .25 * vis_g, shape_x + .25 * vis_x, labels[fit, 1:2])
    for name, column, estimate in (('box', 0, size[:, 0]), ('hull', 1, size[:, 1]),
                                   ('hull-appearance', 1, prior_size[:, 0]), ('ellipsoid', 2, size[:, 2])):
        fill, _ = common.readout(fill_g, fill_x, y - labels[fit, column, None])
        result[name] = fill + estimate[:, None]
    values = {name: np.exp(pred.clip(-5., 9.3)).reshape(len(query), VIEWS, 2) for name, pred in result.items()}
    return values, np.column_stack((size, prior_size)).reshape(len(query), VIEWS, 4)


def select(data, oof, strong, slots, strongest_energy):
    y = data.targets[data.train, None].astype(np.float64)
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    slot_index = np.arange(len(data.train))[:, None], slots
    selected, trials = [], []
    for j in range(2):
        options = []
        truth = y[..., j]
        for arm in ARMS:
            base, correction = oof[CONTROL][..., j], oof[arm][..., j]
            for weight in ((0.,) if arm == CONTROL else STRENGTHS[1:]):
                references = {'control': (base, base, correction), 'strong': (strong[..., j], base, correction)}
                if j == 1:
                    references['strongest-energy'] = (strongest_energy, base[slot_index], correction[slot_index])
                evidence = {}
                for name, (original, a, b) in references.items():
                    adjusted = common.transfer(original, a, b, weight) if weight else original
                    change = (np.abs(adjusted - truth) - np.abs(original - truth)).mean(1)
                    grouped = [float(change[fold].mean()) for fold in folds]
                    evidence[name] = {'mae_change': float(change.mean()), 'fold_wins': sum(x < 0. for x in grouped),
                                      'fold_changes': grouped}
                admissible = not weight or all(x['mae_change'] < 0. and x['fold_wins'] >= 4 for x in evidence.values())
                options.append({'arm': arm, 'weight': weight, 'eligible': admissible, 'evidence': evidence,
                                'worst_mae_change': max(x['mae_change'] for x in evidence.values())})
        selected.append(min((x for x in options if x['eligible']), key=lambda x: x['worst_mae_change']))
        trials.append(options)
    return selected, trials


def run(stage, output):
    data = Development.load(common.PREPARED)
    rgb, outline, rgb_hash = common.rgb_inputs(data)
    geom, geom_stamp = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    labels, point_hash = point_targets(data)
    strong, slots, energy, proof = strong_reference(data)
    raw = ANCHOR.parent / 'positive-gate-results.json'
    baseline_sha = sha256(ANCHOR)
    if read_json(raw)['prediction_ledger_sha256'] != baseline_sha:
        raise ValueError('The fixed development baseline changed.')
    plan = {'seed': common.SEED, 'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
            'rgb_sha256': rgb_hash, 'outline_sha256': sha256(common.FOREGROUND),
            'geometry_feature_sha256': geom_stamp['features_sha256'], 'training_point_cloud_sha256': point_hash,
            'development_baseline_sha256': baseline_sha, 'prediction_images': 1, 'test_evaluations': 0,
            'matched_readout': 'log ridge on original frozen kernels', 'strong_reference': proof,
            'geometry_labels': ['axis-aligned box volume', 'convex hull volume', 'covariance ellipsoid volume'],
            'arms': list(ARMS), 'transfer_grid': list(STRENGTHS),
            'gate': 'negative pooled MAE change and four or five fold wins for matched and archive references'}
    plan_path, lock_path, predictions_path = (output / f for f in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
        shape = (len(data.train), VIEWS)
        oof = {name: np.full((*shape, 2), np.nan) for name in ARMS}
        size_oof = np.full((*shape, 4), np.nan)
        folds = []
        for i, (fit, query) in enumerate(data.folds(common.SEED), 1):
            pred, diagnostic = forecasts(data, rgb, outline, geom, labels, fit, query)
            rows = np.searchsorted(data.train, query)
            for arm, values in pred.items():
                oof[arm][rows] = values
            size_oof[rows] = diagnostic
            folds.append({'fit': fit.tolist(), 'held': query.tolist()})
            print(f'Point-cloud size fold {i}/5 complete.', flush=True)
        if not all(np.isfinite(x).all() for x in (*oof.values(), size_oof)):
            raise ValueError('OOF predictions do not cover all original RGB rows.')
        selected, trials = select(data, oof, strong, slots, energy)
        np.savez_compressed(predictions_path, ids=data.train, frames=data.view_indices[data.train],
                            measured_log_geometry=labels[data.train], predicted_log_geometry=size_oof, **oof)
        size_truth = labels[data.train][:, None, [0, 1, 2, 1]]
        lock = {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(predictions_path), 'folds': folds,
                'selected': selected, 'trials': trials, 'test_evaluations': 0, 'development_evaluations': 0,
                'training_metrics': {name: metrics(data, value, data.train) for name, value in oof.items()},
                'size_log_mae': np.abs(size_oof - size_truth).mean((0, 1)).tolist()}
        atomic_json(lock_path, lock)
        print('Locked:', [(r['arm'], r['weight']) for r in selected], flush=True)
        return

    lock = read_json(lock_path)
    if read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path) or lock['oof_sha256'] != sha256(predictions_path):
        raise ValueError('Training plan or results changed after the lock.')
    if not any(item['weight'] for item in lock['selected']):
        print('Development evaluation skipped because all corrections were locked at zero.', flush=True)
        return
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    values, _ = forecasts(data, rgb, outline, geom, labels, data.train, data.val)
    baseline = open_ledger(ANCHOR, data)
    fitted = baseline.copy()
    for j, row in enumerate(lock['selected']):
        if row['weight']:
            fitted[..., j] = common.transfer(baseline[..., j], values[CONTROL][..., j], values[row['arm']][..., j], row['weight'])
    path = output / 'locked-predictions.csv'
    save_predictions(path, data, fitted, data.val)
    np.testing.assert_array_equal(fitted, open_ledger(path, data))
    result = {'test_evaluations': 0, 'development_evaluations': 1, 'prediction_sha256': sha256(path),
              'training_lock_sha256': sha256(lock_path), 'metrics': metrics(data, fitted, data.val),
              'matched_baseline': metrics(data, baseline, data.val), 'paired': paired(data, baseline, fitted)}
    atomic_json(result_path, result)
    print(f"Locked development composite {result['metrics']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
