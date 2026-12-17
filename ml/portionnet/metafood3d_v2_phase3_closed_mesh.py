"""Lock a single-RGB capped-surface reconstruction comparison on grouped training folds."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, QhullError

from . import metafood3d_v2_seed7_depthpro_compare as depthpro
from . import metafood3d_v2_seed7_depthpro_ridge_replication as ridge
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_grid import OUTPUT as GRID
from .metafood3d_v2_moge_features import FEATURE_NAMES
from .metafood3d_v2_seed7_moge3_spatial import read_grid
from .metafood3d_v2_seed7_prediction_consistency import ANCHOR, MASS
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase3-closed-mesh-v1'
COVERAGE_THRESHOLDS = (.5, .25, .0625, .015625)
CAP_MARGIN = .08
RIDGE_PENALTY = .18
STRENGTHS = (0., .0625, .125, .25, .5, .75, 1.)
RULE = 'negative mean object-level MAE change and at least four improved folds on both references'
ARMS = {'all-grid': ('control', 'normalized-mesh', 'moge-metric-mesh'),
        'matched-depthpro': ('control', 'normalized-mesh', 'moge-metric-mesh', 'depthpro-metric-mesh')}


def cap_mesh(grid):
    coverage = next((t for t in COVERAGE_THRESHOLDS if (grid[6] >= t).sum() >= 6), COVERAGE_THRESHOLDS[-1])
    xyz = grid[:3, grid[6] >= coverage].T.astype(np.float64)
    if len(xyz) < 6:
        return None
    xy, index = np.unique(xyz[:, :2], axis=0, return_index=True)
    if len(xy) < 6:
        return None
    try:
        simplices = Delaunay(xy).simplices.astype(np.int32)
    except QhullError:
        return None
    tail, head = (np.roll(simplices, -i, axis=1).ravel() for i in (0, 1))
    edges = np.column_stack((tail, head))
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    a, b = edges[counts[inverse] == 1].T
    n = len(xy)
    minimum, maximum = np.quantile(xyz[index, 2], (.05, .95))
    front = xyz[index, 2].clip(minimum, maximum)
    backing = maximum + CAP_MARGIN * np.ptp(xy, axis=0).max()
    vertices = np.concatenate((np.column_stack((xy, front)), np.column_stack((xy, np.full(n, backing)))))
    faces = np.concatenate((simplices[:, ::-1], simplices + n, np.column_stack((a, b, b + n)),
                            np.column_stack((a, b + n, a + n))))
    triangles = vertices[faces]
    signed = float(np.einsum('ij,ij->', triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) / 6.)
    p, q, r = xy[simplices].transpose(1, 0, 2)
    twice_area = (q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0])
    integral = float(twice_area @ (backing - front[simplices].mean(1)) / 2.)
    height = backing - minimum
    area = float(twice_area.sum() / 2.)
    directed = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
    _, edge_id, edge_counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    edge_balance = np.bincount(edge_id, weights=np.sign(directed[:, 1] - directed[:, 0]))
    if (min(area, height, signed) <= 0. or np.any(edge_counts != 2) or np.any(edge_balance)
            or not np.isclose(signed, integral, rtol=2.e-9, atol=1.e-11)):
        raise ValueError('Mesh must be oriented and closed, with matching surface and height-integral volumes.')
    return np.log([area, height, signed]), vertices, faces, abs(signed - integral), coverage


def inputs(data, stage):
    rows, grid, grid_stamp = read_grid(data, GRID)
    dense_geometry, dense_stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    depth_slots = depthpro.train_view_slots(data)
    depth_train, depth_stamp = depthpro.read_features(data, 'train', data.train, depth_slots)
    base, ridge_source = ridge.features(data)
    if ridge_source != dense_stamp['features_sha256']:
        raise ValueError('The matched control uses a different MoGe source.')
    sources = {'grid': grid_stamp['archive_sha256'], 'moge_dense': ridge_source,
               'outline': sha256(common.FOREGROUND), 'depthpro_training': depth_stamp['archive_sha256']}
    cohort = data.train if stage == 'train' else data.val
    selected = np.isin(rows // VIEWS, cohort)
    rows, grid = rows[selected], grid.numpy()[selected]
    if stage == 'evaluate':
        depth_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
        depth_train, _ = depthpro.read_features(data, 'dev', data.val, depth_slots)
    depth_rows = (cohort[:, None] * VIEWS + depth_slots).ravel()
    lookup = np.full(len(data.objects) * VIEWS, np.nan)
    lookup[depth_rows] = depth_train[..., depthpro.pilot.DESC.index('log_projected_area_m2')].ravel()
    moge_area = dense_geometry[..., FEATURE_NAMES.index('log_projected_area_m2')].ravel()[rows]
    reconstruction = [cap_mesh(frame) for frame in grid]
    logs = np.stack([result[0] if result is not None else np.full(3, np.nan) for result in reconstruction])
    scale_moge = (moge_area - logs[:, 0]) / 2.
    scale_pro = (lookup[rows] - logs[:, 0]) / 2.
    shape = np.column_stack((logs, logs[:, 2] - 1.5 * logs[:, 0]))
    base = base.reshape(len(data.objects) * VIEWS, -1)[rows]
    volume_moge = logs[:, 2] + 3. * scale_moge + np.log(1.e6)
    volume_pro = logs[:, 2] + 3. * scale_pro + np.log(1.e6)
    features = {'control': base, 'normalized-mesh': np.column_stack((base, shape)),
                'moge-metric-mesh': np.column_stack((base, shape, scale_moge, volume_moge)),
                'depthpro-metric-mesh': np.column_stack((base, shape, scale_pro, volume_pro))}
    closed = [i for i, result in enumerate(reconstruction) if result is not None]
    sample = reconstruction[closed[0]]
    geometry = {'mesh_rows': len(closed), 'sparse_geometry_fallback_rows': len(rows) - len(closed),
                'mesh_volume_replay_max_abs': max(reconstruction[i][3] for i in closed),
                'reduced_coverage_rows': sum(reconstruction[i][4] < COVERAGE_THRESHOLDS[0] for i in closed),
                'median_scale_ratio_depthpro_to_moge': float(np.exp(np.nanmedian(scale_pro - scale_moge)))}
    return rows, features, (volume_moge, volume_pro), sources, geometry, (rows[closed[0]], *sample[1:3])


def forecast(x, fit, held, y, fit_objects):
    rows = x[fit]
    _, object_inverse, counts = np.unique(fit_objects, return_inverse=True, return_counts=True)
    weight = 1. / counts[object_inverse]
    weight /= weight.sum()
    center = weight @ rows
    spread = np.sqrt(weight @ np.square(rows - center)).clip(.04)
    a = ((rows - center) / spread).clip(-5., 5.)
    b = ((x[held] - center) / spread).clip(-5., 5.)
    log_label = np.log1p(y[fit])
    mean = weight @ log_label
    hessian = a.T @ (a * weight[:, None])
    hessian.flat[::len(hessian) + 1] += RIDGE_PENALTY
    beta = np.linalg.solve(hessian, a.T @ (weight * (log_label - mean)))
    return np.expm1((b @ beta + mean).clip(0., 9.3))


def strong_reference(data, rows):
    lock_path, oof = (prior.OUTPUT / filename for filename in ('training-lock.json', 'training-oof.npz'))
    lock = read_json(lock_path)
    result = read_json(prior.OUTPUT / 'results.json')
    if (lock['dataset'] != data.fingerprint or lock['seed'] != common.SEED or lock['test_evaluations']
            or lock['training_oof_sha256'] != sha256(oof) or result['training_lock_sha256'] != sha256(lock_path)):
        raise ValueError('The fixed strong volume proxy differs from the verified RGB and paired-grid experiment.')
    with np.load(oof, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        control = common.transfer(archive['strong_anchor'][..., 0], archive['virtual-scale'][..., 0],
                                  archive['rgb-full'][..., 0], result['choices'][0]['strength'])
    return control[np.searchsorted(data.train, rows // VIEWS), rows % VIEWS], sha256(oof)


def grouped_delta(before, after, labels, ids):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    error = np.abs(after - labels) - np.abs(before - labels)
    return float((np.bincount(inverse, weights=error) / counts).mean())


def select(data, rows, labels, references, predictions):
    trials = []
    for group, group_predictions in predictions.items():
        selected = np.isfinite(group_predictions['control'])
        ids = rows[selected] // VIEWS
        baseline = group_predictions['control'][selected]
        for arm in ARMS[group][1:]:
            proposal = group_predictions[arm][selected]
            for strength in STRENGTHS:
                stats = []
                for control in (baseline, references[selected]):
                    updated = common.transfer(control, baseline, proposal, strength)
                    changes = []
                    for _, held in data.folds(common.SEED):
                        check = np.isin(ids, held)
                        changes.append(grouped_delta(control[check], updated[check], labels[selected][check], ids[check]))
                    overall = grouped_delta(control, updated, labels[selected], ids)
                    stats.append({'mean_mae_change_ml': overall, 'fold_mae_change_ml': changes,
                                  'fold_wins': sum(value < 0. for value in changes)})
                trials.append({'cohort': group, 'arm': arm, 'strength': strength, 'evidence': stats,
                               'eligible': strength == 0. or all(x['mean_mae_change_ml'] < 0. and x['fold_wins'] >= 4 for x in stats)})
    return min((trial for trial in trials if trial['eligible']),
               key=lambda trial: max(x['mean_mae_change_ml'] for x in trial['evidence'])), trials


def train(data, output):
    rows, features, volumes, sources, closure, sample = inputs(data, 'train')
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'source_sha256': sha256(__file__),
            'images_per_prediction': 1, 'test_evaluations': 0, 'development_evaluations': 0,
            'grid_coverage_thresholds': list(COVERAGE_THRESHOLDS), 'cap_margin_fraction': CAP_MARGIN,
            'ridge_penalty': RIDGE_PENALTY, 'strengths': list(STRENGTHS), 'choices': {key: list(value) for key, value in ARMS.items()},
            'rule': RULE, 'inputs': sources, 'development_outputs': 'locked transfer plus direct geometry diagnostics'}
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'experiment-plan.json', plan)
    ids = rows // VIEWS
    labels = data.targets[ids, 0].astype(np.float64)
    strong, strong_hash = strong_reference(data, rows)
    predicted = {group: {arm: np.full(len(rows), np.nan) for arm in arms} for group, arms in ARMS.items()}
    support = {'all-grid': np.isfinite(volumes[0]), 'matched-depthpro': np.isfinite(volumes[1])}
    folds = []
    for fit_ids, held_ids in data.folds(common.SEED):
        fitted, held = np.isin(ids, fit_ids), np.isin(ids, held_ids)
        if np.intersect1d(fit_ids, held_ids).size or not np.isin(fit_ids, data.train).all():
            raise ValueError('Training folds must be disjoint by original specimen.')
        for group, arms in ARMS.items():
            a, b = fitted & support[group], held & support[group]
            for arm in arms:
                predicted[group][arm][b] = forecast(features[arm], a, b, labels, ids[a])
        folds.append({'fit_ids': fit_ids.tolist(), 'held_ids': held_ids.tolist()})
        print(f'Closed reconstruction training fold {len(folds)}/5.', flush=True)
    selected, trials = select(data, rows, labels, strong, predicted)
    oof = output / 'training-oof.npz'
    flattened = {f'{group}__{key}': value for group, arms in predicted.items() for key, value in arms.items()}
    np.savez_compressed(oof, rows=rows, strong=strong, **flattened)
    np.savez_compressed(output / 'closed-mesh-example.npz', row=sample[0], vertices=sample[1], triangles=sample[2])
    summary = {group: {'objects': len(np.unique(ids[eligible])), 'rows': int(eligible.sum()),
                       'object_weighted_mae_ml': {key: grouped_delta(labels[eligible], value[eligible], labels[eligible], ids[eligible])
                                                  for key, value in predicted[group].items()}}
               for group, eligible in support.items()}
    locked = {**plan, 'plan_sha256': sha256(output / 'experiment-plan.json'), 'oof_sha256': sha256(oof),
              'strong_oof_sha256': strong_hash, 'geometry': closure, 'cohorts': summary, 'folds': folds,
              'selected': selected, 'trials': trials}
    atomic_json(output / 'training-lock.json', locked)
    print(f'Closed mesh training complete: {summary}; selected {selected}.', flush=True)


def evaluate(data, output):
    lock_path = output / 'training-lock.json'
    lock = read_json(lock_path)
    if (lock['source_sha256'] != sha256(__file__) or lock['dataset'] != data.fingerprint
            or lock['plan_sha256'] != sha256(output / 'experiment-plan.json')
            or lock['oof_sha256'] != sha256(output / 'training-oof.npz')):
        raise ValueError('The training-only choice and matched recipe must be unchanged before development scoring.')
    anchor_results = read_json(MASS / 'positive-gate-results.json')
    if (anchor_results['prediction_ledger_sha256'] != sha256(ANCHOR)
            or anchor_results['dataset'] != data.fingerprint or anchor_results['test_evaluations']):
        raise ValueError('Current development reference identity changed.')
    train_rows, train_features, train_volumes, train_sources, _, _ = inputs(data, 'train')
    dev_rows, dev_features, dev_volumes, dev_sources, closure, _ = inputs(data, 'evaluate')
    expected = (data.val[:, None] * VIEWS + np.arange(VIEWS)).ravel()
    if train_sources != lock['inputs'] or dev_sources != train_sources or not np.array_equal(dev_rows, expected):
        raise ValueError('Development mesh rows or frozen feature sources changed.')
    rows = np.r_[train_rows, dev_rows]
    y = np.zeros(len(rows))
    y[:len(train_rows)] = data.targets[train_rows // VIEWS, 0]
    dev_supported = np.isfinite(dev_volumes[0])
    held = np.r_[np.zeros(len(train_rows), dtype=bool), dev_supported]
    anchor = open_ledger(ANCHOR, data)
    out = anchor.copy()
    choice = lock['selected']
    support = np.isfinite(train_volumes[0 if choice['cohort'] == 'all-grid' else 1])
    fit = np.r_[support, np.zeros(len(dev_rows), dtype=bool)]
    direct = {}
    for key in ARMS[choice['cohort']]:
        bank = np.concatenate((train_features[key], dev_features[key]))
        direct[key] = np.full(len(dev_rows), np.nan)
        direct[key][dev_supported] = forecast(bank, fit, held, y, rows[fit] // VIEWS)
        direct[key] = direct[key].reshape(len(data.val), VIEWS)
    if choice['strength']:
        corrected = common.transfer(out[..., 0], direct['control'], direct[choice['arm']], choice['strength'])
        out[..., 0] = np.where(np.isfinite(corrected), corrected, out[..., 0])
    ledger = output / 'locked-closed-mesh.csv'
    save_predictions(ledger, data, out, data.val)
    replay = open_ledger(ledger, data)
    np.testing.assert_allclose(replay, out, atol=1.e-10, rtol=0.)
    diagnostics = {**direct, 'metric-moge-before-regression': np.exp(dev_volumes[0]).reshape(len(data.val), VIEWS),
                  'metric-depthpro-before-regression': np.exp(dev_volumes[1]).reshape(len(data.val), VIEWS)}
    diagnostics_path = output / 'geometry-diagnostics.npz'
    np.savez_compressed(diagnostics_path, row_ids=dev_rows, **diagnostics)
    truth = data.targets[data.val, None, 0]
    result = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
              'training_lock_sha256': sha256(lock_path), 'geometry_diagnostic_sha256': sha256(diagnostics_path),
              'prediction_ledger_sha256': sha256(ledger), 'development_geometry': closure, 'selected': choice,
              'incumbent': metrics(data, anchor, data.val), 'candidate': metrics(data, replay, data.val),
              'paired_vs_incumbent': paired(data, anchor, replay),
              'development_diagnostic_volume_mae_ml': {key: float(np.nanmean(np.abs(value - truth)))
                                                       for key, value in diagnostics.items()}}
    atomic_json(output / 'results.json', result)
    print(f'Closed mesh locked development composite {result["candidate"]["selection_score"]:.8%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    dataset = Development.load(common.PREPARED)
    {'train': train, 'evaluate': evaluate}[args.stage](dataset, args.output)
