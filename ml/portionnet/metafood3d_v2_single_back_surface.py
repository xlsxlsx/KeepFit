"""Compare flat and curved back closures from a single image's MoGe-3 surface."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
import torch

from . import metafood3d_v2_phase3_closed_mesh as flat
from . import metafood3d_v2_pointcloud_thickness as scanner
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-single-back-surface-v1')
ARMS = ('visible', 'flat', 'ellipse', 'pooled-prior', 'visual-prior')
STRENGTHS = (0., .125, .25, .5, .75, 1.)
BINS = np.linspace(0., 1., 8)


def radial_coordinates(boundary, samples):
    edges = ConvexHull(boundary).equations
    inward = -(samples @ edges[:, :2].T + edges[:, 2]).max(1)
    return (inward / np.max(inward).clip(1.e-8)).clip(0., 1.)


def cloud_profiles(data):
    archive = data.root / 'geometry.npz'
    digest = sha256(archive)
    if digest != read_json(data.root / 'dataset.json')['cache_sha256'][archive.name]:
        raise ValueError('Native training clouds changed.')
    with np.load(archive, allow_pickle=False) as bank:
        index = data.view_indices[data.train, 0] // VIEWS
        points = bank['points'][index].astype(np.float64)
        extents = bank['extents'][index].astype(np.float64)
    radius = np.median(extents / np.ptp(points, axis=1), axis=1)
    clouds = points * radius[:, None, None]
    np.testing.assert_allclose(np.ptp(clouds, axis=1), extents, rtol=1.e-5)
    shapes = []
    for cloud in clouds:
        surface = ConvexHull(cloud).equations
        profiles = []
        for d in range(3):
            front, rear = scanner.range_on_rays(cloud, surface, d)
            axes = [i for i in range(3) if i != d]
            projection = ConvexHull(cloud[:, axes])
            radial = radial_coordinates(cloud[:, axes][projection.vertices], front[:, axes])
            relative_depth = (rear[:, d] - front[:, d]) / np.sqrt(projection.volume)
            group = np.digitize(radial, BINS[1:-1])
            mid = (BINS[:-1] + BINS[1:]) / 2.
            valid = np.unique(group)
            medians = [np.median(relative_depth[group == k]) for k in valid]
            profiles.append(np.interp(mid, mid[valid], medians).clip(.005))
        shapes.append(np.median(profiles, axis=0))
    return np.stack(shapes), digest


def surface_features(grid):
    # Reuse the actual Phase 3 front, silhouette, triangles and flat closure.
    mesh = flat.cap_mesh(grid)
    if mesh is None:
        return None
    stamp, vertices, faces, _, _ = mesh
    n = len(vertices) // 2
    xyz = vertices[:n]
    front = faces[(faces < n).all(1)]
    triangles = xyz[front]
    centroids = triangles.mean(1)
    delta1, delta2 = (triangles[:, k, :2] - triangles[:, 0, :2] for k in (1, 2))
    areas = abs(delta1[:, 0] * delta2[:, 1] - delta1[:, 1] * delta2[:, 0]) / 2.
    radial = radial_coordinates(xyz[:, :2], centroids[:, :2])
    return stamp, centroids[:, 2], areas, radial, np.min(xyz[:, 2])


def apparent(x, profiles, rgb, ids, fit, support):
    donors = np.searchsorted(ids, fit)
    if not np.array_equal(ids[donors], fit):
        raise ValueError('Every prior donor must be an original training specimen.')
    center = rgb[fit].mean((0, 1))
    donor = common.unit(rgb[fit].mean(1) - center)
    query = common.unit(x - center) @ donor.T
    query[support[:, None] == fit[None, :]] = -np.inf
    picks = np.argpartition(query, -12, axis=1)[:, -12:]
    similarity = np.take_along_axis(query, picks, 1)
    weight = np.exp(8. * (similarity - np.max(similarity, axis=1, keepdims=True)))
    conditional = np.einsum('ri,rik->rk', weight / weight.sum(1, keepdims=True), profiles[donors[picks]])
    return np.median(profiles[donors], axis=0), conditional


def closure_fields(surface, thickness):
    log_area, front, weights, inward, near = surface[0][0], *surface[1:]
    depth = np.sqrt(np.exp(log_area)) * thickness
    return logs(log_area, np.max(front + depth) - near, weights @ depth)


def logs(log_area, height, volume):
    value = np.log(volume)
    return np.array([log_area, np.log(height), value, value - 1.5 * log_area])


def bank(visible, surfaces, rgb, row_ids, fit, train_ids, profiles):
    positions = row_ids // VIEWS
    # Each test row reads only its own photograph's single-image embedding.
    queries = rgb[positions, row_ids % VIEWS]
    generic, matched = apparent(queries, profiles, rgb, train_ids, fit, positions)
    midpoint = (BINS[1:] + BINS[:-1]) / 2.
    addons = {arm: [] for arm in ARMS[1:]}
    for i, surface in enumerate(surfaces):
        stamp, _, weights, inward, _ = surface
        average = weights @ np.interp(inward, midpoint, generic) / weights.sum()
        elliptical = np.sqrt((1. - np.square(1. - inward)).clip(1.e-8))
        elliptical *= average * weights.sum() / (weights @ elliptical)
        addons['flat'].append(logs(*np.r_[stamp[0], np.exp(stamp[1:])]))
        addons['ellipse'].append(closure_fields(surface, elliptical))
        addons['pooled-prior'].append(closure_fields(surface, np.interp(inward, midpoint, generic)))
        addons['visual-prior'].append(closure_fields(surface, np.interp(inward, midpoint, matched[i])))
    return {'visible': visible, **{name: np.column_stack((visible, field)) for name, field in addons.items()}}


def qualify(anchor, predictions, actual, folds):
    table = []
    for arm in ARMS[2:]:
        for strength in STRENGTHS:
            after = common.transfer(anchor, predictions['flat'], predictions[arm], strength)
            loss = abs(after - actual) - abs(anchor - actual)
            gains = [float(loss[keep].mean()) for keep in folds]
            table.append({'method': arm, 'weight': strength, 'oof_delta_ml': float(loss.mean()),
                          'fold_delta_ml': gains, 'qualified': bool(strength == 0 or (loss.mean() < 0 and sum(x < 0 for x in gains) >= 4))})
    eligible = [x for x in table if x['qualified']]
    return min(eligible, key=lambda x: x['oof_delta_ml']), table


def run(stage):
    torch.set_num_threads(3)
    data = Development.load(PREPARED)
    profile, digest = cloud_profiles(data)
    rows, features, grid_spec = flat.read_grid(data, flat.GRID)
    split = data.train if stage == 'train' else np.r_[data.train, data.val]
    keep = np.isin(rows // VIEWS, split)
    rows, features = rows[keep], features.numpy()[keep]
    prepared = [surface_features(value) for value in features]
    supported = np.array([x is not None for x in prepared])
    rows, surfaces = rows[supported], [x for x in prepared if x is not None]
    ids = rows // VIEWS
    rgb, outline, rgb_sha = common.rgb_inputs(data)
    geo, depth = common.checked_moge(flat.dense.DENSE, data, flat.dense.WEIGHT_SHA256)
    base = np.column_stack((outline[ids, rows % VIEWS, :16], geo[ids, rows % VIEWS][:, flat.ridge.pilot.MOGE]))
    inputs = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'grid_sha256': grid_spec['archive_sha256'],
              'dense_sha256': depth['features_sha256'], 'rgb_sha256': rgb_sha, 'training_cloud_sha256': digest,
              'images_per_prediction': 1, 'historical_test_evaluations': 0}
    training_rows = np.isin(ids, data.train)
    # This archived reference is the direct predecessor of the Phase 3 incumbent.
    anchor_oof, anchor_sha = flat.strong_reference(data, rows[training_rows])
    anchor_path = flat.ANCHOR
    inputs.update({'anchor_oof_sha256': anchor_sha, 'anchor_sha256': sha256(anchor_path)})
    mask_target = data.targets[ids, 0].astype(np.float64)
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        predictions = {key: np.full(len(ids), np.nan) for key in ARMS}
        folds = []
        for f, h in data.folds(common.SEED):
            left, right = np.isin(ids, f), np.isin(ids, h)
            variants = bank(base, surfaces, rgb[0], rows, f, data.train, profile)
            for variant, x in variants.items():
                predictions[variant][right] = flat.forecast(x, left, right, mask_target, ids[left])
            folds.append(right)
            print(f'Back closure training fold {len(folds)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in predictions.values()):
            raise ValueError('A valid training prediction is missing.')
        choice, trials = qualify(anchor_oof, predictions, mask_target, folds)
        direct = {name: float(abs(value - mask_target).mean()) for name, value in predictions.items()}
        atomic_json(lock_path, {**inputs, 'oof_volume_mae_ml': direct, 'locked_transfer': choice, 'trials': trials,
                                'training_rows': len(rows), 'development_evaluations': 0})
        print('Single RGB training MAE:', direct, 'transfer:', choice, flush=True)
        return

    lock = read_json(lock_path)
    if any(lock[key] != value for key, value in inputs.items()):
        raise ValueError('Inputs differ from the frozen training choice.')
    variants = bank(base, surfaces, rgb[0], rows, data.train, data.train, profile)
    evaluate = ~training_rows
    predictions = {key: flat.forecast(x, training_rows, evaluate, mask_target, ids[training_rows])
                   for key, x in variants.items()}
    direct = {name: float(abs(value - mask_target[evaluate]).mean()) for name, value in predictions.items()}
    choice = lock['locked_transfer']
    anchor = open_ledger(anchor_path, data)
    adjusted = anchor.copy()
    index = np.searchsorted(data.val, ids[evaluate]), rows[evaluate] % VIEWS
    if choice['weight']:
        adjusted[index[0], index[1], 0] = common.transfer(anchor[index][..., 0], predictions['flat'], predictions[choice['method']], choice['weight'])
    ledger = OUTPUT / 'predictions.csv'
    save_predictions(ledger, data, adjusted, data.val)
    np.testing.assert_allclose(open_ledger(ledger, data), adjusted, rtol=0., atol=1.e-10)
    available = {'row_ids': rows[evaluate], 'volume_label_ml': mask_target[evaluate], **predictions}
    diagnostic = OUTPUT / 'matched-predictions.npz'
    np.savez_compressed(diagnostic, **available)
    atomic_json(OUTPUT / 'results.json', {**inputs, 'training_lock_sha256': sha256(lock_path),
                'locked_transfer': choice, 'supported_views': int(evaluate.sum()),
                'dev_direct_matched_volume_mae_ml': direct,
                'reference': metrics(data, anchor, data.val), 'candidate': metrics(data, adjusted, data.val),
                'paired_vs_reference': paired(data, anchor, adjusted),
                'prediction_sha256': sha256(ledger), 'diagnostic_sha256': sha256(diagnostic)})
    print('Single RGB development MAE:', direct, 'locked:', metrics(data, adjusted, data.val), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
