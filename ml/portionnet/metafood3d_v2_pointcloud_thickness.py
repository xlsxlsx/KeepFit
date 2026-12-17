"""Compare thickness measured from single or paired simulated depth scans."""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-pointcloud-thickness-v1')
YAW = (0, 45, 90, 135)
PITCH = .004
METHODS = ('known-class-outline', 'front-depth', 'front-depth-with-shape-prior', 'front-and-side-depth', 'front-and-rear-depth')


def range_on_rays(points, equations, depth_axis):
    pixels = [i for i in range(3) if i != depth_axis]
    exposed = points[:, pixels]
    axes = [np.arange(np.ceil(low / PITCH), np.floor(high / PITCH) + 1) * PITCH
            for low, high in zip(exposed.min(0), exposed.max(0), strict=True)]
    positions = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 2)
    n = equations[:, depth_axis]
    intercept = positions @ equations[:, pixels].T + equations[:, 3]
    positive, negative = n > 1.e-9, n < -1.e-9
    far = (-intercept[:, positive] / n[positive]).min(axis=1)
    near = (-intercept[:, negative] / n[negative]).max(axis=1)
    hits = (near <= far) & (intercept[:, ~(positive | negative)] <= 1.e-9).all(axis=1)
    if np.sum(hits) < 2:
        raise ValueError('The synthetic depth camera could not see enough points.')
    xyz = np.empty((int(hits.sum()), 3))
    xyz[:, pixels] = positions[hits]
    xyz[:, depth_axis] = near[hits]
    reverse = xyz.copy()
    reverse[:, depth_axis] = far[hits]
    np.testing.assert_array_less(points[:, depth_axis].min() - 1.e-7, xyz[:, depth_axis])
    np.testing.assert_array_less(reverse[:, depth_axis], points[:, depth_axis].max() + 1.e-7)
    return xyz, reverse


def scan(points):
    measurements = []
    for degrees in YAW:
        angle = np.deg2rad(degrees)
        sine, cosine = np.sin(angle), np.cos(angle)
        rotated = points @ np.array([[cosine, 0., -sine], [0., 1., 0.], [sine, 0., cosine]])
        planes = ConvexHull(rotated).equations
        front, rear = range_on_rays(rotated, planes, 2)
        side, _ = range_on_rays(rotated, planes, 0)
        hidden = front[:, 0] < np.quantile(front[:, 0], .33)
        views = []
        for first in (front, front[~hidden]):
            w, h, d = np.ptp(first, axis=0)
            spans = (np.ptp(np.r_[first, surface][:, 2]) for surface in (side, rear))
            full = np.ptp(rotated[:, 2])
            views.append((w, h, len(first) * PITCH ** 2, d, *spans, full, 1. - len(first) / len(front)))
        measurements.append(views)
    return np.asarray(measurements)


def calibrated_regression(x, y, queries):
    x = np.log(x.clip(1.e-6))
    center = x.mean(0)
    spread = x.std(0).clip(.1)
    z = (x - center) / spread
    truth = np.log1p(y)
    system = z.T @ z + .03 * len(z) * np.eye(z.shape[1])
    state = np.linalg.solve(system, z.T @ (truth - truth.mean()))
    return np.expm1((truth.mean() + (np.log(queries.clip(1.e-6)) - center) / spread @ state).clip(0., 9.3))


def thickness_guess(train, query, fit_class, query_class, use_depth=False):
    def scale(a):
        if use_depth:
            return a[..., 3].clip(PITCH * .5)
        return np.sqrt((a[..., 0] * a[..., 1]).clip(1.e-12))

    reference = train[..., 6] / scale(train)
    default = np.median(reference)
    typical = {label: np.median(reference[fit_class == label]) for label in np.unique(fit_class)}
    return scale(query) * np.array([typical.get(label, default) for label in query_class])[:, None]


def run():
    data = Development.load(PREPARED)
    path = data.root / 'geometry.npz'
    cache_hash = sha256(path)
    if cache_hash != read_json(data.root / 'dataset.json')['cache_sha256'][path.name]:
        raise ValueError('Prepared source geometry changed.')
    lookup = data.view_indices[:, 0] // VIEWS
    with np.load(path, allow_pickle=False) as archive:
        normalized = archive['points'][lookup].astype(np.float64)
        original = archive['extents'][lookup]
    radius = np.median(original / np.ptp(normalized, axis=1), axis=1)
    points = normalized * radius[:, None, None]
    np.testing.assert_allclose(np.ptp(points, axis=1), original, rtol=1.e-5)
    scans = np.stack([scan(cloud) for cloud in points])
    reports, ledger = {}, []
    volumes = np.repeat(data.targets[data.train, 0], len(YAW)).astype(np.float64)
    truth = data.targets[data.val, 0, None].astype(np.float64)
    train_class, dev_class = data.classes[data.train], data.classes[data.val]
    for i, condition in enumerate(('clear-front', 'partly-hidden-front')):
        fit, query = scans[data.train, :, i], scans[data.val, :, i]
        actual = query[..., 6]
        shape_prior = thickness_guess(fit, query, train_class, dev_class)
        depth_prior = thickness_guess(fit, query, train_class, dev_class, use_depth=True)
        prior_fit = np.empty(fit.shape[:2])
        prior_depth_fit = np.empty_like(prior_fit)
        for kept, held in data.folds(7):
            k, h = (np.searchsorted(data.train, part) for part in (kept, held))
            prior_fit[h] = thickness_guess(fit[k], fit[h], train_class[k], train_class[h])
            prior_depth_fit[h] = thickness_guess(fit[k], fit[h], train_class[k], train_class[h], use_depth=True)
        measured = (shape_prior, query[..., 3], (shape_prior + depth_prior) / 2., query[..., 4], query[..., 5])
        fit_depths = (prior_fit, fit[..., 3], (prior_fit + prior_depth_fit) / 2., fit[..., 4], fit[..., 5])
        by_method = {}
        # For the volume readout, the plain outline gets the same projected sizes as every depth arm.
        for name, depth, fit_depth in zip(METHODS, measured, fit_depths, strict=True):
            a = np.dstack((fit[..., :3], fit_depth)).reshape(-1, 4)
            b = np.dstack((query[..., :3], depth)).reshape(-1, 4)
            volume = calibrated_regression(a, volumes, b).reshape(actual.shape)
            error = abs(depth / actual - 1.) * 100.
            by_method[name] = {'thickness_median_absolute_pct': float(np.median(error)),
                               'thickness_mean_absolute_pct': float(error.mean()),
                               'volume_mae_ml': float(abs(volume - truth).mean()),
                               'thickness_p90_absolute_pct': float(np.quantile(error, .9))}
            for k, owner in enumerate(data.val):
                for slot, angle in enumerate(YAW):
                    ledger.append((condition, name, data.objects[owner]['object_id'], angle, query[k, slot, 7],
                                   actual[k, slot], depth[k, slot], truth[k, 0], volume[k, slot]))
        reports[condition] = {'mean_hidden_fraction': float(query[..., 7].mean()), 'scores': by_method}
        print(condition, by_method, flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictions = OUTPUT / 'paired-predictions.csv'
    with predictions.open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('condition', 'method', 'object_id', 'yaw_deg', 'hidden_front_fraction',
                         'truth_thickness_native', 'estimated_thickness_native', 'truth_volume_ml', 'estimated_volume_ml'))
        writer.writerows(ledger)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'geometry_sha256': cache_hash, 'script_sha256': sha256(__file__),
                'training_objects': len(data.train), 'development_objects': len(data.val), 'pitch_in_native_units': PITCH,
                'yaw_deg': YAW, 'historical_test_evaluations': 0, 'prediction_sha256': sha256(predictions), 'results': reports,
                'note': 'Known pose and common scene scale are given. The camera only returns the first hit on a convex enclosure.'})


if __name__ == '__main__':
    run()
