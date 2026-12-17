"""Train a single-RGB estimator of how a food fills a 3D box along its longest axis."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from . import metafood3d_v2_phase4_shape as older_shape
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_selective_heat_guard as incumbent
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase4_shape import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-single-view-slice-fill-v1')
SLICES = (np.arange(7) + .5) / 7.
WEIGHTS = np.array((2., 2., 2., 1.)) / 7.
METHODS = ('direct', 'box-average-fill', 'scalar-fill', 'slice-fill', 'class-shuffled-slice-fill', 'slice-energy-density')
STRENGTHS = (.125, .25, .5, .75, 1.)


def mirror_profile(values):
    return (.5 * (values + values[::-1]))[:4]


def cross_sections(points):
    _, axis = np.linalg.eigh(np.cov(points.T))
    rotated = points @ axis[:, ::-1]
    minimum, maximum = rotated.min(0), rotated.max(0)
    size = maximum - minimum
    hull = ConvexHull(rotated)
    edges = np.unique(np.sort(hull.simplices[:, (0, 1, 2, 0, 2, 1)].reshape(-1, 2), axis=1), axis=0)
    a, b = (rotated[edges[:, i]] for i in (0, 1))
    values = []
    for q in SLICES:
        t = minimum[0] + size[0] * q
        crosses = ((a[:, 0] < t) & (b[:, 0] > t)) | ((b[:, 0] < t) & (a[:, 0] > t))
        left, right = a[crosses], b[crosses]
        section = left + ((t - left[:, 0]) / (right[:, 0] - left[:, 0]))[:, None] * (right - left)
        try:
            values.append(ConvexHull(section[:, 1:]).volume / (size[1] * size[2]))
        except QhullError:
            values.append(0.)
    exact_fill = hull.volume / size.prod()
    return np.r_[np.log(size.prod()), np.log(exact_fill), mirror_profile(np.array(values))]


def point_labels(data):
    source = data.root / 'geometry.npz'
    digest = sha256(source)
    if digest != read_json(data.root / 'dataset.json')['cache_sha256'][source.name]:
        raise ValueError('Unexpected source point clouds.')
    rows = data.view_indices[data.train, 0] // VIEWS
    with np.load(source, allow_pickle=False) as archive:
        xyz = archive['points'][rows].astype(np.float64)
        extents = archive['extents'][rows].astype(np.float64)
    radius = np.median(extents / np.ptp(xyz, axis=1), axis=1)
    labels = np.full((len(data.objects), 6), np.nan)
    labels[data.train] = np.array([cross_sections(points * r) for points, r in zip(xyz, radius, strict=True)])
    if not np.isfinite(labels[data.train]).all() or np.any(labels[data.train, 2:] > 1. + 1.e-6):
        raise ValueError('Invalid training cross-sections.')
    return labels, digest


def contour_profile(image):
    fg = np.max(image, axis=-1).reshape(56, 4, 56, 4).max((1, 3)) > 2
    coords = np.column_stack(np.nonzero(fg)).astype(np.float32)
    if len(coords) < 5:
        return np.zeros(7)
    xy = coords - coords.mean(0)
    eigen, orientation = np.linalg.eigh(xy.T @ xy)
    rect = xy @ orientation[:, ::-1]
    spans = np.ptp(rect, axis=0).clip(1.)
    loc = (rect[:, 0] - rect[:, 0].min()) / spans[0]
    width = np.zeros(7)
    for s in range(7):
        interval = rect[np.minimum((loc * 7).astype(int), 6) == s, 1]
        if len(interval):
            width[s] = np.ptp(interval) / spans[1]
    return np.r_[mirror_profile(width), eigen[0] / max(eigen[1], .01), len(coords) / np.prod(spans),
                 abs(orientation[0, -1])]


def profile_bank(data, ids, cached=None):
    source = data.rgb_cache()
    result = np.zeros((len(data.objects), VIEWS, 7)) if cached is None else cached
    for i in ids:
        result[i] = np.stack([contour_profile(source[view]) for view in data.view_indices[i]])
    return result


def predictions(data, bank, labels, fit, held):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('A point-cloud label from a held food reached fitting.')
    visual, outline, geo, shape = bank
    v, o, d, p = (fit_function(field, fit, held) for fit_function, field in
                  ((common.visual_kernel, visual), (common.physical_kernel, outline),
                   (common.physical_kernel, geo), (common.physical_kernel, shape)))
    relative = common.physical_kernel(older_shape.shape_inputs(geo), fit, held)

    def read(weights, truth):
        kernels = (v, o, d, p, relative)
        gram, cross = (sum(w * fields[i] for w, fields in zip(weights, kernels, strict=True)) for i in (0, 1))
        return common.readout(gram, cross, truth)[0]

    truth = np.log(data.targets[fit].astype(np.float64).clip(.01))
    box, exact_fill = labels[fit, :2].T
    hull = box + exact_fill
    support = (1., .40, .30, .20, 0.)
    size = read((.35, .50, .75, 0., 0.), box[:, None])[:, 0]
    scalar = read((.85, 0., 0., .25, .30), exact_fill[:, None])[:, 0].clip(-4., 0.)
    correction = read((1., .05, 0., .15, .25), truth - hull[:, None])
    portions = labels[fit, 2:].clip(.005, .995)
    logit = np.log(portions / (1. - portions))
    classes = data.classes[fit]
    permuted = np.arange(len(fit))
    rng = np.random.default_rng(27)
    for kind in np.unique(classes):
        group = rng.permutation(np.flatnonzero(classes == kind))
        permuted[group] = np.roll(group, 1)
    slices = read((.85, 0., 0., .25, .30), np.column_stack((logit, logit[permuted])))
    slices = 1. / (1. + np.exp(-slices.clip(-6., 6.)))
    original, shuffled = (np.log(slices[:, i:i + 4] @ WEIGHTS) for i in (0, 4))
    volume_density = read((1., .10, 0., .18, .15), (truth[:, 1] - truth[:, 0])[:, None])[:, 0]
    out = {
        'direct': read(support, truth),
        'box-average-fill': (size + float(np.median(exact_fill)))[:, None] + correction,
        'scalar-fill': (size + scalar)[:, None] + correction,
        'slice-fill': (size + original)[:, None] + correction,
        'class-shuffled-slice-fill': (size + shuffled)[:, None] + correction,
    }
    out['slice-energy-density'] = np.column_stack((out['slice-fill'][:, 0], out['slice-fill'][:, 0] + volume_density))
    out = {k: np.exp(v.clip(-5., 9.3)).reshape(len(held), VIEWS, 2) for k, v in out.items()}
    return out, np.exp(np.column_stack((scalar, original, shuffled))).reshape(len(held), VIEWS, 3)


def select(data, anchor, slots, oof, groups):
    truth = data.targets[data.train, None].astype(np.float64)
    by_endpoint = []
    for index in (0, 1):
        candidates = []
        for method, fork in oof.items():
            if method == 'direct':
                continue
            pick = (np.arange(len(data.train))[:, None], slots, index)
            for strength in STRENGTHS:
                before = anchor[..., index]
                base, proposal = oof['direct'][pick], fork[pick]
                y = truth[..., index]
                new = common.transfer(before, base, proposal, strength)
                delta = abs(new - y) - abs(before - y)
                average = float(delta.mean())
                grouped = [float(delta[held].mean()) for held in groups]
                candidates.append({'method': method, 'strength': strength, 'overall_delta': average, 'fold_deltas': grouped,
                                   'eligible': average < 0. and sum(d < 0. for d in grouped) >= 4})
        ranked = sorted(candidates, key=lambda r: r['overall_delta'])
        by_endpoint.append({'locked': next((r for r in ranked if r['eligible']), None), 'best_exploration': ranked[0],
                            'trials': ranked})
    return by_endpoint


def run(stage):
    data = Development.load(PREPARED)
    visual, outline, dino = common.rgb_inputs(data)
    depth, stamp = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    targets, cloud_hash = point_labels(data)
    phase6, other, _, prev, latest, slots, baseline_receipt = incumbent.load(data)
    folds = list(data.folds(7))
    ledger = incumbent.tail.OUTPUT / 'locked-predictions.csv'
    if sha256(ledger) != baseline_receipt['previous_development_ledger_sha256']:
        raise ValueError('The signed baseline changed.')
    proof = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'dino_sha256': dino,
             'depth_sha256': stamp['features_sha256'], 'geometry_sha256': cloud_hash,
             'baseline_sha256': sha256(ledger), 'training_base_source': baseline_receipt,
             'images_per_prediction': 1, 'historical_test_evaluations': 0}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUT / 'training-lock.json'
    archive_path = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        features = profile_bank(data, data.train)
        bank = visual, outline, depth, features
        anchor = np.full_like(phase6, np.nan)
        oof = {k: np.full((len(data.train), VIEWS, 2), np.nan) for k in METHODS}
        occupancy = np.full((len(data.train), VIEWS, 3), np.nan)
        group = []
        for i, (fit, held) in enumerate(folds, 1):
            f, h = (np.searchsorted(data.train, rows) for rows in (fit, held))
            group.append(h)
            anchor[h], _ = incumbent.parent_predictions(phase6[f], other[f], data.targets[fit].astype(np.float64),
                                                        phase6[h], other[h], prev, latest, (0, 1))
            arm, fill = predictions(data, bank, targets, fit, held)
            occupancy[h] = fill
            for name, values in arm.items():
                oof[name][h] = values
            print(f'Cross-sections fold {i}/5 completed.', flush=True)
        if not all(np.isfinite(x).all() for x in (anchor, occupancy, *oof.values())):
            raise ValueError('Missing out-of-fold predictions.')
        choices = select(data, anchor, slots, oof, group)
        truth = targets[data.train]
        diagnostic = {'section_integration_vs_exact_hull_fill_mae': float(abs(truth[:, 2:] @ WEIGHTS - np.exp(truth[:, 1])).mean()),
                      'true_fill_prediction_mae': abs(occupancy - np.exp(truth[:, None, 1:2])).mean((0, 1)).tolist()}
        np.savez_compressed(archive_path, ids=data.train, slots=slots, anchor=anchor, occupancy=occupancy, **oof)
        atomic_json(lock_path, {**proof, 'oof_sha256': sha256(archive_path), 'choices': choices, 'train_shape': diagnostic,
                               'oof_metrics': {key: metrics(data, val, data.train) for key, val in oof.items()}})
        print({n: {k: record[k] for k in ('locked','best_exploration')} for n, record in enumerate(choices)}, flush=True)
        return

    lock = read_json(lock_path)
    if any(lock.get(k) != v for k, v in proof.items()) or lock['oof_sha256'] != sha256(archive_path):
        raise ValueError('The training lock does not match its sources.')
    features = profile_bank(data, np.r_[data.train, data.val])
    dev, _ = predictions(data, (visual, outline, depth, features), targets, data.train, data.val)
    anchor = open_ledger(ledger, data)
    out = {'original': metrics(data, anchor, data.val), 'matched_readout': {k: metrics(data, v, data.val) for k, v in dev.items()}}
    for key in ('locked', 'best_exploration'):
        modified = anchor.copy()
        for endpoint, arm in enumerate(lock['choices']):
            rule = arm[key]
            if rule is not None:
                modified[..., endpoint] = common.transfer(anchor[..., endpoint], dev['direct'][..., endpoint],
                                                           dev[rule['method']][..., endpoint], rule['strength'])
        destination = OUTPUT / f'{key}-predictions.csv'
        save_predictions(destination, data, modified, data.val)
        np.testing.assert_array_equal(open_ledger(destination, data), modified)
        out[key] = {'metrics': metrics(data, modified, data.val), 'paired': paired(data, anchor, modified),
                    'ledger_sha256': sha256(destination)}
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock_path), 'comparison': out,
                                         'historical_test_evaluations': 0})
    print(out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
