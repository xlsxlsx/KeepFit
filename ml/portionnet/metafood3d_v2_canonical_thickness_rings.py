"""Predict a canonical center-to-edge thickness profile from one unregistered RGB."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_selective_heat_guard as strong
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase4_shape import DENSE, WEIGHT_SHA256
from .metafood3d_v2_selective_view_next import ranges
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-canonical-thickness-rings-v1')
GRID = 32
BINS = (0., .35, .65, .85, 1.000001)
COORDINATES = (np.indices((GRID, GRID)).reshape(2, -1).T + .5) / GRID
RING = np.searchsorted(BINS, (2. * abs(COORDINATES - .5)).max(1), side='right') - 1
WEIGHT = np.bincount(RING) / len(RING)
METHODS = ('direct', 'typical-thickness', 'one-thickness', 'local-thickness', 'class-shuffled-local')
STRENGTHS = (.125, .25, .5, .75, 1.)


def cloud_teacher(points):
    centered = points - points.mean(0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    rotated = centered @ axes[:, ::-1]
    low, high = rotated.min(0), rotated.max(0)
    spans = high - low
    hull = ConvexHull(rotated)
    plane = hull.equations
    xy = low[:2] + COORDINATES * spans[:2]
    intercept = xy @ plane[:, :2].T + plane[:, 3]
    slope = plane[:, 2]
    forward, backward = slope > 1e-9, slope < -1e-9
    upper = np.min(-intercept[:, forward] / slope[forward], axis=1)
    lower = np.max(-intercept[:, backward] / slope[backward], axis=1)
    vertical = (intercept[:, ~(forward | backward)] <= 1e-9).all(axis=1)
    segment = np.where(vertical, (upper - lower).clip(0.), 0.) / spans[2]
    bands = np.bincount(RING, weights=segment) / np.bincount(RING)
    box = spans.prod()
    return np.r_[np.log(box), np.log(hull.volume / box), bands]


def teachers(data, ids):
    file = data.root / 'geometry.npz'
    digest = sha256(file)
    if digest != read_json(data.root / 'dataset.json')['cache_sha256'][file.name]:
        raise ValueError('The checked point-cloud archive changed.')
    index = data.view_indices[ids, 0] // VIEWS
    with np.load(file, allow_pickle=False) as source:
        xyz = source['points'][index].astype(np.float64)
        extents = source['extents'][index]
    radius = np.median(extents / np.ptp(xyz, axis=1), axis=1)
    results = np.stack([cloud_teacher(cloud * r) for cloud, r in zip(xyz, radius, strict=True)])
    if not np.isfinite(results).all() or (results[:, 2:] < 0.).any() or (results[:, 2:] > 1.000001).any():
        raise ValueError('A canonical thickness label exceeds its enclosing shape.')
    return results, digest


def contour_rings(rgb):
    mask = rgb.max(-1).reshape(56, 4, 56, 4).max((1, 3)) > 2
    pixels = np.column_stack(np.nonzero(mask)).astype(np.float64)
    if len(pixels) < 5:
        return np.zeros(len(WEIGHT) + 2)
    xy = pixels - pixels.mean(0)
    _, vec = np.linalg.eigh(xy.T @ xy)
    coords = xy @ vec
    sides = np.ptp(coords, axis=0).clip(1.)
    radius = (2. * abs((coords - coords.min(0)) / sides - .5)).max(1)
    ring = np.searchsorted(BINS, radius, side='right') - 1
    shares = np.bincount(ring, minlength=len(WEIGHT)) / len(coords)
    return np.r_[shares, sides.min() / sides.max(), len(coords) / sides.prod()]


def image_rings(data, ids):
    rgb = data.rgb_cache()
    values = np.zeros((len(data.objects), VIEWS, len(WEIGHT) + 2))
    for i in ids:
        values[i] = np.stack([contour_rings(rgb[v]) for v in data.view_indices[i]])
    return values


def inverse_logit(a):
    return 1. / (1. + np.exp(-a.clip(-9., 9.)))


def to_logit(a):
    x = a.clip(.001, .999)
    return np.log(x / (1. - x))


def by_class_order(data, fit):
    labels = data.classes[fit]
    order = np.arange(len(fit))
    rng = np.random.default_rng(271)
    for kind in np.unique(labels):
        group = rng.permutation(np.flatnonzero(labels == kind))
        order[group] = np.roll(group, 1)
    return order


def forecast(data, banks, teacher, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('A held food entered the training set.')
    visual, outline, depth, local = banks
    kernels = (common.visual_kernel(visual, fit, query), *(common.physical_kernel(x, fit, query)
                                                          for x in (outline, depth, local)))

    def regress(weights, labels):
        k, c = (sum(w * x[i] for w, x in zip(weights, kernels, strict=True)) for i in (0, 1))
        return common.readout(k, c, labels)[0]

    lab = teacher[fit]
    native_box, exact_fill = lab[:, :2].T
    true = np.log(data.targets[fit].astype(np.float64).clip(.01))
    geom_truth = native_box + exact_fill
    volume_map = regress((1., .1, 0., .20), true - geom_truth[:, None])
    box = regress((.35, .50, .75, .10), native_box[:, None])[:, 0]
    rings = lab[:, 2:]
    pixwise = regress((.85, .10, .22, .25), to_logit(np.column_stack((np.exp(exact_fill), rings, rings[by_class_order(data, fit)]))))
    scalar, actual, control = np.split(inverse_logit(pixwise), (1, 1 + len(WEIGHT)), axis=1)
    typical = np.broadcast_to(np.median(rings, axis=0), actual.shape)
    estimated_logs = {
        'direct': regress((1., .40, .30, .22), true),
        'typical-thickness': (box + np.log(typical @ WEIGHT))[:, None] + volume_map,
        'one-thickness': (box + np.log(scalar[:, 0]))[:, None] + volume_map,
        'local-thickness': (box + np.log(actual @ WEIGHT))[:, None] + volume_map,
        'class-shuffled-local': (box + np.log(control @ WEIGHT))[:, None] + volume_map,
    }
    prediction = {name: np.exp(values.clip(-5., 9.3)).reshape(len(query), VIEWS, 2)
                  for name, values in estimated_logs.items()}
    profiles = {name: x.reshape(len(query), VIEWS, len(WEIGHT)) for name, x in
                (('typical', typical), ('local-thickness', actual), ('class-shuffled-local', control))}
    return prediction, profiles


def local_errors(shape, teacher):
    real = teacher[:, None, 2:]
    reference = np.exp(teacher[:, None, 1])
    return {name: {'per_ring_mae_pp': (100. * abs(value - real).mean((0, 1))).tolist(),
                   'mean_mae_pp': float(100. * abs(value - real).mean()),
                   'integrated_fill_mae_pp': float(100. * abs(value @ WEIGHT - reference).mean())}
            for name, value in shape.items()}


def choose(data, bounds, oof, base, slots, fold_pos):
    truth = data.targets[data.train, None].astype(np.float64)
    beyond, inside = bounds
    table = []
    exact = np.arange(len(data.train))[:, None], slots, 0
    before = abs(base[..., 0] - truth[..., 0])
    for name in METHODS[1:]:
        for step in STRENGTHS:
            forecast = common.transfer(base[..., 0], oof['direct'][exact], oof[name][exact], step)
            error = abs(forecast - truth[..., 0]) - before
            counts = [float(error[ix].mean()) for ix in fold_pos]
            mean, tail, middle = (float(x.mean()) for x in (error, error[beyond], error[inside]))
            mape = float(100. * (error / truth[..., 0].clip(.01)).mean())
            table.append({'method': name, 'step': step, 'mean_ml': mean, 'tail_ml': tail, 'within_class_ml': middle,
                          'mape_pp': mape, 'fold_ml': counts, 'eligible': mean < 0. and tail <= 0. and middle <= .05
                          and mape <= .05 and sum(x < 0. for x in counts) >= 4})
    table.sort(key=lambda x: x['mean_ml'])
    return {'locked': next((x for x in table if x['eligible']), None), 'exploratory': table[0], 'trials': table}


def run(stage):
    data = Development.load(PREPARED)
    visual, outline, dino_hash = common.rgb_inputs(data)
    depth, checked = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    train_label, cloud_hash = teachers(data, data.train)
    teacher = np.full((len(data.objects), train_label.shape[-1]), np.nan)
    teacher[data.train] = train_label
    base_phase6, other, _, old, latest, slots, receipt = strong.load(data)
    incumbent = strong.tail.OUTPUT / 'locked-predictions.csv'
    if receipt['previous_development_ledger_sha256'] != sha256(incumbent):
        raise ValueError('The checked single-photo baseline changed.')
    proof = {'code_sha256': sha256(__file__), 'geometry_sha256': cloud_hash, 'dataset': data.fingerprint,
             'dino_sha256': dino_hash, 'depth_sha256': checked['features_sha256'], 'baseline_sha256': sha256(incumbent),
             'images_per_prediction': 1, 'historical_test_evaluations': 0,
             'ring_weights': WEIGHT.tolist(), 'teacher_grid_size': GRID}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lockfile = OUTPUT / 'training-lock.json'
    if stage == 'train':
        banks = (visual, outline, depth, image_rings(data, data.train))
        oof = {name: np.empty((len(data.train), VIEWS, 2)) for name in METHODS}
        raw = {name: np.empty((len(data.train), VIEWS, len(WEIGHT))) for name in ('typical', 'local-thickness', 'class-shuffled-local')}
        base = np.empty_like(base_phase6)
        groups = np.zeros((2, len(data.train)), dtype=bool)
        fold_pos = []
        for fit, held in data.folds(7):
            f, h = (np.searchsorted(data.train, k) for k in (fit, held))
            proposals, profile = forecast(data, banks, teacher, fit, held)
            for name in oof:
                oof[name][h] = proposals[name]
            for name in raw:
                raw[name][h] = profile[name]
            base[h], _ = strong.parent_predictions(base_phase6[f], other[f], data.targets[fit].astype(np.float64), base_phase6[h], other[h], old, latest, (0, 1))
            groups[:, h] = np.array(ranges(data, fit, held))[:, :, 0]
            fold_pos.append(h)
        choices = choose(data, groups, oof, base, slots, fold_pos)
        summary = {'choices': choices, 'axis_results': local_errors(raw, train_label),
                   'train_via_integration_true_cloud_mean_pp': float(100. * abs(train_label[:, 2:] @ WEIGHT - np.exp(train_label[:, 1])).mean()),
                   'oof': {name: metrics(data, x, data.train) for name, x in oof.items()}}
        atomic_json(lockfile, {**proof, **summary, 'development_evaluations': 0})
        print('Locked', choices['locked'], 'exploratory', choices['exploratory'], 'training profiles', summary['axis_results'], flush=True)
        return

    locked = read_json(lockfile)
    if any(locked.get(key) != value for key, value in proof.items()) or locked['development_evaluations'] != 0:
        raise ValueError('Unexpected model selection state.')
    banks = (visual, outline, depth, image_rings(data, np.r_[data.train, data.val]))
    proposals, profile = forecast(data, banks, teacher, data.train, data.val)
    teacher[data.val], _ = teachers(data, data.val)
    original = open_ledger(incumbent, data)
    transferred = {}
    for key in ('locked', 'exploratory'):
        outcome = original.copy()
        candidate = locked['choices'][key]
        if candidate:
            outcome[..., 0] = common.transfer(original[..., 0], proposals['direct'][..., 0], proposals[candidate['method']][..., 0], candidate['step'])
        ledger = OUTPUT / f'{key}-predictions.csv'
        save_predictions(ledger, data, outcome, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), outcome)
        transferred[key] = {'model': candidate, 'metrics': metrics(data, outcome, data.val),
                            'paired': paired(data, original, outcome), 'ledger_sha256': sha256(ledger)}
    archive = OUTPUT / 'dev-thickness-profiles.npz'
    np.savez_compressed(archive, subjects=data.val, true=teacher[data.val], **profile)
    result = {'development_evaluations': 1, 'training_lock_sha256': sha256(lockfile),
              'axis_results': local_errors(profile, teacher[data.val]), 'baseline': metrics(data, original, data.val),
              'matched_readouts': {name: metrics(data, x, data.val) for name, x in proposals.items()},
              'transferred': transferred, 'profiles_sha256': sha256(archive)}
    atomic_json(OUTPUT / 'results.json', {**proof, **result})
    print('Development rings', result['axis_results'], 'direct MAE and local MAE',
          {k: (v['volume_mae_ml'], v['energy_mae_kcal']) for k, v in result['matched_readouts'].items()},
          'strong', {k: v['metrics']['selection_score'] * 100. for k, v in transferred.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
