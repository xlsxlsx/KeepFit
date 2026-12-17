"""Test single-view angular transfer from projected training point-cloud hulls."""

import argparse

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.special import softmax

from . import metafood3d_v2_phase4_geo_mass_reference as incumbent
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase5-angular-v1'
ANGLES = 64
NEIGHBORS = 24
ARMS = ('direct', 'footprint', 'isotropic', 'angular')
GRID = (.0, .0625, .125, .25, .5, .75, 1.)


def polygon_attributes(points):
    hull = ConvexHull(points)
    loop = points[hull.vertices]
    loop = loop - loop.mean(0)
    x, y = loop.T
    xx, yy = np.roll(loop, -1, axis=0).T
    wedge = x * yy - y * xx
    area = .5 * wedge.sum()
    first = np.array([wedge @ (x + xx), wedge @ (y + yy)]) / (6. * area)
    sxx = wedge @ (x * x + x * xx + xx * xx) / (12. * area)
    syy = wedge @ (y * y + y * yy + yy * yy) / (12. * area)
    sxy = wedge @ (2. * x * y + x * yy + xx * y + 2. * xx * yy) / (24. * area)
    axes = np.linalg.eigvalsh(np.array([[sxx, sxy], [sxy, syy]]) - np.outer(first, first)).clip(1.e-12)
    return np.array([np.log(area), np.log(hull.area / np.sqrt(area)), .5 * np.log(axes[-1] / axes[0])])


def projections(data):
    path = data.root / 'geometry.npz'
    stamp = sha256(path)
    if read_json(data.root / 'dataset.json')['cache_sha256'][path.name] != stamp:
        raise ValueError('Original point-cloud archive changed.')
    with np.load(path, allow_pickle=False) as raw:
        raw_indices = data.view_indices[data.train, 0] // VIEWS
        points = raw['points'][raw_indices].astype(np.float64)
    z = 1. - (np.arange(ANGLES) + .5) * 2. / ANGLES
    angle = np.arange(ANGLES) * np.pi * (3. - np.sqrt(5.))
    radial = np.sqrt(1. - z * z)
    normals = np.column_stack((radial * np.cos(angle), radial * np.sin(angle), z))
    tangent = np.column_stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)))
    basis = np.stack((tangent, np.cross(normals, tangent)), axis=-1)
    records = []
    for cloud in points:
        hull = ConvexHull(cloud)
        surface = cloud[hull.vertices]
        plane = np.stack([polygon_attributes(specimen) for specimen in surface @ basis])
        # Cauchy's projection formula supplies an exact isotropic mean for a convex body.
        isotropic = np.log(hull.volume) - 1.5 * np.log(hull.area / 4.)
        records.append((plane[:, 1:], np.log(hull.volume) - 1.5 * plane[:, 0], isotropic))
    shapes, ratio, iso = map(np.array, zip(*records, strict=True))
    return shapes, ratio, iso, stamp


def silhouette(frame):
    mask = np.max(frame, axis=-1) > 2
    row = np.flatnonzero(mask.any(1))
    if len(row) < 2:
        return np.zeros(3)
    col = mask[row].argmax(1)
    tail = mask.shape[1] - 1 - mask[row, ::-1].argmax(1)
    xy = np.column_stack((np.r_[col, tail] / mask.shape[1], np.tile(row, 2) / mask.shape[0]))
    try:
        return polygon_attributes(xy)
    except QhullError:
        return np.zeros(3)


def image_geometry(data, cohort):
    raw = data.rgb_cache()
    return np.asarray([[silhouette(raw[frame]) for frame in row] for row in data.view_indices[cohort]])


def angular_profile(areas, descriptors, ratio):
    uncertainty = np.array([.065, .23])
    d = ((areas[..., None, 1:] - descriptors) / uncertainty) ** 2
    distribution = softmax(-.5 * d.sum(-1).clip(0., 100.), axis=-1)
    return (distribution * ratio).sum(-1)


def predict(data, bank, projection, silhouettes, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Held objects cannot supply physical clouds.')
    visual, outline, geo = bank
    profiles, rotation_ratio, isotropic = projection
    fitted = np.searchsorted(data.train, fit)
    fit_shape, held_shape = silhouettes[fit], silhouettes[query]
    g, x = common.visual_kernel(visual, fit, query)
    a, b = common.physical_kernel(outline, fit, query)
    d, e = common.physical_kernel(geo, fit, query)
    direct = common.readout(g + .4 * a + .3 * d, x + .4 * b + .3 * e, np.log(data.targets[fit].clip(.01)))[0]
    held_rgb = held_shape.reshape(-1, 3)
    fit_radius = 1.5 * fit_shape[..., 0]
    held_radius = 1.5 * held_rgb[:, 0]
    fit_matched = angular_profile(fit_shape, profiles[fitted, None], rotation_ratio[fitted, None])
    top = np.argpartition(-x, NEIGHBORS - 1, axis=1)[:, :NEIGHBORS]
    affinity = np.take_along_axis(x, top, axis=1)
    prior = softmax(6. * (affinity - affinity.max(1, keepdims=True)), axis=1)
    held_iso = (prior * isotropic[fitted[top]]).sum(1)
    held_angle = np.zeros(len(held_rgb))
    for chunk in np.array_split(np.arange(len(held_rgb)), max(1, (len(held_rgb) + 127) // 128)):
        idx = fitted[top[chunk]]
        projected = angular_profile(held_rgb[chunk, None], profiles[idx], rotation_ratio[idx])
        held_angle[chunk] = (prior[chunk] * projected).sum(1)
    quantity = np.log(data.targets[fit].astype(np.float64).clip(.01))
    outputs = {'direct': direct}
    models = {'footprint': (fit_radius, held_radius),
              'isotropic': (fit_radius + isotropic[fitted, None], held_radius + held_iso),
              'angular': (fit_radius + fit_matched, held_radius + held_angle)}
    for name, (left, right) in models.items():
        calibration = quantity - np.median(left, axis=1, keepdims=True)
        correction = common.readout(g + .2 * a + .2 * d, x + .2 * b + .2 * e, calibration)[0]
        outputs[name] = correction + right[:, None]
    # Degenerate footprints fall back to the matched direct forecast.
    for value in outputs.values():
        value[held_rgb[:, 0] == 0.] = direct[held_rgb[:, 0] == 0.]
    return {name: np.exp(value.clip(-5., 9.3)).reshape(len(query), VIEWS, 2) for name, value in outputs.items()}


def choose(data, oof, strong, slots, energy):
    targets = data.targets[data.train, None]
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    exact = np.arange(len(slots))[:, None], slots
    selected, evidence = [], []
    for dim in (0, 1):
        trials = []
        for control, arm in (('direct', 'angular'), ('footprint', 'angular'), ('isotropic', 'angular'), ('footprint', 'isotropic')):
            before, after = (oof[name][..., dim] for name in (control, arm))
            anchors = {'matched': (before, before, after), 'strong': (strong[..., dim], before, after)}
            if dim == 1:
                anchors['exact_energy'] = energy, before[exact], after[exact]
            for strength in GRID:
                rows = {}
                for name, (parent, left, right) in anchors.items():
                    corrected = common.transfer(parent, left, right, strength) if strength else parent
                    diff = (np.abs(corrected - targets[..., dim]) - np.abs(parent - targets[..., dim])).mean(1)
                    folds = [float(diff[group].mean()) for group in groups]
                    rows[name] = {'change': float(diff.mean()), 'fold_delta': folds, 'wins': sum(d < 0 for d in folds)}
                trials.append({'arm': arm, 'control': control, 'strength': strength, 'evidence': rows,
                               'eligible': strength == 0. or all(r['wins'] >= 4 and r['change'] < 0. for r in rows.values()),
                               'worst': max(r['change'] for r in rows.values())})
        selected.append(min((x for x in trials if x['eligible']), key=lambda x: x['worst']))
        evidence.append(trials)
    return selected, evidence


def run(args):
    data = Development.load(common.PREPARED)
    visual, outline, visual_hash = common.rgb_inputs(data)
    geo, depth = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    shape, ratio, iso, cloud_hash = projections(data)
    strong, slots, energy = incumbent.updated_reference(data)
    anchor = incumbent.ANCHOR
    bank = visual, outline, geo
    output = args.output
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'code_sha256': sha256(__file__), 'anchor_sha256': sha256(anchor), 'cloud_sha256': cloud_hash,
            'visual_sha256': visual_hash, 'depth_sha256': depth['features_sha256'], 'projection_directions': ANGLES,
            'training_neighbors': NEIGHBORS, 'transfer_grid': list(GRID)}
    plan_path, archive, lock = (output / n for n in ('plan.json', 'training-oof.npz', 'training-lock.json'))
    silhouettes = np.zeros((len(data.objects), VIEWS, 3))
    silhouettes[data.train] = image_geometry(data, data.train)
    if args.stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
        forecasts = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        folds = []
        for fit, held in data.folds(common.SEED):
            predictions = predict(data, bank, (shape, ratio, iso), silhouettes, fit, held)
            for name, values in predictions.items():
                forecasts[name][np.searchsorted(data.train, held)] = values
            folds.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'Convex-projection fold {len(folds)}/5.', flush=True)
        if not all(np.isfinite(value).all() for value in forecasts.values()):
            raise ValueError('Incomplete original RGB forecasts.')
        rules, evidence = choose(data, forecasts, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **forecasts)
        errors = {k: np.abs(v - data.targets[data.train, None]).mean((0, 1)).tolist() for k, v in forecasts.items()}
        atomic_json(lock, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(archive), 'rules': rules,
                           'evidence': evidence, 'folds': folds, 'mae_ml_kcal': errors, 'development_evaluations': 0,
                           'test_evaluations': 0})
        print(errors, [(rule['arm'], rule['strength']) for rule in rules], flush=True)
        return
    signed = read_json(lock)
    if read_json(plan_path) != plan or signed['plan_sha256'] != sha256(plan_path) or signed['oof_sha256'] != sha256(archive):
        raise ValueError('The frozen point-cloud calibration or training folds changed.')
    if not any(row['strength'] for row in signed['rules']):
        print('No angular correction passed training. Development scoring skipped.', flush=True)
        return
    result = output / 'results.json'
    if result.exists():
        raise FileExistsError(result)
    silhouettes[data.val] = image_geometry(data, data.val)
    forecasts = predict(data, bank, (shape, ratio, iso), silhouettes, data.train, data.val)
    base = open_ledger(anchor, data)
    updated = base.copy()
    for dim, rule in enumerate(signed['rules']):
        if rule['strength']:
            updated[..., dim] = common.transfer(base[..., dim], forecasts[rule['control']][..., dim],
                                                 forecasts[rule['arm']][..., dim], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, updated, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), updated)
    info = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, updated, data.val),
            'paired': paired(data, base, updated), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
            'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(result, info)
    print(f"Locked angular composite {info['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(parser.parse_args())
