"""Use training point-cloud alpha complexes and single-RGB topology as amount supervision."""

import argparse

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay, QhullError

from . import metafood3d_v2_phase4_geo_mass_reference as incumbent
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase5_angular import choose
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase5-alpha-v1'
ALPHA = (.22, .38)
ARMS = ('direct', 'footprint', 'isotropic', 'angular')
DESCRIPTIONS = {'direct': 'matched original RGB+MoGe3 kernel', 'footprint': 'direct plus morphology',
                'isotropic': 'separate convex size and nutrition readouts', 'angular': 'separate alpha-aware size and nutrition readouts'}


def alpha_volume(points):
    """Measure piecewise-linear occupancy inside two relative circumsphere cutoffs."""
    hull = ConvexHull(points).volume
    tetrahedra = points[Delaunay(points).simplices]
    edges = tetrahedra[:, 1:] - tetrahedra[:, :1]
    determinant = np.abs(np.linalg.det(edges))
    valid = determinant > hull * 1.e-10
    linear = edges[valid]
    length = np.square(linear).sum(2)
    center = np.linalg.solve(2. * linear, length[..., None])[..., 0]
    sizes = determinant[valid] / 6.
    radius = np.linalg.norm(center, axis=1) / np.cbrt(hull)
    fraction = np.asarray([sizes[radius <= width].sum() / hull for width in ALPHA])
    return hull, fraction.clip(.005, 1.)


def coordinates(data):
    source = data.root / 'geometry.npz'
    digest = sha256(source)
    if digest != read_json(data.root / 'dataset.json')['cache_sha256'][source.name]:
        raise ValueError('Original point-cloud archive changed.')
    index = data.view_indices[data.train, 0] // VIEWS
    with np.load(source, allow_pickle=False) as cache:
        points = cache['points'][index].astype(np.float64)
        extents = cache['extents'][index].astype(np.float64)
    scale = np.median(extents / np.ptp(points, axis=1), axis=1)
    output = []
    for i, point in enumerate(points):
        try:
            hull, fraction = alpha_volume(point)
        except QhullError:
            hull, fraction = ConvexHull(point).volume, np.ones(len(ALPHA))
        cubic = np.log(hull) + 3. * np.log(scale[i])
        # Soft occupancy caps the effect of sparse scans with a weakly filled alpha complex.
        output.append(np.r_[cubic, cubic + np.log(.35 + .3 * fraction[0] + .35 * fraction[1]), fraction])
    return np.stack(output), digest


def components(mask):
    _, labels = ndimage.label(mask)
    if labels < 1:
        return 0., 0.
    tagged, _ = ndimage.label(mask)
    count = np.bincount(tagged.ravel())[1:]
    count = count[count > 1]
    return (np.log1p(len(count)), float(count.max() / count.sum())) if len(count) else (0., 0.)


def topology(frame):
    intensity = frame.max(-1)
    # Two-by-two foreground pooling preserves narrow bright components while the topology stays at 112 pixels.
    mask = (intensity > 2).reshape(112, 2, 112, 2).any((1, 3))
    fill = int(mask.sum())
    if fill < 6:
        return np.zeros(18)
    distance = ndimage.distance_transform_edt(mask)
    radius = np.sqrt(fill)
    holes = ndimage.binary_fill_holes(mask) & ~mask
    thickness = np.quantile(distance[mask] / radius, (.20, .50, .80, .95))
    values = [float(holes.sum() / fill), *components(holes), *thickness]
    for normalized in (.0, .025, .055):
        eroded = distance > normalized * radius
        count, concentration = components(eroded)
        values.extend((float(eroded.sum() / fill), count, concentration))
    mask2 = (intensity > 24).reshape(112, 2, 112, 2).any((1, 3))
    values.extend(components(mask2))
    return np.array(values)


def features(data, ids):
    cache = data.rgb_cache()
    return np.asarray([[topology(cache[view]) for view in row] for row in data.view_indices[ids]])


def predict(data, bank, label, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Volume fit must exclude every held specimen and its cloud.')
    visual, outline, geo, topo = bank
    a, b = common.visual_kernel(visual, fit, held)
    c, d = common.physical_kernel(outline, fit, held)
    e, f = common.physical_kernel(geo, fit, held)
    m, n = common.physical_kernel(topo, fit, held)
    q = np.log(data.targets[fit].astype(np.float64).clip(.01))
    gram, cross = a + .4 * c + .3 * e, b + .4 * d + .3 * f
    names = list(ARMS)
    prediction = {names[0]: common.readout(gram, cross, q)[0], names[1]: common.readout(gram + .35 * m, cross + .35 * n, q)[0]}
    sizes = label[np.searchsorted(data.train, fit), :2]
    latent = common.readout(.3 * a + .6 * c + .6 * e + .4 * m, .3 * b + .6 * d + .6 * f + .4 * n, sizes)[0]
    for i, arm in enumerate(names[2:]):
        material = common.readout(a + .25 * m, b + .25 * n, q - sizes[:, i, None])[0]
        prediction[arm] = material + latent[:, i, None]
    return {key: np.exp(v.clip(-5., 9.3)).reshape(len(held), VIEWS, 2) for key, v in prediction.items()}


def run(args):
    data = Development.load(common.PREPARED)
    visual, outline, visual_digest = common.rgb_inputs(data)
    geo, geometry = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    anchor = incumbent.ANCHOR
    strong, slots, energy = incumbent.updated_reference(data)
    target, cloud_sha = coordinates(data)
    topo = np.zeros((len(data.objects), VIEWS, 18))
    topo[data.train] = features(data, data.train)
    packed = visual, outline, geo, topo
    output = args.output
    plan = {'dataset': data.fingerprint, 'code_sha256': sha256(__file__), 'anchor_sha256': sha256(anchor), 'point_sha256': cloud_sha,
            'rgb_sha256': visual_digest, 'moge_sha256': geometry['features_sha256'], 'seed': common.SEED,
            'arm_descriptions': DESCRIPTIONS, 'analytic_alpha': list(ALPHA), 'images_per_prediction': 1, 'test_evaluations': 0}
    protocol, archive, lock = (output / k for k in ('plan.json', 'training-oof.npz', 'training-lock.json'))
    if args.stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(protocol, plan)
        scores = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        folds = []
        for fit, held in data.folds(common.SEED):
            estimates = predict(data, packed, target, fit, held)
            for name, value in estimates.items():
                scores[name][np.searchsorted(data.train, held)] = value
            folds.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'Alpha complex fold {len(folds)}/5.', flush=True)
        if not all(np.isfinite(a).all() for a in scores.values()):
            raise ValueError('At least one training RGB is missing.')
        rules, table = choose(data, scores, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **scores)
        metrics_oof = {key: np.abs(values - data.targets[data.train, None]).mean((0, 1)).tolist() for key, values in scores.items()}
        atomic_json(lock, {'plan_sha256': sha256(protocol), 'oof_sha256': sha256(archive), 'arms': DESCRIPTIONS,
                          'rules': rules, 'trials': table, 'folds': folds, 'mae_ml_kcal': metrics_oof,
                          'median_occupancy': np.median(target[:, 2:], axis=0).tolist(), 'development_evaluations': 0,
                          'test_evaluations': 0})
        print(metrics_oof, [(r['arm'], r['strength']) for r in rules], flush=True)
        return
    signed = read_json(lock)
    if read_json(protocol) != plan or signed['plan_sha256'] != sha256(protocol) or signed['oof_sha256'] != sha256(archive):
        raise ValueError('Training predictions or source hashes changed.')
    if not any(r['strength'] for r in signed['rules']):
        print('No nonzero alpha correction passed training. Development scoring skipped.', flush=True)
        return
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    topo[data.val] = features(data, data.val)
    values = predict(data, packed, target, data.train, data.val)
    base = open_ledger(anchor, data)
    prediction = base.copy()
    for j, rule in enumerate(signed['rules']):
        if rule['strength']:
            prediction[..., j] = common.transfer(base[..., j], values[rule['control']][..., j], values[rule['arm']][..., j], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, prediction, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), prediction)
    result = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, prediction, data.val),
              'paired': paired(data, base, prediction), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
              'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(result_path, result)
    print(f"Locked alpha composite {result['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(p.parse_args())
