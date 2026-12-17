"""Test transfer of an externally trained per-image FPB mass channel."""

import argparse

import numpy as np

from . import metafood3d_v2_phase5_fpb_yolo_features as official
from . import metafood3d_v2_phase5_unidepth_reference as current
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_moge3_dense_compare import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = official.OUTPUT
STRENGTHS = (0., .125, .25, .5, .75, 1.)
ARMS = ('baseline', 'detector-control', 'detector-mass', 'mass-factor', 'matched-factor')
TESTS = (('baseline', 'detector-control'), ('detector-control', 'detector-mass'), ('matched-factor', 'mass-factor'))


def signed_head(data, split, ids, slots):
    path = OUTPUT / f'{split}-head.npz'
    manifest = read_json(path.with_suffix('.json'))
    frames = data.view_indices[ids[:, None], slots]
    if (manifest['dataset'] != data.fingerprint or manifest['archive_sha256'] != sha256(path)
            or manifest['weights_sha256'] != official.WEIGHTS_SHA or manifest['source_sha256'] != sha256(official.__file__)
            or manifest['fields'] != list(official.FIELDS) or manifest['test_evaluations'] != 0):
        raise ValueError('The official FPB inference artifact is out of scope or altered.')
    with np.load(path, allow_pickle=False) as datafile:
        for k, m in (('ids', ids), ('slots', slots), ('frames', frames)):
            np.testing.assert_array_equal(datafile[k], m)
        values = datafile['features'].astype(np.float64)
    if values.shape != (*slots.shape, len(official.FIELDS)) or not np.isfinite(values).all():
        raise ValueError('At least one signed FPB RGB prediction is missing.')
    return values, manifest


def detector_shapes(values):
    p = values[..., 1:2].clip(0., 1.)
    boxes = values[..., 5:].clip(.001, 1.40)
    center, side = boxes[..., :2], np.log(boxes[..., 2:])
    return np.concatenate((p, center, side, side.sum(-1, keepdims=True)), -1)


def mass_features(values):
    p = values[..., 1:2].clip(0., 1.)
    field = np.log1p(values[..., 2:5].clip(0., 2500.))
    return np.concatenate((p * field, (p > .1) * field, p * (values[..., 2:3] > 0.)), axis=-1)


def joint_checks(known, query):
    fit = known.reshape(-1, known.shape[-1])
    q1, mid, q3 = np.quantile(fit, (.10, .50, .90), axis=0)
    spread = ((q3 - q1) / 2.5631).clip(.028)

    def normal(value):
        return ((value - mid) / spread).clip(-5., 5.)

    left = np.median(normal(known), axis=1)
    right = normal(query).reshape(-1, query.shape[-1])

    def kernel(x, y):
        dot = x @ y.T / y.shape[-1]
        distance = (np.square(x).mean(1, keepdims=True) + np.square(y).mean(1) - 2. * dot).clip(0.)
        return .25 * dot + np.exp(-.65 * distance)

    return kernel(left, left), kernel(right, left)


def predict(data, visual, mass, fit, held, fit_fields, query, query_slots):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Calibration must fit disjoint original specimens only.')
    rgb, outline, geometry = visual
    common_fit, common_query = common.visual_kernel(rgb, fit, held)
    for x, weight in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        a, b = common.physical_kernel(x, fit, held)
        common_fit = common_fit + weight * a
        common_query = common_query + weight * b
    common_query = common_query.reshape(len(held), VIEWS, len(fit))[np.arange(len(held))[:, None], query_slots]
    common_query = common_query.reshape(-1, len(fit))
    shape_a, shape_b = joint_checks(detector_shapes(fit_fields), detector_shapes(query))
    grams_a, grams_b = joint_checks(mass_features(fit_fields), mass_features(query))
    detector = (common_fit + .22 * shape_a, common_query + .22 * shape_b)
    both = (detector[0] + .30 * grams_a, detector[1] + .30 * grams_b)
    paths = {'baseline': (common_fit, common_query), 'detector-control': detector, 'detector-mass': both}
    truth = data.targets[fit].astype(np.float64)
    targets = np.log1p(truth)
    predictions = {}
    for name, (matrix, held_kernel) in paths.items():
        logs, _ = common.readout(matrix, held_kernel, targets)
        predictions[name] = np.expm1(logs.clip(0., 9.3)).reshape(*query_slots.shape, 2)
    density = np.log((truth / mass[fit, None]).clip(.004))
    factor, _ = common.readout(*detector, density)
    for name, model in (('matched-factor', detector), ('mass-factor', both)):
        fitted_mass, _ = common.readout(*model, np.log(mass[fit, None]))
        predictions[name] = np.exp((fitted_mass + factor).clip(-5., 9.3)).reshape(*query_slots.shape, 2)
    return predictions


def choose(data, outputs, strong):
    truth = data.targets[data.train, None]
    parts = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    selection, tables = [], []
    for endpoint in (0, 1):
        rows = []
        for base, candidate in TESTS:
            x, y = (outputs[key][..., endpoint] for key in (base, candidate))
            for w in STRENGTHS:
                scores = []
                for ref in (x, strong[..., endpoint]):
                    pred = common.transfer(ref, x, y, w) if w else ref
                    delta = (np.abs(pred - truth[..., endpoint]) - np.abs(ref - truth[..., endpoint])).mean(1)
                    folded = [float(delta[p].mean()) for p in parts]
                    scores.append({'mae_delta': float(delta.mean()), 'folds': folded, 'wins': sum(v < 0 for v in folded)})
                eligible = not w or all(r['mae_delta'] < 0 and r['wins'] >= 4 for r in scores)
                rows.append({'control': base, 'candidate': candidate, 'strength': w, 'eligible': eligible, 'scores': scores,
                             'worst': max(r['mae_delta'] for r in scores)})
        selection.append(min((r for r in rows if r['eligible']), key=lambda r: r['worst']))
        tables.append(rows)
    return selection, tables


def summarize(data, oof):
    truth = data.targets[data.train, None].astype(np.float64)
    scale = truth[:, 0].mean(0)
    metrics = {}
    for key, values in oof.items():
        a, b = np.abs(values - truth).mean((0, 1))
        metrics[key] = {'volume_ml': float(a), 'energy_kcal': float(b), 'composite': float((a / scale[0] + b / scale[1]) / 2.)}
    return metrics


def run(args):
    data = Development.load(common.PREPARED)
    strong, slots, energy = current.updated_reference(data)
    matching = np.arange(len(data.train))[:, None], slots
    strong_subset = strong[matching].copy()
    strong_subset[..., 1] = energy
    train, provenance = signed_head(data, 'train', data.train, slots)
    rgb, outline, rgb_sha = common.rgb_inputs(data)
    geo, stamp = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    mass = training_mass(data)
    sources = rgb, outline, geo
    plan = {'dataset': data.fingerprint, 'seed': 7, 'source_sha256': sha256(__file__),
            'anchor_sha256': sha256(current.ANCHOR), 'external_head_sha256': provenance['archive_sha256'],
            'external_weights_sha256': official.WEIGHTS_SHA, 'rgb_sha256': rgb_sha, 'moge_sha256': stamp['features_sha256'],
            'input_pose_counts': slots.shape[1], 'sensor_data': 'single RGB', 'test_evaluations': 0}
    spec, lock, pack = [OUTPUT / x for x in ('plan.json', 'training-lock.json', 'training-oof.npz')]
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(spec, plan)
        archive = {name: np.full((*slots.shape, 2), np.nan) for name in ARMS}
        groups = []
        for fit, held in data.folds(7):
            i, j = [np.searchsorted(data.train, both) for both in (fit, held)]
            values = predict(data, sources, mass, fit, held, train[i], train[j], slots[j])
            for key, value in values.items():
                archive[key][j] = value
            groups.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'External FPB YOLO mass fold {len(groups)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in archive.values()):
            raise ValueError('Incomplete grouped external weight trial.')
        choices, table = choose(data, archive, strong_subset)
        info = summarize(data, archive)
        np.savez_compressed(pack, ids=data.train, frames=data.view_indices[data.train[:, None], slots], slots=slots, **archive)
        atomic_json(lock, {'plan_sha256': sha256(spec), 'oof_sha256': sha256(pack), 'choices': choices, 'table': table,
                           'partitions': groups, 'metrics': info, 'development_evaluations': 0, 'test_evaluations': 0})
        print(info, [(r['candidate'], r['strength']) for r in choices], flush=True)
        return

    frozen = read_json(lock)
    if read_json(spec) != plan or frozen['plan_sha256'] != sha256(spec) or frozen['oof_sha256'] != sha256(pack):
        raise ValueError('External mass transfer no longer uses the original training lock.')
    if not any(r['strength'] for r in frozen['choices']):
        print('No nonzero official FPB mass candidate passed training.', flush=True)
        return
    results = OUTPUT / 'results.json'
    if results.exists():
        raise FileExistsError('Official FPB mass development candidate was already evaluated.')
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    query, _ = signed_head(data, 'development', data.val, dev_slots)
    forecast = predict(data, sources, mass, data.train, data.val, train, query, dev_slots)
    parent = open_ledger(current.ANCHOR, data)
    updated = parent.copy()
    for j, winner in enumerate(frozen['choices']):
        if winner['strength']:
            updated[..., j] = common.transfer(parent[..., j], forecast[winner['control']][..., j],
                                               forecast[winner['candidate']][..., j], winner['strength'])
    ledger = OUTPUT / 'locked-predictions.csv'
    save_predictions(ledger, data, updated, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), updated)
    stats = {'baseline': metrics(data, parent, data.val), 'candidate': metrics(data, updated, data.val),
             'paired': paired(data, parent, updated), 'ledger_sha256': sha256(ledger),
             'training_lock_sha256': sha256(lock), 'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(results, stats)
    print(f"Official FPB transfer locked development {stats['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    run(p.parse_args())
