"""Fit a symmetric unseen surface to each visible MoGe grid and test its contribution."""

import argparse

import numpy as np

from . import metafood3d_v2_phase4_geo_mass_reference as current
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_spatial as grid
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-quadric-v1'
ARMS = ('visible', 'symmetric', 'symmetric-volume')
STRENGTHS = (0., .125, .25, .50, .75, 1.)


def infer_surface(frame):
    covered = frame[6] >= .35
    visible = frame[:3, covered].T.astype(np.float64)
    if len(visible) < 18:
        return np.zeros(9), False
    origin = np.median(visible, axis=0)
    spans = np.ptp(np.quantile(visible, (.05, .95), axis=0), axis=0).clip(.025)
    centered = (visible - origin) / spans
    x, y, z = centered.T
    design = np.column_stack((x * x, y * y, z * z, 2. * x * y, 2. * x * z, 2. * y * z, x, y, z))
    # Shrink partial-surface extrapolation toward a round support of the observed width.
    prior = np.array([3., 3., 1.2, 0., 0., 0., 0., 0., 0.])
    penalty = np.diag([.012, .012, .008, .03, .03, .03, .015, .015, .010]) * len(visible)
    residual = np.ones(len(visible))
    for _ in range(3):
        w = .20 / np.maximum(.20, np.abs(residual))
        normal = design.T * w
        coef = np.linalg.solve(normal @ design + penalty, normal.sum(1) + penalty @ prior)
        residual = 1. - design @ coef
    xx, yy, zz, xy, xz, yz, *tilt = coef
    q = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    eigenvalues, axes = np.linalg.eigh(q)
    positive = eigenvalues.clip(.25, 15.)
    centroid = -.5 * ((axes / positive) @ axes.T @ tilt)
    level = 1. + float((axes.T @ centroid).dot(positive * (axes.T @ centroid)))
    shape = (axes * (level / positive)) @ axes.T
    radii = np.sqrt(np.linalg.eigvalsh(shape * np.outer(spans, spans))).clip(.01)
    axes_volume = (4 * np.pi / 3.) * radii.prod()
    observed_volume = np.prod(spans)
    corrected = np.log(axes_volume / observed_volume)
    shape_features = np.array([corrected, np.log(radii[0] / radii[2]), np.log(radii[1] / radii[2]),
                               np.abs(residual).mean(), np.log(positive[-1] / positive[0]),
                               np.linalg.norm(centroid), *np.log(spans)])
    return shape_features, True


def feature_arrays(data):
    ids, maps, signature = grid.read_grid(data, grid.GRID)
    rows = [infer_surface(x) for x in maps.numpy()]
    features = np.stack([row[0] for row in rows])
    valid = np.array([row[1] for row in rows])
    visual, outline, rgb_sha = common.rgb_inputs(data)
    geo, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    positions = ids // VIEWS
    volume_scale = geo.reshape(-1, geo.shape[-1])[ids, 19:20] / 2.
    width = features.shape[-1]
    # MoGe projected area supplies scale independently from the fitted quadratic's thickness.
    scale_features = np.column_stack((features[:, 0] + features[:, -3:].sum(1) + 3. * volume_scale[:, 0],
                                      features[:, :3], features[:, 3:6]))
    hold = np.zeros((len(data.objects), VIEWS), dtype=bool)
    values = np.zeros((len(data.objects), VIEWS, width))
    metric = np.zeros((len(data.objects), VIEWS, scale_features.shape[-1]))
    registered = np.zeros((len(data.objects), VIEWS), dtype=bool)
    slot = ids % VIEWS
    registered[positions, slot] = True
    hold[positions, slot] = valid
    values[positions, slot] = features
    metric[positions, slot] = scale_features
    return (visual, outline, geo, values, metric, registered, hold), {
        'grid_sha256': signature['archive_sha256'], 'dino_sha256': rgb_sha, 'geometry_sha256': stamp['features_sha256']}


def shape_kernel(x, known, query, fit, held):
    full = np.concatenate((fit, held))
    size = x.shape[-1]
    cleaned = x[full].copy()
    median = np.median(x[fit][known], axis=0)
    cleaned[:len(fit)] = np.where(known[..., None], cleaned[:len(fit)], median)
    cleaned[len(fit):] = np.where(query[..., None], cleaned[len(fit):], median)
    return common.physical_kernel(cleaned.reshape(len(full), -1, size), np.arange(len(fit)), np.arange(len(fit), len(full)))


def models(data, bank, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Fitting requires original training specimens and disjoint RGBs.')
    visual, outline, geometry, raw, metric, registered, good = bank
    a, b = common.visual_kernel(visual, fit, held)
    for value, fraction in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        known, query = common.physical_kernel(value, fit, held)
        a, b = a + fraction * known, b + fraction * query
    control_train = np.stack([np.flatnonzero(row) for row in registered[fit]])
    mask = good[fit[:, None], control_train]
    idx = np.arange(len(held))[:, None], np.stack([np.flatnonzero(row) for row in registered[held]])
    eval_mask = good[held[idx[0]], idx[1]]
    labels = np.log1p(data.targets[fit, 0].astype(np.float64))
    result = {}
    fit_valid, held_valid = good[fit], good[held]
    for k, values in zip(ARMS, (raw[..., -3:], raw, metric), strict=True):
        left, right = shape_kernel(values, fit_valid, held_valid, fit, held)
        log, _ = common.readout(a + .4 * left, b + .4 * right, labels)
        amount = np.expm1(log.clip(0., 9.3)).reshape(len(held), VIEWS)[idx]
        if k != ARMS[0]:
            amount[~eval_mask] = result[ARMS[0]][~eval_mask]
        result[k] = amount
    return result, idx[1], int(mask.sum())


def choose(data, oof, strong):
    folds = [np.searchsorted(data.train, ids) for _, ids in data.folds(common.SEED)]
    truth = data.targets[data.train, 0, None]
    grid = []
    for name in ARMS[1:]:
        for w in STRENGTHS:
            proof = []
            for anchor in (oof['visible'], strong):
                moved = common.transfer(anchor, oof['visible'], oof[name], w) if w else anchor
                delta = (np.abs(moved - truth) - np.abs(anchor - truth)).mean(1)
                changes = [float(delta[group].mean()) for group in folds]
                proof.append({'delta_ml': float(delta.mean()), 'fold_delta_ml': changes, 'wins': sum(x < 0 for x in changes)})
            grid.append({'arm': name, 'strength': w, 'evidence': proof, 'worst': max(x['delta_ml'] for x in proof),
                         'eligible': w == 0. or all(x['delta_ml'] < 0. and x['wins'] >= 4 for x in proof)})
    return min((r for r in grid if r['eligible']), key=lambda r: r['worst']), grid


def run(args):
    data = Development.load(common.PREPARED)
    bank, signature = feature_arrays(data)
    strong, _, _ = current.updated_reference(data)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(__file__), 'anchor_sha256': sha256(current.ANCHOR), **signature}
    spec, lock, pack = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(spec, plan)
        slots = np.stack([np.flatnonzero(row) for row in bank[-2][data.train]])
        truth = data.targets[data.train, 0, None]
        oof = {key: np.full(slots.shape, np.nan) for key in ARMS}
        groups = []
        for fit, held in data.folds(common.SEED):
            predicted, slots_seen, count = models(data, bank, fit, held)
            selected = np.searchsorted(data.train, held)
            np.testing.assert_array_equal(slots_seen, slots[selected])
            for key, v in predicted.items():
                oof[key][selected] = v
            groups.append({'fit': fit.tolist(), 'held': held.tolist(), 'fit_valid_geometry_rows': count})
            print(f'Quadric fold {len(groups)}/5.', flush=True)
        if not all(np.isfinite(v).all() for v in oof.values()):
            raise ValueError('Incomplete checked single-RGB quadric forecasts.')
        choice, trials = choose(data, oof, strong[np.arange(len(slots))[:, None], slots, 0])
        np.savez_compressed(pack, ids=data.train, frames=data.view_indices[data.train[:, None], slots], **oof)
        result = {'plan_sha256': sha256(spec), 'oof_sha256': sha256(pack), 'choice': choice, 'trials': trials,
                  'folds': groups, 'development_evaluations': 0, 'test_evaluations': 0,
                  'oof_mae_ml': {name: float(np.abs(v - truth).mean()) for name, v in oof.items()}}
        atomic_json(lock, result)
        print(result['oof_mae_ml'], choice, flush=True)
        return

    rules = read_json(lock)
    if read_json(spec) != plan or rules['plan_sha256'] != sha256(spec) or rules['oof_sha256'] != sha256(pack):
        raise ValueError('Quadric training archive changed.')
    choice = rules['choice']
    if not choice['strength']:
        print('Training locked zero quadric transfer.', flush=True)
        return
    if (output / 'results.json').exists():
        raise FileExistsError('The candidate already has a development score.')
    outcomes, views, _ = models(data, bank, data.train, data.val)
    np.testing.assert_array_equal(views, np.tile(np.arange(VIEWS), (len(data.val), 1)))
    base = open_ledger(current.ANCHOR, data)
    prediction = base.copy()
    change = outcomes[choice['arm']] != outcomes['visible']
    prediction[..., 0][change] = common.transfer(base[..., 0][change], outcomes['visible'][change],
                                                  outcomes[choice['arm']][change], choice['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, prediction, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), prediction)
    summary = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, prediction, data.val),
               'paired': paired(data, base, prediction), 'ledger_sha256': sha256(ledger),
               'training_lock_sha256': sha256(lock), 'test_evaluations': 0}
    atomic_json(output / 'results.json', summary)
    print(f"Locked symmetric surface composite {summary['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(parser.parse_args())
