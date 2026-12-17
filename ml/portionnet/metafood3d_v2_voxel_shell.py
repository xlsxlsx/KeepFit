"""Reconstruct air-connected cavities in training clouds and transfer the volume cue to RGB."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree, ConvexHull

from . import metafood3d_v2_phase5_alpha as alpha
from . import metafood3d_v2_seed7_moge_capacity as bank
from . import metafood3d_v2_selective_heat_guard as strong
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase4_shape import DENSE, WEIGHT_SHA256
from .metafood3d_v2_selective_view_next import ranges
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-voxel-shell-v1')
REFERENCE = strong.tail.OUTPUT / 'locked-predictions.csv'
NAMES = ('convex', 'previous-alpha', 'narrow', 'medium', 'wide')
GAINS = (.125, .25, .5, 1.)


def labels_one(points):
    hull, parts = alpha.alpha_volume(points)
    width = np.ptp(points, axis=0).max() / 40.
    coord = (points - points.min(0)) / width
    spacing = np.quantile(cKDTree(coord).query(coord, k=4)[0][:, -1], .80)
    radii = np.clip(spacing * np.array([.8, 1.2, 1.7]), 1.1, 7.5)
    padding = 2 + int(np.ceil(radii.max()))
    idx = np.rint(coord).astype(int) + padding
    surface = np.zeros(idx.max(0) + padding + 1, dtype=bool)
    surface[tuple(idx.T)] = True
    dist = ndimage.distance_transform_edt(~surface)
    interior = []
    for r in radii:
        shell = dist <= r
        filled = ndimage.binary_fill_holes(shell)
        eroded = ndimage.distance_transform_edt(filled) > r
        interior.append(min(hull, max(width**3, eroded.sum()*width**3)))
    return np.array([hull, hull*(.35 + .30*parts[0] + .35*parts[1]), *interior])


def lab(data, ids):
    path = data.root / 'geometry.npz'
    if read_json(data.root/'dataset.json')['cache_sha256'][path.name] != sha256(path):
        raise ValueError('Unexpected point cloud source.')
    ix = data.view_indices[ids, 0]//VIEWS
    with np.load(path) as source:
        points = source['points'][ix].astype(float)
        extents = source['extents'][ix]
    native_scale = np.median(extents / np.ptp(points, axis=1), axis=1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        values = np.stack(list(pool.map(labels_one, points))) * native_scale[:, None]**3
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Invalid occupied volume.')
    return np.log(values)


def forecast(data, banks, geometry, fit, held):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('A held food entered training.')
    visual, outline, depth = banks
    a, b = bank.visual_kernel(visual, fit, held)
    c, d = bank.physical_kernel(outline, fit, held)
    e, f = bank.physical_kernel(depth, fit, held)
    # Supervise the enclosing magnitude with geometry and the remaining calibration with appearance.
    geo = bank.readout(.3*a + .7*c + .65*e, .3*b + .7*d + .65*f, geometry[fit])[0]
    material = np.log(data.targets[fit, 0:1].clip(.01)) - geometry[fit]
    correction = bank.readout(a + .15*c, b + .15*d, material)[0]
    pred = np.exp((geo + correction).clip(-5., 9.3)).reshape(len(held), VIEWS, len(NAMES))
    return pred, np.median(material, axis=0)


def scores(values, target):
    err = abs(values - target)
    return dict(zip(NAMES, err.reshape(-1, len(NAMES)).mean(0).tolist(), strict=True))


def run():
    data = Development.load(PREPARED)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    visual, outline, dino_sha = bank.rgb_inputs(data)
    depth, receipt = bank.checked_moge(DENSE, data, WEIGHT_SHA256)
    banks = visual, outline, depth
    parent, other, _, old, latest, slots, previous = strong.load(data)
    if previous['previous_development_ledger_sha256'] != sha256(REFERENCE):
        raise ValueError('Strong single-RGB reference changed.')
    geometry = np.full((len(data.objects), len(NAMES)), np.nan)
    geometry[data.train] = lab(data, data.train)
    truth = data.targets[data.train, None, 0]
    base = np.zeros_like(parent)
    oof = np.zeros((len(data.train), VIEWS, len(NAMES)))
    oracle = np.zeros((len(data.train), len(NAMES)))
    outside, inside = np.zeros((2, len(data.train)), dtype=bool)
    folds = []
    for fit, held in data.folds(7):
        f, h = (np.searchsorted(data.train, z) for z in (fit, held))
        oof[h], conversion = forecast(data, banks, geometry, fit, held)
        oracle[h] = np.exp(geometry[held] + conversion)
        base[h], _ = strong.parent_predictions(parent[f], other[f], data.targets[fit].astype(float),
                                               parent[h], other[h], old, latest, (0, 1))
        outside[h], inside[h] = [g[:, 0] for g in ranges(data, fit, held)]
        folds.append(h)
    oof_small = oof[np.arange(len(data.train))[:, None], slots]
    candidates = []
    for j in range(2, len(NAMES)):
        for gain in GAINS:
            new = bank.transfer(base[..., 0], oof_small[..., 0], oof_small[..., j], gain)
            err = abs(new-truth) - abs(base[..., 0]-truth)
            fold = [float(err[h].mean()) for h in folds]
            candidates.append({'index': j, 'name': NAMES[j], 'gain': gain, 'mae_delta_ml': float(err.mean()),
                               'folds_ml': fold, 'tail_ml': float(err[outside].mean()), 'inside_ml': float(err[inside].mean()),
                               'mape_delta_pp': float((100*err/truth.clip(.01)).mean()),
                               'eligible': bool(err.mean()<0 and sum(x < 0 for x in fold)>=4 and err[outside].mean()<=0 and
                                                err[inside].mean()<=.05 and (100*err/truth.clip(.01)).mean()<=.05)})
    candidates.sort(key=lambda x:x['mae_delta_ml'])
    sign = {'records': candidates, 'locked': next((x for x in candidates if x['eligible']), None),
            'exploratory': candidates[0], 'oracle_train_oof_ml': scores(oracle, truth), 'photo_train_oof_ml': scores(oof, truth[..., None]),
            'dataset': data.fingerprint, 'geometry_sha256': sha256(data.root/'geometry.npz'), 'code_sha256': sha256(__file__),
            'geometry_names': NAMES, 'baseline_sha256': sha256(REFERENCE), 'dino_sha256': dino_sha, 'depth_sha256': receipt['features_sha256'],
            'train_foods': len(data.train), 'development_evaluations': 0}
    atomic_json(OUTPUT/'training-lock.json', sign)
    held, conversion = forecast(data, banks, geometry, data.train, data.val)
    original = open_ledger(REFERENCE, data)
    result = {'training_lock_sha256': sha256(OUTPUT/'training-lock.json'), 'images_per_prediction': 1, 'historical_test_evaluations': 0}
    rows = {}
    for key in ('locked', 'exploratory'):
        choice = sign[key]
        pred = original.copy()
        if choice:
            pred[..., 0] = bank.transfer(original[..., 0], held[..., 0], held[..., choice['index']], choice['gain'])
        ledger = OUTPUT / f'{key}-predictions.csv'
        save_predictions(ledger, data, pred, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), pred)
        rows[key] = {'metrics': metrics(data, pred, data.val), 'paired': paired(data, original, pred), 'ledger_sha256': sha256(ledger)}
    geometry[data.val] = lab(data, data.val)
    true = data.targets[data.val, None, 0]
    true_cloud_pred = np.exp(geometry[data.val] + conversion)
    result.update({'development': rows, 'photo_development_ml': scores(held, true[..., None]),
                   'oracle_development_ml': scores(true_cloud_pred, true), 'baseline': metrics(data, original, data.val)})
    draw = np.random.default_rng(834).integers(0, len(data.val), (10000,len(data.val)))
    pairings = {}
    for name, values, answer in [('photo', held, true), ('oracle', true_cloud_pred[:, None], true)]:
        err = abs(values - answer[..., None]).mean(1)
        delta = err - err[:, :1]
        pairings[name] = {key: np.quantile(delta[draw, i].mean(1), (.025,.975)).tolist() for i, key in enumerate(NAMES)}
    result['ci95_change_against_convex_ml'] = pairings
    np.savez_compressed(OUTPUT/'geometry-evaluation.npz', held_ids=data.val, predicted_ml=held, oracle_ml=true_cloud_pred,
                        held_geometry=geometry[data.val], train_geometry=geometry[data.train], oof_ml=oof,
                        train_ids=data.train, method=NAMES)
    atomic_json(OUTPUT/'results.json', result)
    print('training', sign['locked'], sign['exploratory'], sign['oracle_train_oof_ml'], flush=True)
    print('development', result['oracle_development_ml'], result['photo_development_ml'],
          {k: v['metrics']['selection_score'] for k,v in rows.items()}, flush=True)


if __name__ == '__main__':
    run()
