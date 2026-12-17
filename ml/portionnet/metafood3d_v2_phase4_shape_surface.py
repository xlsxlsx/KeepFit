"""Describe visible 3D point/normal relationships for single-image portion estimation."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape as hull
from . import metafood3d_v2_phase4_shape_trust as trust
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_grid import OUTPUT as GRID, TRAIN_VIEWS
from .metafood3d_v2_phase3_patch_distribution import numeric_kernel
from .metafood3d_v2_phase3_view_kernel import strong_reference
from .metafood3d_v2_seed7_moge3_spatial import read_grid
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = hull.common.ROOT / 'metafood3d-v2-phase4-shape-surface-v1'
PARENT = trust.OUTPUT / 'locked-predictions.csv'
ARMS = ('summary', 'surface', 'surface-hull')
WEIGHTS = (0., .0625, .125, .25, .50, .75, 1.)


def descriptor(values):
    cell = values.transpose(1, 2, 0).reshape(-1, 7)
    points = cell[cell[:, 6] >= .25]
    if len(points) < 6:
        points = cell[cell[:, 6] > 0.]
    if len(points) < 6:
        return np.zeros(34, dtype=np.float64)
    if len(points) > 128:
        points = points[np.linspace(0, len(points) - 1, 128, dtype=int)]
    xyz = points[:, :3].astype(np.float64)
    normal = hull.common.unit(points[:, 3:6].astype(np.float64))
    a, b = np.triu_indices(len(points), k=1)
    edge = xyz[a] - xyz[b]
    distance = np.linalg.norm(edge, axis=1)
    direction = edge / distance[:, None].clip(.001)
    cosine = np.abs((normal[a] * normal[b]).sum(1))
    alignment = .5 * (np.abs((normal[a] * direction).sum(1)) + np.abs((normal[b] * direction).sum(1)))
    q = (.10, .25, .50, .75, .90)
    result = [*np.quantile(distance, q), *np.quantile(cosine, q), *np.quantile(alignment, q)]
    distance_bands = np.digitize(distance, np.quantile(distance, (1/3, 2/3)))
    for band in range(3):
        loc = distance_bands == band
        result.extend((*np.quantile(cosine[loc], (.2, .5, .8)), *np.quantile(alignment[loc], (.2, .5, .8)))
                      if loc.any() else (0.,) * 6)
    result.append(float(cell[:, 6].mean()))
    return np.asarray(result)


def view_pack(data, ids, values, objects):
    checked = np.isin(ids // VIEWS, objects)
    rows = ids[checked].reshape(len(objects), -1)
    if not np.array_equal(rows // VIEWS, np.broadcast_to(objects[:, None], rows.shape)):
        raise ValueError('Grid rows do not map to the requested original specimen and RGB identities.')
    return rows % VIEWS, values[checked].reshape(*rows.shape, -1)


def visual_kernel(left, right):
    gram, cross = 0., 0.
    for a, b, w in zip(left, right, (.50, .25, .25), strict=True):
        center = a.mean((0, 1))
        source = hull.common.unit(a.mean(1) - center)
        query = hull.common.unit(b.reshape(-1, b.shape[-1]) - center)
        s, q = source @ source.T, query @ source.T
        gram += w * (s + np.exp(3. * (s - 1.)))
        cross += w * (q + np.exp(3. * (q - 1.)))
    return gram, cross


def fit(data, bank, left_map, right_map, left, right, left_feat, right_feat, point):
    if np.intersect1d(left, right).size or not np.isin(left, data.train).all():
        raise ValueError('Both original training labels and a disjoint RGB query are required.')
    rgb, outline, geometry = bank
    ix, qx = (left[:, None], left_map), (right[:, None], right_map)
    a, b = visual_kernel([x[ix] for x in rgb], [x[qx] for x in rgb])
    og, ox = numeric_kernel(outline[ix], outline[qx])
    dg, dx = numeric_kernel(geometry[ix], geometry[qx])
    fg, fx = numeric_kernel(left_feat, right_feat)
    gram, cross = a + .4 * og + .3 * dg, b + .4 * ox + .3 * dx
    y = np.log(data.targets[left].astype(np.float64).clip(.01))
    plain, _ = hull.common.readout(gram, cross, y)
    spatial, _ = hull.common.readout(gram + .35 * fg, cross + .35 * fx, y)
    scale, _ = hull.common.readout(og + .65 * dg + .35 * fg + .25 * a,
                                   ox + .65 * dx + .35 * fx + .25 * b, point[left, 1:2])
    fill, _ = hull.common.readout(a + .20 * fg, b + .20 * fx, y - point[left, 1:2])
    return {name: np.exp(x.clip(-5., 9.3)).reshape(*right_map.shape, 2)
            for name, x in zip(ARMS, (plain, spatial, fill + scale), strict=True)}


def updated_reference(data):
    document = read_json(trust.OUTPUT / 'results.json')
    trust_lock = read_json(trust.OUTPUT / 'training-lock.json')
    if document['ledger_sha256'] != sha256(PARENT) or document['training_lock_sha256'] != sha256(trust.OUTPUT / 'training-lock.json'):
        raise ValueError('New incumbent parent ledger is not the frozen qualified experiment.')
    strong, energy_slots, strong_energy, _ = strong_reference(data)
    hull_pack = hull.OUTPUT / 'training-oof.npz'
    trust_pack = trust.OUTPUT / 'training-oof.npz'
    if (read_json(hull.OUTPUT / 'training-lock.json')['oof_sha256'] != sha256(hull_pack)
            or trust_lock['risk_oof_sha256'] != sha256(trust_pack)):
        raise ValueError('Parent training evidence changed.')
    with np.load(hull_pack, allow_pickle=False) as prior, np.load(trust_pack, allow_pickle=False) as trust_data:
        for pkg in (prior, trust_data):
            np.testing.assert_array_equal(pkg['ids'], data.train)
            np.testing.assert_array_equal(pkg['frames'], data.view_indices[data.train])
        masks = trust_data['masks']
        for j, endpoint in enumerate(trust_lock['selected']):
            if not endpoint['strength']:
                continue
            delta = (np.log1p(prior[endpoint['arm']][..., j]) - np.log1p(prior[hull.CONTROL][..., j])).clip(-.50, .50)
            allow = {'both': np.ones_like(delta, dtype=bool), 'up': delta > 0., 'down': delta < 0.}[endpoint['direction']]
            change = delta * masks[..., endpoint['risk_column']] * allow * endpoint['strength']
            strong[..., j] = np.expm1((np.log1p(strong[..., j]) + change).clip(0.))
            if j == 1:
                strong_energy = np.expm1((np.log1p(strong_energy) + change[np.arange(len(data.train))[:, None], energy_slots]).clip(0.))
    return strong, energy_slots, strong_energy


def screen(data, oof, views, anchors, energy_slots, strong_energy):
    owner = np.arange(len(data.train))[:, None]
    strong = anchors[owner, views]
    overlap = np.any(views[..., None] == energy_slots[:, None, :], axis=2)
    new_energy = strong[..., 1].copy()
    for j in range(energy_slots.shape[1]):
        same = views == energy_slots[:, j, None]
        new_energy = np.where(same, strong_energy[:, j, None], new_energy)
    truth = data.targets[data.train, None, :]
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(trust.SEED)]
    best, trials = [], []
    for j in (0, 1):
        base = oof['summary'][..., j]
        options = []
        for arm in ARMS[1:]:
            for strength in WEIGHTS:
                comparisons = [(base, np.ones_like(overlap)), (strong[..., j], np.ones_like(overlap))]
                if j == 1:
                    comparisons.append((new_energy, overlap))
                evidence = []
                for before, mask in comparisons:
                    pred = hull.common.transfer(before, base, oof[arm][..., j], strength) if strength else before
                    diff = np.abs(pred - truth[..., j]) - np.abs(before - truth[..., j])
                    count = mask.sum(1)
                    grouped = np.divide((diff * mask).sum(1), count, out=np.zeros(len(count)), where=count > 0)
                    changes = [float(grouped[f][count[f] > 0].mean()) for f in folds]
                    evidence.append({'mae_change': float(grouped[count > 0].mean()), 'fold_wins': sum(x < 0. for x in changes),
                                     'fold_changes': changes, 'frames': int(mask.sum())})
                eligible = not strength or all(x['mae_change'] < 0. and x['fold_wins'] >= 4 for x in evidence)
                options.append({'arm': arm, 'strength': strength, 'eligible': eligible, 'evidence': evidence,
                                'worst': max(x['mae_change'] for x in evidence)})
        best.append(min((x for x in options if x['eligible']), key=lambda item: item['worst']))
        trials.append(options)
    return best, trials


def run(stage, output):
    data = Development.load(hull.common.PREPARED)
    rgb, outline, dino_hash = hull.common.rgb_inputs(data)
    geo, geo_stamp = hull.common.checked_moge(hull.DENSE, data, hull.WEIGHT_SHA256)
    point, point_hash = hull.point_targets(data)
    ids, grids, stamp = read_grid(data, GRID)
    training = np.isin(ids // VIEWS, data.train)
    tr_view, tr = view_pack(data, ids[training], np.stack([descriptor(x) for x in grids.numpy()[training]]), data.train)
    if tr_view.shape != (len(data.train), TRAIN_VIEWS):
        raise ValueError('Expected exactly five original training RGBs per object.')
    plan_path, lock_path, archive_path = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    plan = {'seed': trust.SEED, 'dataset': data.fingerprint, 'test_evaluations': 0, 'images_per_prediction': 1,
            'source_sha256': sha256(__file__), 'parent_ledger_sha256': sha256(PARENT),
            'grid_sha256': stamp['archive_sha256'], 'point_sha256': point_hash, 'dino_sha256': dino_hash,
            'geometry_sha256': geo_stamp['features_sha256'], 'strengths': list(WEIGHTS), 'arms': list(ARMS),
            'descriptor': 'rotation-invariant distributions of MoGe XYZ pair distance and normal-angle relationships'}
    bank = rgb, outline, geo
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
        oof = {name: np.full((*tr_view.shape, 2), np.nan) for name in ARMS}
        for i, (left, held) in enumerate(data.folds(trust.SEED), 1):
            a, b = (np.searchsorted(data.train, k) for k in (left, held))
            pred = fit(data, bank, tr_view[a], tr_view[b], left, held, tr[a], tr[b], point)
            for name, rows in pred.items():
                oof[name][b] = rows
            print(f'Surface pair directions fold {i}/5 complete.', flush=True)
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Training prediction table is incomplete.')
        strong, energy_slots, energy = updated_reference(data)
        selected, trials = screen(data, oof, tr_view, strong, energy_slots, energy)
        np.savez_compressed(archive_path, ids=data.train, slots=tr_view, descriptor=tr, **oof)
        lock = {'plan_sha256': sha256(plan_path), 'archive_sha256': sha256(archive_path), 'selected': selected, 'trials': trials,
                'development_evaluations': 0, 'test_evaluations': 0,
                'training_mae': {name: np.abs(pred - data.targets[data.train, None]).mean((0, 1)).tolist() for name, pred in oof.items()}}
        atomic_json(lock_path, lock)
        print('Locked:', [(r['arm'], r['strength']) for r in selected], flush=True)
        return

    lock = read_json(lock_path)
    if (read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path)
            or lock['archive_sha256'] != sha256(archive_path)):
        raise ValueError('The frozen surface experiment no longer replays.')
    if not any(r['strength'] for r in lock['selected']):
        print('Development evaluation skipped because the strength is zero.', flush=True)
        return
    if (output / 'results.json').exists():
        raise FileExistsError(output / 'results.json')
    dev_view, dev = view_pack(data, ids[~training], np.stack([descriptor(x) for x in grids.numpy()[~training]]), data.val)
    np.testing.assert_array_equal(dev_view, np.tile(np.arange(VIEWS), (len(data.val), 1)))
    pred = fit(data, bank, tr_view, dev_view, data.train, data.val, tr, dev, point)
    before = open_ledger(PARENT, data)
    result = before.copy()
    for j, recipe in enumerate(lock['selected']):
        if recipe['strength']:
            result[..., j] = hull.common.transfer(before[..., j], pred['summary'][..., j], pred[recipe['arm']][..., j], recipe['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(result, open_ledger(ledger, data))
    numbers = {'metrics': metrics(data, result, data.val), 'baseline': metrics(data, before, data.val),
               'paired': paired(data, before, result), 'training_lock_sha256': sha256(lock_path), 'ledger_sha256': sha256(ledger),
               'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(output / 'results.json', numbers)
    print(f"Locked development composite {numbers['metrics']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
