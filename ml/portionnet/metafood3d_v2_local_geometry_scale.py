"""Exchange local shape and absolute scan scale to diagnose single-view volume errors."""

from itertools import product

import numpy as np

from . import metafood3d_v2_local_geometry_distill as local
from . import metafood3d_v2_projected_scale as ruler
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = local.OUTPUT / 'scale-diagnostic'


def ranks(value, truth, bands):
    """Score pairs of places equally far from the visible edge with clear scan differences."""
    i, j = np.triu_indices(value.shape[-1], 1)
    valid = (bands[:, i] * bands[:, j]).sum(-1) > 0
    diff = truth[:, i] - truth[:, j]
    keep = valid & (abs(diff) >= .15)
    order = (value[:, i] - value[:, j]) * diff
    wins = (keep * ((order > 1.e-8) + .5 * (abs(order) <= 1.e-8))).sum(1)
    counts = keep.sum(1)
    return wins.reshape(-1, VIEWS).sum(1), counts.reshape(-1, VIEWS).sum(1)


def run():
    data = Development.load(PREPARED)
    results = read_json(local.OUTPUT / 'results.json')
    path = local.OUTPUT / 'development-maps.npz'
    archive_hash = sha256(path)
    if archive_hash != results['map_sha256']:
        raise ValueError('The student prediction archive changed.')
    ids, slots, _ = local.cells.land.signed_rows(data)
    n = int(np.isin(ids, data.train).sum())
    _, t_fit, scan_hash = local.load_scan(data, 'train', ids[:n], slots[:n])
    photo = local.photo_features(data, ids, slots)
    _, bands = local.group_pixels(photo)
    anchor_support = bands.sum(-1)
    scan_train, train_hull = ruler.scans(data, data.train)
    native_scale = scan_train.sum(2)[np.searchsorted(data.train, ids[:n]), slots[:n]]
    train_shape = np.log((t_fit * anchor_support[:n]).mean(1).clip(.005))
    train_packing = train_hull[np.searchsorted(data.train, ids[:n])] - native_scale
    packing_offset = np.median(train_packing - train_shape)
    constant = np.median(train_packing)

    pose = ruler.physical.pose.load(data)
    np.testing.assert_array_equal(ids, pose['ids'])
    np.testing.assert_array_equal(slots, pose['slots'])
    rgb, outline, digest = ruler.physical.visible.visual.rgb_inputs(data)
    depth, stamp = ruler.physical.visible.visual.checked_moge(
        ruler.physical.visible.DENSE, data, ruler.physical.visible.WEIGHT_SHA256)
    assets = rgb[0], outline, depth, ids, slots, (scan_train, train_hull)
    h, _, geometry = ruler.forecast(data, assets, data.train, data.val, pose['dev'])
    np.testing.assert_array_equal(h, np.arange(n, len(ids)))
    rgb_scale = 2 * geometry['native_diameter'] + geometry['thickness']
    material = geometry['fill'][:, 0]
    proof = {'base_experiment': archive_hash, 'train_scans': scan_hash, 'source_sha256': sha256(__file__),
             'dataset': data.fingerprint, 'rgb': digest, 'moge': stamp['features_sha256'],
             'packing_offset': float(packing_offset), 'constant_log_packing': float(constant),
             'historical_test_evaluations': 0}

    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], ids[n:])
        np.testing.assert_array_equal(archive['slots'], slots[n:])
        np.testing.assert_array_equal(archive['support'], anchor_support[n:])
        student = {arm: np.stack([archive[f'{arm}_{seed}_relative_thickness'] for seed in local.SEEDS])
                   for arm in ('global_profile', 'aligned', 'shuffled', 'wrong_view', 'wrong_specimen')}
        local_ranks = {arm: np.stack([archive[f'{arm}_{seed}_per_band_residual'] for seed in local.SEEDS])
                       for arm in student}
        scan = archive['target'] * anchor_support[n:]
        residual = archive['target_local_residual']
    predict_shape = lambda x: packing_offset + np.log(x.mean(-1).clip(.005))
    shape = {'constant': constant, **{arm: predict_shape(maps) for arm, maps in student.items()}}
    rgb_forecasts = {arm: np.exp((rgb_scale + amount + material).clip(-2., 10.))
                     for arm, amount in shape.items()}
    # Reference-scale predictions below explicitly include development geometry.
    scan_dev, hull_dev = ruler.scans(data, data.val)
    scan_scale = scan_dev.sum(2).ravel()
    shape['scan'] = predict_shape(scan)
    volumetric = {'rgb_scale/' + arm: estimate for arm, estimate in rgb_forecasts.items()}
    volumetric['rgb_scale/scan'] = np.exp((rgb_scale + shape['scan'] + material).clip(-2., 10.))
    volumetric.update({'scan_scale/' + arm: np.exp((scan_scale + amount + material).clip(-2., 10.))
                       for arm, amount in shape.items()})
    volumetric['scan_hull/rgb_conversion'] = np.exp((hull_dev.repeat(VIEWS) + material).clip(-2., 10.))

    truth = data.targets[ids[n:], 0]
    scores, errors = {}, {}
    for name, pred in volumetric.items():
        delta = np.abs(pred - truth)
        errors[name] = delta.mean(0) if pred.ndim == 2 else delta
        scores[name] = {'volume_mae_ml': float(delta.mean()), 'volume_mape_pct': float((delta / truth).mean() * 100)}
    draw = np.random.default_rng(370).integers(len(data.val), size=(12000, len(data.val)))
    pairs = {}
    for scale, a, b in product(('rgb_scale', 'scan_scale'), ('global_profile', 'aligned'), ('aligned', 'scan')):
        if a != b:
            pairs[f'{scale}:{b}_vs_{a}'] = local.intervals(errors[f'{scale}/{a}'], errors[f'{scale}/{b}'], draw)
    pairs['scan_scale_vs_rgb_scale_with_student_map'] = local.intervals(
        errors['rgb_scale/aligned'], errors['scan_scale/aligned'], draw)

    rank_table = {}
    for arm, maps in local_ranks.items():
        values = [ranks(m, residual, bands[n:]) for m in maps]
        correct = np.mean([result[0] for result in values], axis=0)
        counts = values[0][1]
        keep = counts > 0
        rank_table[arm] = {'eligible_pairs': int(counts.sum()), 'eligible_specimens': int(keep.sum()),
                           'specimen_equal_accuracy_pct': float(100 * np.mean(correct[keep] / counts[keep]))}
    wrong, counts = ranks(np.zeros_like(residual), residual, bands[n:])
    np.testing.assert_allclose(wrong, .5 * counts)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    ledger = []
    for i, (object_id, slot) in enumerate(zip(ids[n:], slots[n:], strict=True)):
        record = data.objects[object_id]
        row = {'object_id': record['object_id'], 'rgb_member': record['views'][slot],
               'true_volume_ml': float(truth[i])}
        for name, pred in volumetric.items():
            if pred.ndim == 2:
                row.update({f'{name}/{seed}': float(pred[j, i]) for j, seed in enumerate(local.SEEDS)})
            else:
                row[name] = float(pred[i])
        ledger.append(row)
    file = OUTPUT / 'predictions.csv'
    save_csv(file, ledger)
    atomic_json(OUTPUT / 'results.json', {**proof, 'scores': scores, 'paired': pairs, 'within_band_ranking': rank_table,
                'absolute_scale_median_relative_error_pct': float(100 * np.median(abs(np.expm1(rgb_scale - scan_scale)))),
                'held_specimens': len(data.val), 'held_views': len(ids) - n, 'predictions_sha256': sha256(file)})
    print('Volume', {k: round(v['volume_mae_ml'], 2) for k, v in scores.items()}, flush=True)
    print('Within-band rank accuracy', rank_table, flush=True)


if __name__ == '__main__':
    run()
