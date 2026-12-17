"""Replay piece sums against measured whole-object targets and match Phase 8/9 controls."""

import csv

import numpy as np

from . import metafood3d_v2_phase10_digital_parts as experiment
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development


def run():
    data = Development.load(experiment.cut.uni.common.PREPARED)
    root = experiment.OUTPUT
    result = read_json(root / 'results.json')
    path = root / 'piece-predictions.csv'
    if (result['ledger_sha256'] != sha256(path) or result['dataset'] != data.fingerprint
            or result['slots'] != experiment.SLOTS.tolist() or result['historical_evaluations'] != 0):
        raise ValueError('Unexpected cohort or piece ledger.')
    targets = data.targets[data.val].astype(np.float64)
    normalizer = data.targets[data.train].astype(np.float64).mean(0)
    original_rows = {(data.objects[obj]['object_id'], data.objects[obj]['views'][slot]): (i, j)
                     for i, obj in enumerate(data.val) for j, slot in enumerate(experiment.SLOTS)}
    rows = {(method, mode, n): np.full((len(data.val), len(experiment.SLOTS), n, 2), np.nan)
            for method in result['results'] for mode in experiment.MODES for n in experiment.COUNTS}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            i, j = original_rows[row['object_id'], row['rgb_member']]
            np.testing.assert_array_equal(targets[i], [float(row['whole_true_volume_ml']), float(row['whole_true_energy_kcal'])])
            arr = rows[row['method'], row['framing'], int(row['parts'])]
            slot = int(row['piece']) - 1
            if np.isfinite(arr[i, j, slot]).any():
                raise ValueError('Duplicate original-frame digital piece.')
            arr[i, j, slot] = [float(row['pred_volume_ml']), float(row['pred_energy_kcal'])]
    if not all(np.isfinite(array).all() and (array >= 0.).all() for array in rows.values()):
        raise ValueError('The piece ledger is incomplete or has invalid values.')
    metrics = {}
    for (method, mode, n), array in rows.items():
        whole = rows[method, mode, 1][:, :, 0]
        summed = array.sum(2)
        errors = np.abs(summed - targets[:, None])
        mae = errors.mean((0, 1))
        score = (mae / normalizer).mean() * 100
        stamp = result['results'][method][mode][str(n)]
        np.testing.assert_allclose([*mae, score], [*stamp['mae_ml_kcal'], stamp['composite_pct']], rtol=0., atol=1e-9)
        np.testing.assert_allclose(np.median(summed / whole.clip(.001), axis=(0, 1)), stamp['median_sum_to_same_frame_full_ratio'], rtol=0., atol=1e-9)
        metrics.setdefault(method, {}).setdefault(mode, {})[str(n)] = {'mae_ml_kcal': mae.tolist(), 'composite_pct': float(score)}

    earlier = experiment.cut.OUTPUT / 'paired-cut-predictions.csv'
    stamp = read_json(experiment.cut.OUTPUT / 'results.json')
    if stamp['ledger_sha256'] != sha256(earlier):
        raise ValueError('Phase 8 single-piece control changed.')
    conditions = [('canvas', 1, 0), ('canvas', 2, 0), ('canvas', 2, 1), ('reframe', 2, 0), ('reframe', 2, 1), ('reframe', 1, 0)]
    maps = dict(zip(('full', *experiment.cut.FORMS), conditions, strict=True))
    checked = 0
    reference_rounding = np.zeros(2)
    with earlier.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['object_id'], row['rgb_member']
            if row['model'] != 'rgb-outline-depth' or key not in original_rows:
                continue
            i, j = original_rows[key]
            frame, n, k = maps[row['condition']]
            previous = np.array([float(row['volume_ml']), float(row['energy_kcal'])])
            current = rows['original', frame, n][i, j, k]
            # Packed arithmetic changes single-precision kernel multiplication order.
            np.testing.assert_allclose(current, previous, rtol=1e-6, atol=2e-4)
            reference_rounding = np.maximum(reference_rounding, np.abs(current - previous))
            checked += 1
    if checked != len(original_rows) * len(maps):
        raise ValueError('Earlier original-canvas and reframed controls have incomplete overlap.')
    atomic_json(root / 'verification.json', {'dataset': data.fingerprint, 'piece_rows': sum(x.size // 2 for x in rows.values()),
                'controlled_phase8_overlap_rows': checked, 'maximum_overlap_prediction_delta_ml_kcal': reference_rounding.tolist(),
                'original_views': len(original_rows), 'objects': len(data.val),
                'test_evaluations': 0, 'matches': metrics, 'ledger_sha256': sha256(path)})
    print(f'{sum(x.size // 2 for x in rows.values())} piece rows independently verified. {checked} match Phase 8 controls.', flush=True)


if __name__ == '__main__':
    run()
