"""Replay every paired lighting prediction and check immutable split and source identities."""

import csv

import numpy as np

from . import metafood3d_v2_phase11_photo as trial
from .common import atomic_json, read_json, sha256


def run():
    data = trial.core.Development.load(trial.core.uni.common.PREPARED)
    output = trial.OUT
    result = read_json(output / 'results.json')
    lock_path = output / 'training-lock.json'
    lock = read_json(lock_path)
    path = output / 'paired-predictions.csv'
    if (result['dataset'] != data.fingerprint or result['ledger_sha256'] != sha256(path)
            or result['training_lock_sha256'] != sha256(lock_path) or lock['source_sha256'] != sha256(trial.__file__)
            or lock['train_oof_sha256'] != sha256(output / 'training-oof.npz') or lock['development_evaluations'] != 0
            or result['test_evaluations'] != 0 or 'cool-dark' in lock['training_lighting_shifts']):
        raise ValueError('Signed inputs or light sources changed after selection.')
    expected = {(data.objects[obj]['object_id'], img): (i, j)
                for i, obj in enumerate(data.val) for j, img in enumerate(data.objects[obj]['views'])}
    if (len(data.train), len(data.val), len(expected)) != (456, 51, 1020):
        raise ValueError('The fixed development cohort does not match.')
    values = {(method, light): np.full((len(data.val), trial.core.VIEWS, 2), np.nan)
              for method in result['metrics'] for light in trial.CONDITIONS}
    targets = data.targets[data.val].astype(np.float64)
    with path.open(encoding='utf-8', newline='') as stream:
        for record in csv.DictReader(stream):
            i, j = expected[record['object_id'], record['rgb_member']]
            np.testing.assert_array_equal(targets[i], [float(record['truth_ml']), float(record['truth_kcal'])])
            row = values[record['method'], record['lighting']][i, j]
            if np.isfinite(row).any():
                raise ValueError('Duplicate condition and RGB identity.')
            row[:] = [float(record['volume_ml']), float(record['energy_kcal'])]
    if not all(np.isfinite(rows).all() and (rows >= 0.).all() for rows in values.values()):
        raise ValueError('Incomplete or non-finite predictions.')
    scales = data.targets[data.train].astype(np.float64).mean(0)
    verification = {}
    for (method, light), rows in values.items():
        current = result['metrics'][method][light]
        mae = np.abs(rows - targets[:, None]).mean((0, 1))
        score = (mae / scales).mean() * 100
        drift = np.abs(rows - values[method, 'original']).mean((0, 1))
        np.testing.assert_allclose([*mae, score, *drift],
            [*current['mae_ml_kcal'], current['composite_pct'], *current['prediction_drift_from_own_clean_ml_kcal']], rtol=0., atol=1e-9)
        verification.setdefault(method, {})[light] = {'mae_ml_kcal': mae.tolist(), 'composite_pct': float(score)}
    atomic_json(output / 'verification.json', {'fingerprint': data.fingerprint, 'original_development_objects': len(data.val),
                'original_images_per_condition': len(expected), 'total_rows_verified': len(values) * len(expected),
                'historical_test_evaluations': 0, 'unseen_cool_dark_transform': True, 'results': verification})
    print(f'{len(values) * len(expected)} original-image lighting predictions independently verified.', flush=True)


if __name__ == '__main__':
    run()
