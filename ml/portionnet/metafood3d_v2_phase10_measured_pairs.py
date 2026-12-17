"""Independently compare the whole estimate and the sum on signed two-food renders."""

from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase8_verify as phase8
from .common import atomic_json, read_json


OUTPUT = Path('research/portionnet/metafood3d-v2-phase10-measured-pairs-v1')
MODELS = ('original-only', 'absolute-pair-augmentation', 'additive-contrast')


def run():
    manifest = read_json(phase8.MANIFEST)
    data = [row for row in manifest['objects'] if row['split'] in ('train', 'val')]
    lock = read_json(phase8.BASE / 'training-lock.json')
    pairs = np.asarray(lock['pairs'])
    if lock['dataset'] != manifest['fingerprint'] or lock['test_evaluations'] != 0:
        raise ValueError('The verified Phase 8 real-label paired renders changed.')
    ids = [tuple(data[i]['object_id'] for i in pair) for pair in pairs]
    individually = np.asarray([[data[i]['targets'] for i in pair] for pair in pairs], dtype=np.float32).astype(float)
    labels = np.concatenate((individually, individually.sum(1, keepdims=True)), axis=1)
    total = labels[:, 2, None]
    rng = np.random.default_rng(7)
    draw = rng.integers(len(pairs), size=(10000, len(pairs)))
    results = {}
    for name in MODELS:
        file = phase8.BASE / f'held-pairs-{name}.csv'
        predictions = phase8.pair_ledger(file, ids, labels, lock['ledger_sha256'][name])
        prior = np.abs(predictions[:, 2] - total)
        parts = predictions[:, :2].sum(1)
        errors = np.abs(parts - total)
        delta = (errors - prior).mean(1)
        results[name] = {'whole_mae_ml_kcal': prior.mean((0, 1)).tolist(), 'sum_mae_ml_kcal': errors.mean((0, 1)).tolist(),
                         'whole_mape_pct': (100. * (prior / total).mean((0, 1))).tolist(),
                         'sum_mape_pct': (100. * (errors / total).mean((0, 1))).tolist(),
                         'sum_minus_whole_mae_ml_kcal': delta.mean(0).tolist(),
                         'paired_ci95_ml_kcal': np.quantile(delta[draw].mean(1), (.025, .975), axis=0).T.tolist(),
                         'n_pairs_better_volume_and_energy': [int((delta[:, i] < 0).sum()) for i in (0, 1)]}
    atomic_json(OUTPUT / 'results.json', {'results': results, 'pairs': len(pairs), 'same_camera_views': 4,
                                         'dataset': manifest['fingerprint'], 'test_evaluations': 0})
    print(results)


if __name__ == '__main__':
    run()
