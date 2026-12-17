"""Verify the resized RGB identity, scores, and paired specimen comparisons."""

from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase8_resize_features import VARIANTS
from .metafood3d_v2_phase8_resize_verify import read_ledger
from .metafood3d_v2_under30 import Development, PREPARED


ROOT = Path('research/portionnet/metafood3d-v2-phase9-resize-pairs-v1')
FOLDERS = {'pairs': ROOT, 'size': ROOT.with_name('metafood3d-v2-phase9-resize-size-v1'),
           'frontier': ROOT.with_name('metafood3d-v2-phase9-resize-frontier-v1')}
CONTRASTS = {'pairs': ('paired-minimax-zero-consistency', 'paired-minimax'),
             'size': ('no-real-size-contrast', 'dual-consistency-minimax'),
             'frontier': ('original-only', 'original-budget-0pp')}


def paired(rows, draws):
    intervals = np.quantile(rows[:, draws].mean(-1), [.025, .975], axis=1).T
    return rows.mean(-1).tolist(), intervals.tolist()


def run():
    data = Development.load(PREPARED)
    truth, train = (data.targets[ids].astype(float) for ids in (data.val, data.train))
    scale = train.mean(0)
    expected = {(data.objects[i]['object_id'], name): data.targets[i].astype(float)
                for i in data.val for name in data.objects[i]['views']}
    draws = np.random.default_rng(7).integers(len(data.val), size=(10_000, len(data.val)))
    verified = {}
    for name, folder in FOLDERS.items():
        result = read_json(folder / 'results.json')
        path = folder / 'development-predictions.npz'
        if (result['archive_sha256'] != sha256(path) or result['test_evaluations'] != 0
                or result['training_lock_sha256'] != sha256(folder / 'training-lock.json')):
            raise ValueError(f'The training or development artifact changed for {name}.')
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['ids'], data.val)
            np.testing.assert_array_equal(saved['frames'], data.view_indices[data.val])
            n_csv = 0
            for label, details in result['results'].items():
                estimate = saved[label]
                if estimate.shape != (len(VARIANTS), *data.view_indices[data.val].shape, 2) or not np.isfinite(estimate).all() or np.any(estimate < 0):
                    raise ValueError('Every scored image must yield two finite nonnegative estimates.')
                mae = np.abs(estimate - truth[None, :, None, :]).mean((1, 2))
                score = (mae / scale).mean(1) * 100.
                np.testing.assert_allclose(score, [details['scores'][v]['composite_pct'] for v in VARIANTS], atol=1.e-12, rtol=0.)
                for k, variant in enumerate(VARIANTS):
                    csv = folder / f'{label}-{variant}.csv'
                    if csv.exists():
                        if sha256(csv) != result['ledger_sha256'][csv.name]:
                            raise ValueError(f'CSV digest changed for {csv.name}.')
                        np.testing.assert_array_equal(read_ledger(csv, expected), estimate[k].reshape(-1, 2))
                        n_csv += 1
            first, second = CONTRASTS[name]
            a, b = (saved[x] for x in (first, second))
            mae_change = (100. * (np.abs(b - truth[None, :, None, :]) - np.abs(a - truth[None, :, None, :])) / scale).mean((2, 3))
            drift = (100. * (np.abs(b[3:] - b[:1]) - np.abs(a[3:] - a[:1])) / scale).mean((0, 2, 3))
            changes, bounds = paired(mae_change, draws)
            drift_change, drift_bounds = paired(drift[None, :], draws)
        verified[name] = {'scored_readouts': len(result['results']), 'replayed_csv': n_csv, 'archive_sha256': sha256(path),
                          'paired_comparison': [first, second], 'composite_change_pp': dict(zip(VARIANTS, changes, strict=True)),
                          'composite_change_ci95_pp': dict(zip(VARIANTS, bounds, strict=True)),
                          'mean_zoom_drift_change_pp': drift_change[0], 'mean_zoom_drift_change_ci95_pp': drift_bounds[0]}
        print(f'Replayed {name}, {len(expected)} RGB identities per variant and {n_csv} CSV ledgers.', flush=True)
    atomic_json(ROOT / 'verification.json', {'verified': verified, 'development_objects': len(data.val),
                'development_images_per_variant': len(expected), 'verification_sha256': sha256(__file__), 'test_evaluations': 0})


if __name__ == '__main__':
    run()
