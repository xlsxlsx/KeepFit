"""Measure genuine same-food portions that appear equal in size or smaller in a photo."""

from pathlib import Path

import numpy as np

from . import metafood3d_v2_paper_scale as prior
from . import metafood3d_v2_paper_scale_ratios as ratio
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_seed7_moge_capacity import FOREGROUND
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-camera-real-pairs-v1')
MARGIN = np.log(1.05)


def summarize(predicted, large, small, truth, rows):
    n = rows.sum(1)
    nonempty = n > 0
    held = rows[:, :, None]
    delta = predicted[large] - predicted[small]
    actual = (truth[large] - truth[small])[:, None]
    order = (delta > 0.).astype(float) + .5 * (delta == 0.)
    absolute = np.abs(delta - actual)
    average = lambda quantity: (np.where(held, quantity, 0.).sum(1)[nonempty] / n[nonempty, None]).mean(0).tolist()
    return {'specimen_pairs': int(nonempty.sum()), 'aligned_views': int(rows.sum()),
            'correct_order_fraction_ml_kcal': average(order), 'difference_mae_ml_kcal': average(absolute)}


def run():
    data = Development.load(PREPARED)
    mapping = prior.bookends(data, data.train)
    folds = list(prior.revised_folds(data, mapping))
    rotor = np.full(len(data.objects), -1)
    for number, (_, held) in enumerate(folds):
        rotor[held] = number
    if (rotor[mapping[:, 0]] != rotor[mapping[:, 1]]).any() or not np.isin(mapping, data.train).all():
        raise ValueError('Each pair must be assessed by a single model trained on neither food specimen.')
    previous = read_json(prior.OUTPUT / 'training-lock.json')
    ratio_lock = read_json(ratio.OUTPUT / 'training-lock.json')
    old = prior.OUTPUT / 'training-oof.npz'
    better = ratio.OUTPUT / 'training-oof.npz'
    if (previous['dataset'] != data.fingerprint or previous['fit_folds'] != [fit.tolist() for fit, _ in folds]
            or previous['oof_sha256'] != sha256(old) or ratio_lock['oof_sha256'] != sha256(better)
            or ratio_lock['prior_lock_sha256'] != sha256(prior.OUTPUT / 'training-lock.json')):
        raise ValueError('Grouped OOF estimates and input manifests changed.')
    with np.load(FOREGROUND, allow_pickle=False) as foreground:
        if foreground['fingerprint'].item() != data.fingerprint:
            raise ValueError('The apparent-area measurements must match original RGB identities.')
        log_area = foreground['features'][data.train, :, 0].astype(np.float64)
    small, large = np.searchsorted(data.train, mapping).T
    log_extent = (log_area[large] - log_area[small]) / 2.
    observed = {'all': np.ones_like(log_extent, dtype=bool), 'looks_larger': log_extent > MARGIN,
                'looks_equal_within_5pct': np.abs(log_extent) <= MARGIN, 'looks_smaller': log_extent < -MARGIN}
    truth = data.targets[data.train].astype(np.float64)
    with np.load(old, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['fit_dataset_ids'], data.train)
        forecasts = {name: archive[f'original-{name}'] for name in ('rgb-only', 'shape-only', 'shape-native')}
    with np.load(better, allow_pickle=False) as archive:
        for arm in ratio.ARMS:
            forecasts[arm] = archive[f'{arm}-original']
    floors = {}
    for group, selected in observed.items():
        value = selected.sum(1)
        nonempty = value > 0
        if not nonempty.any():
            raise ValueError('The challenge requires enough samples in each prespecified group.')
        view_success = (log_extent > 0.).astype(float) + .5 * (log_extent == 0.)
        floors[group] = {'specimen_pairs': int(nonempty.sum()), 'aligned_views': int(selected.sum()),
                         'apparent_extent_order_fraction': float(((view_success * selected).sum(1)[nonempty] / value[nonempty]).mean())}
    records = {}
    for arm, p in forecasts.items():
        if p.shape != (len(data.train), VIEWS, 2) or not np.isfinite(p).all():
            raise ValueError('The held OOF ledger is incomplete.')
        records[arm] = {group: summarize(p, large, small, truth, mask) for group, mask in observed.items()}
        print(arm, {group: round(100 * x['correct_order_fraction_ml_kcal'][0], 2) for group, x in records[arm].items()}, flush=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'relative_apparent_margin': 1.05,
                'input_outline_sha256': sha256(FOREGROUND), 'source_oof_sha256': [sha256(old), sha256(better)],
                'views_per_pair': VIEWS, 'total_distinct_pairs': len(mapping), 'area_alone': floors, 'models': records,
                'historical_test_evaluations': 0, 'development_evaluations': 0,
                'protocol': 'Pair-equally-weighted viewing directions. Each pair shares a held fold and contains two distinct same-class specimens.'})


if __name__ == '__main__':
    run()
