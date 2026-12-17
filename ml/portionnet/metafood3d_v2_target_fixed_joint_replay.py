"""Replay independently fixed single-image volume and calorie candidates on the same views."""

from pathlib import Path

import numpy as np

from . import metafood3d_v2_target_ratio_guard as heat
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-target-fixed-joint-v1')
ROOT = OUTPUT.parent
VOLUME = ROOT / 'portionnet-target-complement-v1/phase7-plus-protected-predictions.csv'
REFERENCE = ROOT / 'portionnet-selective-rgb-tail-v1/locked-predictions.csv'


def run():
    data = Development.load(PREPARED)
    before = open_ledger(REFERENCE, data)
    volume = open_ledger(VOLUME, data)
    np.testing.assert_array_equal(volume[..., 1], before[..., 1])
    receipt = read_json(heat.OUTPUT / 'results.json')
    if receipt['lock_sha256'] != sha256(heat.OUTPUT / 'training-lock.json') or receipt['dataset'] != data.fingerprint:
        raise ValueError('The heat-correction recipe or development identities changed.')
    expected = data.targets[data.val].astype(np.float64)
    normalizer = data.targets[data.train].mean(0, dtype=np.float64)
    initial_error = np.abs(before - expected[:, None])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name in ('strict', 'best-train'):
        file = heat.OUTPUT / f'{name}-predictions.csv'
        if receipt['development'][name]['ledger_sha256'] != sha256(file):
            raise ValueError('Single-RGB calorie predictions changed.')
        kcal = open_ledger(file, data)
        np.testing.assert_array_equal(kcal[..., 0], before[..., 0])
        p = np.stack((volume[..., 0], kcal[..., 1]), axis=-1)
        out = OUTPUT / f'{name}-heat-plus-fixed-volume.csv'
        save_predictions(out, data, p, data.val)
        np.testing.assert_array_equal(open_ledger(out, data), p)
        error = np.abs(p - expected[:, None])
        effects = 100. * ((error - initial_error) / normalizer).mean((1, 2))
        biggest = int(effects.argmin())
        main = metrics(data, p, data.val)
        scores[name] = {'development': main, 'volume_reference': str(VOLUME), 'heat_reference': str(file),
                        'heat_sha256': sha256(file), 'volume_sha256': sha256(VOLUME), 'result_sha256': sha256(out),
                        'paired_vs_prior': paired(data, before, p), 'changed_images': int(np.any(p != before, -1).sum()),
                        'independent_specimens_improved': int((effects < 0.).sum()),
                        'largest_gainer': data.objects[data.val[biggest]]['object_id'],
                        'delta_without_largest_gainer_pp': float(np.delete(effects, biggest).mean()),
                        'remaining_composite_gap_pp': float(main['selection_score'] * 100 - 25)}
        print(name, main, scores[name]['largest_gainer'], scores[name]['delta_without_largest_gainer_pp'], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                'prior_development_sha256': sha256(REFERENCE), 'results': scores, 'historical_test_evaluations': 0,
                'interpretation': 'Frozen-axis exploratory replay. The underlying Phase 7 volume candidate did not qualify on training folds.'})


if __name__ == '__main__':
    run()
