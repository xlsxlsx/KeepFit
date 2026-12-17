"""Replay the fitted physical-volume correction with the original kcal prediction."""

from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase9_physical_transfer as transfer
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = transfer.ROOT / 'metafood3d-v2-phase9-volume-only-v1'


def run():
    data = Development.load(PREPARED)
    source = transfer.OUTPUT / 'physical-ratio.csv'
    trained = read_json(transfer.OUTPUT / 'results.json')['results']['physical-ratio']
    if sha256(source) != trained['ledger_sha256']:
        raise ValueError('The fitted physical-ratio predictions changed.')
    before, fitted = (open_ledger(path, data) for path in (transfer.phase7.PARENT, source))
    candidate = np.stack((fitted[..., 0], before[..., 1]), axis=-1)
    np.testing.assert_array_equal(candidate[..., 1], before[..., 1])
    path = OUTPUT / 'locked-predictions.csv'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_predictions(path, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(path, data), candidate)
    result = {'baseline': metrics(data, before, data.val), 'candidate': metrics(data, candidate, data.val),
              'paired': paired(data, before, candidate), 'test_evaluations': 0,
              'source_volume_training_rule': trained['choices'][0], 'exploratory_post_development': True,
              'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', result)
    print(result['candidate'], result['paired'], flush=True)


if __name__ == '__main__':
    run()
