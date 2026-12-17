"""Replay the earlier selective two-view rules under the new capture stress tests."""

import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase11_selective_view as old
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_paper_scale_transfer import REFERENCE
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/portionnet-multidirection-target-v1')


def run():
    data = Development.load(PREPARED)
    base = open_ledger(REFERENCE, data)
    actual = data.targets[data.val, None].astype(np.float64)
    scale = data.targets[data.train].astype(np.float64).mean(0)
    filed = read_json(old.OUTPUT / 'results.json')
    selection = old.OUTPUT / 'selection-ledger.csv'
    if sha256(selection) != filed['selection_ledger_sha256'] or filed['dataset'] != data.fingerprint:
        raise ValueError('The Phase 11 selection catalogue changed.')
    with selection.open(encoding='utf-8', newline='') as source:
        entries = {(row['object_id'], row['first_rgb']): row for row in csv.DictReader(source)}
    if len(entries) != np.prod(base.shape[:2]):
        raise ValueError('Expected one directive for each development RGB.')
    offset = read_json(old.OUTPUT / 'training-lock.json')['second_frame_offset']
    random_draws = np.random.default_rng(7).random((20, *base.shape[:2], 3))[..., 0]
    scores = {}
    for budget in (.25, .5):
        requests = np.asarray([[int(entries[data.objects[i]['object_id'], frame][f'request_budget_{budget}'])
                                for frame in data.objects[i]['views']] for i in data.val], dtype=bool)
        nominal = (base + np.roll(base, -offset, axis=1)) / 2.
        predicted = np.where(requests[..., None], nominal, base)
        ledger = old.OUTPUT / f'budget-{budget}.csv'
        if sha256(ledger) != filed['results'][str(budget)]['ledger_sha256']:
            raise ValueError('The Phase 11 prediction ledger changed.')
        np.testing.assert_array_equal(open_ledger(ledger, data), predicted)
        by_offset = {}
        for shift in range(-3, 4):
            second = np.roll(base, -(offset + shift), axis=1)
            values = np.where(requests[..., None], (base + second) / 2., base)
            errors = np.abs(values - actual)
            by_offset[str(shift)] = float((errors / scale).mean() * 100.)
        missing = {}
        for probability in (.10, .25):
            effects = []
            for draws in random_draws:
                available = requests & (draws >= probability)
                values = np.where(available[..., None], nominal, base)
                effects.append(float((np.abs(values - actual) / scale).mean() * 100.))
            missing[str(probability)] = {'mean_pct': float(np.mean(effects)), 'worst_pct': max(effects), 'all_pct': effects}
        mae = np.abs(predicted - actual).mean((0, 1))
        scores[str(budget)] = {'requests': int(requests.sum()), 'mean_images': float(1. + requests.mean()),
                               'mae_ml_kcal': mae.tolist(), 'shifts_pct': by_offset, 'missing': missing}
    atomic_json(OUTPUT / 'phase11-budget-stress.json', {'dataset': data.fingerprint, 'selection_sha256': sha256(selection),
                'phase6_ledger_sha256': sha256(REFERENCE), 'historical_test_evaluations': 0, 'old_policies': scores})
    print({k: (v['mean_images'], v['shifts_pct']['0'], max(v['shifts_pct'].values()),
               v['missing']['0.1']['worst_pct']) for k, v in scores.items()}, flush=True)


if __name__ == '__main__':
    run()
