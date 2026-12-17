"""Independently verify Phase 7 depth ledgers and inspect foods of at least one liter."""

import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase7_depth_consensus as direct
from . import metafood3d_v2_phase7_depth_relative as relative
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase3_verify import replay
from .metafood3d_v2_phase6_verify import MANIFEST, score_ledger


def predictions(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return {(row['object_id'], row['rgb_member']): (float(row['volume_ml']), float(row['energy_kcal']))
                for row in csv.DictReader(stream)}


def liter_metrics(label, expected, baseline):
    kept = [key for key, truth in expected.items() if truth[0] >= 1000.]
    values = np.array([label[key][0] - expected[key][0] for key in kept])
    return {'objects': sorted({key[0] for key in kept}), 'images': len(kept),
            'volume_mae_ml': float(np.abs(values).mean()), 'bias_ml': float(values.mean()),
            'changed_vs_phase6': sum(label[key][0] != baseline[key][0] for key in kept)}


def run():
    manifest = read_json(MANIFEST)
    train = [row for row in manifest['objects'] if row['split'] == 'train']
    dev = [row for row in manifest['objects'] if row['split'] == 'val']
    scale = np.asarray([row['targets'] for row in train], dtype=np.float32).astype(np.float64).mean(0)
    expected = {(row['object_id'], v): np.asarray(row['targets'], dtype=np.float32).astype(np.float64)
                for row in dev for v in row['views']}
    if (len(train), len(dev), len(expected)) != (456, 51, 1020):
        raise ValueError('The fixed evaluation cohort changed.')
    phase5, phase6 = (predictions(path) for path in (direct.reference.ANCHOR, direct.INCUMBENT))
    anchor = replay(direct.INCUMBENT, expected, scale)
    large = {'phase5': liter_metrics(phase5, expected, phase6), 'phase6': liter_metrics(phase6, expected, phase6)}
    output = {}
    for panel in (direct, relative):
        lock = panel.OUTPUT / 'training-lock.json'
        recorded = read_json(panel.OUTPUT / 'results.json')
        if recorded['test_evaluations'] != 0 or recorded['training_lock_sha256'] != sha256(lock):
            raise ValueError(f'Invalid experiment receipt: {panel.OUTPUT}.')
        signed = read_json(lock)
        oof_hash = signed.get('training_oof_sha256', signed.get('oof_sha256'))
        if signed['dataset'] != manifest['fingerprint'] or signed['development_evaluations'] != 0 or oof_hash != sha256(panel.OUTPUT / 'training-oof.npz'):
            raise ValueError(f'Invalid training evidence: {panel.OUTPUT}.')
        for name, report in recorded['results'].items():
            path = panel.OUTPUT / f'{name}-predictions.csv'
            numbers = predictions(path)
            score = score_ledger(path, report, report['metrics'], expected, scale, anchor)
            if any(numbers[key][1] != phase5[key][1] or numbers[key][1] != phase6[key][1] for key in expected):
                raise ValueError(f'A heat prediction changed at {path}.')
            key = ('absolute' if panel == direct else 'relative') + '-' + name
            output[key] = score
            large[key] = liter_metrics(numbers, expected, phase6)
    result_path = Path('research/portionnet/metafood3d-v2-phase7-depth-verification-v1/results.json')
    atomic_json(result_path, {'development_images': len(expected), 'development_objects': len(dev), 'phase6': anchor,
                              'candidates': output, 'at_least_1000_ml': large, 'heat_exact_match': True,
                              'test_evaluations': 0})
    print(f'Independently verified {len(output)} × {len(expected)} development rows and all heat values.', flush=True)


if __name__ == '__main__':
    run()
