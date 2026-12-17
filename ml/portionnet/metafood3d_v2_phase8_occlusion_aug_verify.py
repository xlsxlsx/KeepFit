"""Replay augmented and unaugmented single-image estimates on each original view."""

import csv

import numpy as np

from . import metafood3d_v2_phase8_occlusion_aug as aug
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, VIEWS


def run():
    data = Development.load(aug.cut.uni.common.PREPARED)
    input_file = aug.OUTPUT / 'paired-predictions.csv'
    result = read_json(aug.OUTPUT / 'results.json')
    lock_path = aug.OUTPUT / 'training-lock.json'
    lock = read_json(lock_path)
    frames = {(data.objects[i]['object_id'], view): (row, col)
              for row, i in enumerate(data.val) for col, view in enumerate(data.objects[i]['views'])}
    if (result['ledger_sha256'] != sha256(input_file) or result['train_lock_sha256'] != sha256(lock_path)
            or lock['source_sha256'] != sha256(aug.__file__) or lock['training_oof_sha256'] != sha256(aug.OUTPUT / 'training-oof.npz')
            or lock['dataset'] != data.fingerprint or result['test_evaluations'] != 0 or lock['development_evaluations'] != 0
            or (len(data.train), len(data.val), len(frames)) != (456, 51, 1020)):
        raise ValueError('The augmented experiment does not match its signed inputs.')
    folds = [np.searchsorted(data.train, obj).tolist() for _, obj in data.folds(7)]
    if lock['fold_held_indices'] != folds:
        raise ValueError('Fold-object identities do not match the locked protocol.')
    truth = data.targets[data.val, None].astype(np.float64)
    cases = ('original-fit', 'half-aug-fit')
    values = {name: np.full((3, len(data.val), VIEWS, 2), np.nan) for name in cases}
    with input_file.open(encoding='utf-8', newline='') as stream:
        for record in csv.DictReader(stream):
            pair = record['object_id'], record['rgb_member']
            i, j = frames[pair]
            c = aug.CONDITIONS.index(record['condition'])
            v = values[record['regression']][c, i, j]
            if np.isfinite(v).any():
                raise ValueError(f'Duplicated inference for {pair}.')
            np.testing.assert_array_equal([float(record['truth_ml']), float(record['truth_kcal'])], truth[i, 0])
            v[:] = np.array([float(record['volume_ml']), float(record['energy_kcal'])])
    if not all(np.isfinite(v).all() and (v >= 0.).all() for v in values.values()):
        raise ValueError('Invalid or incomplete predictions.')
    reference_source = aug.cut.OUTPUT / 'paired-cut-predictions.csv'
    raw_details = read_json(aug.cut.OUTPUT / 'results.json')
    if sha256(reference_source) != raw_details['ledger_sha256']:
        raise ValueError('The original-only benchmark ledger changed.')
    seen = set()
    with reference_source.open(encoding='utf-8', newline='') as stream:
        for record in csv.DictReader(stream):
            if record['model'] != 'rgb-outline-depth' or record['condition'] not in aug.CONDITIONS:
                continue
            i, j = frames[record['object_id'], record['rgb_member']]
            c = aug.CONDITIONS.index(record['condition'])
            seen.add((c, i, j))
            np.testing.assert_allclose(values['original-fit'][c, i, j], [float(record['volume_ml']), float(record['energy_kcal'])], atol=1e-9, rtol=0.)
    if len(seen) != 3 * len(frames):
        raise ValueError('The original-only model does not cover all matched inputs.')
    normalizer = data.targets[data.train].astype(np.float64).mean(0)
    verified = {}
    for name, source in zip(cases, ('original_fit', 'augmented_fit'), strict=True):
        p = values[name]
        error = np.abs(p - truth[None])
        mae = error.mean((1, 2))
        score = (mae / normalizer).mean(1) * 100
        np.testing.assert_allclose(mae, result[source]['mae_ml_kcal'], atol=1e-9, rtol=0.)
        np.testing.assert_allclose(score, result[source]['composite_pct'], atol=1e-9, rtol=0.)
        alternative_mae = np.abs(p[1:] - .5 * truth).mean((1, 2))
        verified[name] = {'same_object_mae_ml_kcal': mae.tolist(), 'score_pct': score.tolist(),
                          'hypothetical_equal_physical_half_mae_ml_kcal': alternative_mae.tolist()}
    atomic_json(aug.OUTPUT / 'verification.json', {'predictions_verified': len(frames) * 3 * len(cases),
                'original_retained_rows': len(frames), 'disjoint_training_endpoints': True, 'original_fit_exact_matched_rows': len(seen),
                'dataset': data.fingerprint, 'test_evaluations': 0, 'recorded': verified})
    print(f'Independently verified {len(frames) * 3 * len(cases)} augmented and original model inputs.', flush=True)


if __name__ == '__main__':
    run()
