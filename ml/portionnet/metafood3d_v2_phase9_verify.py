"""Replay the trained Phase 9 models and their fixed-cohort strong-reference transfers."""

from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase3_verify import replay


ROOT = Path('research/portionnet')
MANIFEST = Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')
OUTPUT = ROOT / 'metafood3d-v2-phase9-verification-v1' / 'verification.json'
PHASE6 = ROOT / 'metafood3d-v2-phase6-tail-portion-gate-v1'
TRANSFERS = {'reference': 'score', 'physical-transfer': 'metrics'}


def sign(directory, result):
    if result['test_evaluations'] != 0 or result['training_lock_sha256'] != sha256(directory / 'training-lock.json'):
        raise ValueError(f'Invalid frozen comparison at {directory}.')


def checked_ledger(path, expected, scale, result, metrics):
    check = replay(path, expected, scale)
    if result['ledger_sha256'] != check['sha256']:
        raise ValueError(f'Changed development ledger at {path}.')
    np.testing.assert_allclose(check['normalized_mae'], metrics['selection_score'], atol=1.e-12, rtol=0.)
    return check


def run():
    data = read_json(MANIFEST)
    train = [x for x in data['objects'] if x['split'] == 'train']
    val = [x for x in data['objects'] if x['split'] == 'val']
    scale = np.asarray([x['targets'] for x in train], dtype=np.float32).astype(np.float64).mean(0)
    expected = {(x['object_id'], view): np.asarray(x['targets'], dtype=np.float32).astype(np.float64)
                for x in val for view in x['views']}
    if (len(train), len(val), len(expected)) != (456, 51, 1020):
        raise ValueError('The established test cohorts have changed.')

    results = {'phase6-volume-only': replay(PHASE6 / 'volume-only-predictions.csv', expected, scale)}
    published = read_json(PHASE6 / 'results.json')['variants']['volume-only']
    if published['ledger_sha256'] != results['phase6-volume-only']['sha256']:
        raise ValueError('The frozen reference was altered.')
    for name, column in TRANSFERS.items():
        folder = ROOT / f'metafood3d-v2-phase9-{name}-v1'
        data_result = read_json(folder / 'results.json')
        sign(folder, data_result)
        for arm, result in data_result['results'].items():
            check = checked_ledger(folder / f'{arm}.csv', expected, scale, result, result[column])
            results[f'{name}/{arm}'] = check
    volume_only = ROOT / 'metafood3d-v2-phase9-volume-only-v1'
    result = read_json(volume_only / 'results.json')
    check = checked_ledger(volume_only / 'locked-predictions.csv', expected, scale, result, result['candidate'])
    if result['test_evaluations'] != 0 or check['energy_mae_kcal'] != results['phase6-volume-only']['energy_mae_kcal']:
        raise ValueError('The exploratory volume-only result must retain the original heat score.')
    results['physical-transfer/volume-only-exploratory'] = check
    physical = ROOT / 'metafood3d-v2-phase9-physical-contrast-v1'
    data_result = read_json(physical / 'results.json')
    sign(physical, data_result)
    training = read_json(physical / 'training-lock.json')
    if (training['full_models_sha256'] != sha256(physical / 'full-original-model-states.pt')
            or training['training_oof_sha256'] != sha256(physical / 'training-oof.npz')):
        raise ValueError('Physical ratio model checkpoints or fold predictions changed.')
    for arm, result in data_result['variants'].items():
        check = checked_ledger(physical / f'{arm}-predictions.csv', expected, scale, result, result['ordinary_development'])
        results[f'physical-contrast/{arm}'] = check

    resize = ROOT / 'metafood3d-v2-phase9-resize-pairs-v1'
    data_result = read_json(resize / 'results.json')
    sign(resize, data_result)
    if data_result['archive_sha256'] != sha256(resize / 'development-predictions.npz'):
        raise ValueError('The learned digital-resize prediction archive changed.')
    for file, digest in data_result['ledger_sha256'].items():
        check = replay(resize / file, expected, scale)
        if check['sha256'] != digest:
            raise ValueError(f'Changed learned-resize ledger: {file}.')
        results[f'resize/{Path(file).stem}'] = check
    for folder_name in ('resize-size', 'resize-frontier'):
        directory = ROOT / f'metafood3d-v2-phase9-{folder_name}-v1'
        result = read_json(directory / 'results.json')
        sign(directory, result)
        if result['archive_sha256'] != sha256(directory / 'development-predictions.npz'):
            raise ValueError(f'Changed {folder_name} archive.')

    occlusion = ROOT / 'metafood3d-v2-phase9-occlusion-consistency-v1'
    verified_occlusion = read_json(occlusion / 'verification.json')
    result = read_json(occlusion / 'results.json')
    if result['test_evaluations'] != 0 or result['ledger_sha256'] != sha256(occlusion / 'paired-predictions.csv'):
        raise ValueError('The learned half-occlusion predictions changed.')
    atomic_json(OUTPUT, {'images_per_condition': len(expected), 'development_objects': len(val),
                         'original_training_objects': len(train), 'normalizers_ml_kcal': scale.tolist(),
                         'historical_test_evaluations': 0, 'dataset': data['fingerprint'],
                         'fixed_image_ledgers': results, 'occlusion_verification': verified_occlusion})
    print(f'Independently replayed {len(results)} ledgers, each with {len(expected)} matched RGBs.')


if __name__ == '__main__':
    run()
