"""Replay the Phase 6 single-image ledgers against the fixed development manifest."""

import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase3_verify import replay


ROOT = Path('research/portionnet')
MANIFEST = Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')
PHASE5 = ROOT / 'metafood3d-v2-phase5-verification-v1' / 'verification.json'
ANCHOR = ROOT / 'metafood3d-v2-phase5-unidepth-v1' / 'locked-predictions.csv'
OUTPUT = ROOT / 'metafood3d-v2-phase6-verification-v1' / 'verification.json'
MODELS = {'local-calibration': 'candidate', 'simplify': 'student', 'simplify-agreement': 'candidate',
          'tail-transport': 'candidate', 'tail-guard': 'candidate',
          'view-calibration': 'candidate', 'view-pose': 'candidate'}
TAIL_VARIANTS = ('volume-only', 'gated')


def review_points(path, expected, baseline):
    def estimates(file):
        result = {}
        with file.open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['object_id'], row['rgb_member']
                if key in result or key not in expected:
                    raise ValueError(f'Bad review row identity {key!r}.')
                result[key] = float(row['volume_ml']), float(row['energy_kcal'])
        if result.keys() != expected.keys():
            raise ValueError('Review misses an original RGB image.')
        return result

    if estimates(path) != estimates(baseline):
        raise ValueError('The review policy changed a numeric point estimate.')


def score_ledger(ledger, record, metrics, expected, scale, anchor):
    score = replay(ledger, expected, scale)
    if score['sha256'] != record['ledger_sha256']:
        raise ValueError(f'Invalid signed development ledger at {ledger}.')
    np.testing.assert_allclose(score['normalized_mae'], metrics['selection_score'], rtol=0., atol=1e-12)
    return {**score, 'change_percentage_points': 100 * (score['normalized_mae'] - anchor['normalized_mae'])}


def run():
    manifest = read_json(MANIFEST)
    train = [row for row in manifest['objects'] if row['split'] == 'train']
    dev = [row for row in manifest['objects'] if row['split'] == 'val']
    scale = np.array([row['targets'] for row in train], dtype=np.float32).astype(float).mean(0)
    expected = {(row['object_id'], view): np.array(row['targets'], dtype=np.float32).astype(float)
                for row in dev for view in row['views']}
    if (len(train), len(dev), len(expected)) != (456, 51, 1020):
        raise ValueError('The fixed train and development cohort changed.')
    prior = read_json(PHASE5)
    anchor = replay(ANCHOR, expected, scale)
    if (prior['dataset'] != manifest['fingerprint'] or prior['scores']['phase5-unidepth']['sha256'] != anchor['sha256']):
        raise ValueError('The incumbent ledger changed.')
    scores = {'phase5-unidepth': anchor}
    locked_without_dev = []
    for name, metric_key in MODELS.items():
        folder = ROOT / f'metafood3d-v2-phase6-{name}-v1'
        ledger = folder / 'locked-predictions.csv'
        if not ledger.exists():
            if (folder / 'training-lock.json').exists():
                locked_without_dev.append(name)
            continue
        record = read_json(folder / 'results.json')
        if record['test_evaluations'] != 0:
            raise ValueError(f'The historical cohort was accessed for {name}.')
        scores[name] = score_ledger(ledger, record, record[metric_key], expected, scale, anchor)

    tail_dir = ROOT / 'metafood3d-v2-phase6-tail-portion-gate-v1'
    tail = read_json(tail_dir / 'results.json')
    if tail['test_evaluations'] != 0:
        raise ValueError('The tail experiment used the historical cohort.')
    for name in TAIL_VARIANTS:
        record = tail['variants'][name]
        ledger = tail_dir / f'{name}-predictions.csv'
        scores[f'tail-{name}'] = score_ledger(ledger, record, record['metrics'], expected, scale, anchor)

    review_dir = ROOT / 'metafood3d-v2-phase6-review-v1'
    review_file = review_dir / 'review-ledger.csv'
    review_record = read_json(review_dir / 'results.json')
    if review_record['ledger_sha256'] != sha256(review_file) or review_record['test_evaluations'] != 0:
        raise ValueError('Invalid signed review ledger.')
    review_points(review_file, expected, ANCHOR)
    result = {'dataset': manifest['fingerprint'], 'train_objects': len(train), 'development_objects': len(dev),
              'development_images': len(expected), 'normalization_ml_kcal': scale.tolist(), 'scores': scores,
              'lowest_observed_development': min(scores, key=lambda key: scores[key]['normalized_mae']),
              'training_locks_without_development_ledgers': locked_without_dev,
              'review_point_predictions_identical': True, 'historical_test_evaluations': 0}
    atomic_json(OUTPUT, result)
    print(f'Checked {len(scores)} full development prediction ledgers and one review ledger.')


if __name__ == '__main__':
    run()
