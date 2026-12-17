"""Independently score the hash-locked Phase 4 and Phase 5 development ledgers."""

from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase3_verify import replay


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-phase4-verification-v1' / 'verification.json'
PHASE5_OUTPUT = ROOT / 'metafood3d-v2-phase5-verification-v1' / 'verification.json'
FOLDERS = {'shape-trust': 'locked-predictions.csv', 'geo-scale-fusion': 'locked-predictions.csv',
           'distribution': 'locked-predictions.csv', 'member': 'locked-state.csv',
           'residual': 'locked-predictions.csv', 'expert-gate': 'locked-predictions.csv',
           'supervised-features': 'locked-predictions.csv', 'geo-ratio-likelihood': 'locked-predictions.csv',
           'geo-mass-hypotheses': 'locked-predictions.csv', 'geo-spectral-volume': 'locked-predictions.csv',
           'camera-prior': 'locked-predictions.csv', 'canonical-rgb': 'locked-predictions.csv',
           'siglip': 'locked-predictions.csv', 'volume-posterior': 'locked-predictions.csv',
           'quadric': 'locked-predictions.csv'}
PHASE5 = ('unidepth', 'continuous-mass', 'container', 'label-consistency', 'canon-train', 'angular', 'alpha',
          'view-rank', 'tridepth', 'patch-repetition', 'unidepth-mass', 'radial-shape', 'aau-volume', 'fpb-yolo')


def run():
    manifest_path = Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')
    manifest = read_json(manifest_path)
    train = [x for x in manifest['objects'] if x['split'] == 'train']
    dev = [x for x in manifest['objects'] if x['split'] == 'val']
    scale = np.asarray([x['targets'] for x in train], dtype=np.float32).astype(np.float64).mean(0)
    expectation = {(row['object_id'], name): np.asarray(row['targets'], dtype=np.float32).astype(np.float64)
                   for row in dev for name in row['views']}
    if (len(train), len(dev), len(expectation)) != (456, 51, 1020):
        raise ValueError('The original single-view cohort changed.')
    baseline = ROOT / 'metafood3d-v2-seed7-depthpro-mass-energy-v1' / 'positive-gate-mass-energy.csv'
    scores = {'phase2-baseline': replay(baseline, expectation, scale)}
    excluded = []
    for folder, name in FOLDERS.items():
        directory = ROOT / f'metafood3d-v2-phase4-{folder}-v1'
        result = ledger_score(directory, name, expectation, scale)
        if result is None:
            excluded.append(folder)
        else:
            scores[folder] = result
    publish(OUTPUT, manifest, scores, excluded, scale, dev, expectation)
    for folder in PHASE5:
        directory = ROOT / f'metafood3d-v2-phase5-{folder}-v1'
        result = ledger_score(directory, 'locked-predictions.csv', expectation, scale)
        if result is None:
            excluded.append(f'phase5-{folder}')
        else:
            scores[f'phase5-{folder}'] = result
    publish(PHASE5_OUTPUT, manifest, scores, excluded, scale, dev, expectation)


def ledger_score(directory, name, expectation, scale):
    path = directory / name
    if not path.exists():
        return None
    source = read_json(directory / 'results.json')
    digest = next((source[field] for field in ('ledger_sha256', 'prediction_ledger_sha256', 'prediction_sha256', 'ledger')
                   if field in source), None)
    candidate = source.get('candidate', source.get('metrics'))
    if not candidate or digest != sha256(path) or source['test_evaluations'] != 0:
        raise ValueError(f'Invalid or unsigned development result at {directory}.')
    result = replay(path, expectation, scale)
    np.testing.assert_allclose(result['normalized_mae'], candidate['selection_score'], rtol=0., atol=1.e-12)
    return {**result, 'ledger': str(path)}


def publish(output, manifest, scores, excluded, scale, dev, expectation):
    best = min(scores, key=lambda k: scores[k]['normalized_mae'])
    summary = {'dataset': manifest['fingerprint'], 'denominators_ml_kcal': scale.tolist(),
               'development_images_per_candidate': len(expectation), 'specimens': len(dev),
               'scores': scores, 'best': best, 'best_score': scores[best]['normalized_mae'],
               'reached_threshold': scores[best]['normalized_mae'] <= .25,
               'listed_candidates_without_development_ledgers': excluded, 'historical_test_evaluations': 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, summary)
    print(f"Independently checked {len(scores)} × {len(expectation)} rows. Best {summary['best_score']:.8%} ({best}).", flush=True)


if __name__ == '__main__':
    run()
