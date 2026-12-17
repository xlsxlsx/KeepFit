"""Compare the same MoGe-3 checkpoint at two single-RGB token resolutions."""

from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_moge_capacity as matched
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_dense_features import OUTPUT as SMALL, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


ROOT = Path('research/portionnet')
WIDE = ROOT / 'metafood3d-v2-moge3-dense-2401-v1'
LOW_STUDY = ROOT / 'metafood3d-v2-seed7-moge3-dense-compare-v1'
REFERENCE = ROOT / 'metafood3d-v2-seed7-area-shape-slopes-v1/shape-conditioned.csv'
OUTPUT = ROOT / 'metafood3d-v2-seed7-moge3-resolution-v1'
VARIANTS = ('tokens-2401', 'resolution-mean')
LOW, HIGH = 'moge2-small', 'moge2-base'


def geo_cache(data, directory, tokens):
    features, info = matched.checked_moge(directory, data, WEIGHT_SHA256)
    wrapper = read_json(directory / 'dense-extraction.json')
    if (info['tokens'] != tokens or wrapper['num_tokens'] != tokens or wrapper['refine_steps'] != 0
            or wrapper['limit'] is not None or wrapper['weights_sha256'] != WEIGHT_SHA256):
        raise ValueError('Expected the same full official dense model at the declared resolutions.')
    return features, {'features': info, 'execution': wrapper}


def forecasts(data, vision, outline, geometry, fit, query, target):
    reference, higher, pooled = geometry
    high = matched.forecast(data, vision, outline, (reference, higher), fit, query, target)
    ensemble = matched.forecast(data, vision, outline, (reference, pooled), fit, query, target)
    return {'tokens-1225': high[LOW], VARIANTS[0]: high[HIGH], VARIANTS[1]: ensemble[HIGH]}


def run():
    data = Development.load(matched.PREPARED)
    low, lower = geo_cache(data, SMALL, 1225)
    high, higher = geo_cache(data, WIDE, 2401)
    fields = ('features', 'input_rgb_sha256', 'weight_sha256', 'source_sha256', 'moge_revision', 'utils3d_revision')
    if any(lower['features'][field] != higher['features'][field] for field in fields):
        raise ValueError('Resolution variants differ in measurement implementation, weights, or RGB inputs.')
    vision, outline, dino_digest = matched.rgb_inputs(data)
    frozen = read_json(LOW_STUDY / 'results.json')
    current = read_json(REFERENCE.parent / 'results.json')
    if (current['ledger_sha256'] != sha256(REFERENCE)
            or current['training_lock_sha256'] != sha256(REFERENCE.parent / 'training-lock.json')):
        raise ValueError('Frozen learned shape reference changed.')
    target = np.zeros((len(data.objects), 2), dtype=np.float64)
    target[data.train] = np.log1p(data.targets[data.train])
    geometry = (low, high, .5 * (low + high))
    oof = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ('tokens-1225', *VARIANTS)}
    proof = []
    for fit, held in data.folds(matched.SEED):
        pieces = forecasts(data, vision, outline, geometry, fit, held, target)
        rows = np.searchsorted(data.train, held)
        for name, results in pieces.items():
            oof[name][rows] = results
        proof.append({'fit_objects': fit.tolist(), 'held_objects': held.tolist()})
        print(f'Token resolution training fold {len(proof)}/5 complete.', flush=True)
    training_baseline = oof['tokens-1225']
    grid = matched.STRENGTHS
    train_truth = data.targets[data.train, None]
    choices = {}
    for name in VARIANTS:
        errors = np.stack([np.abs(matched.transfer(training_baseline, training_baseline, oof[name], s) - train_truth).mean((0, 1))
                           for s in grid])
        choices[name] = {'mae_by_strength': errors.tolist(), 'locked_weights': grid[errors.argmin(0)].tolist()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = {'seed': matched.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'shared_ridge_source_sha256': sha256(Path(matched.__file__)),
            'reference_sha256': sha256(REFERENCE), 'dino_sha256': dino_digest, 'geometry_sources': [lower, higher],
            'folds': proof, 'grid': grid.tolist(), 'training_fold_choices': choices,
            'training_fold_scores': {name: metrics(data, pred, data.train) for name, pred in oof.items()}}
    atomic_json(OUTPUT / 'training-lock.json', lock)
    baseline = open_ledger(REFERENCE, data)
    estimates = forecasts(data, vision, outline, geometry, data.train, data.val, target)
    prior = LOW_STUDY / 'moge3-dense-1225.csv'
    if (sha256(prior) != frozen['candidates']['moge3-dense-1225']['ledger_sha256']
            or not np.allclose(estimates['tokens-1225'], open_ledger(prior, data), atol=.002, rtol=1.e-6)):
        raise ValueError('Matched 1225-token regression does not replay.')
    outcomes = {}
    for name, prediction in estimates.items():
        adjusted = (prediction if name == 'tokens-1225' else
                    matched.transfer(baseline, estimates['tokens-1225'], prediction, np.asarray(choices[name]['locked_weights'])))
        ledger = OUTPUT / f'{name}.csv'
        save_predictions(ledger, data, adjusted, data.val)
        score = metrics(data, adjusted, data.val)
        outcomes[name] = {'metrics': score, 'ledger_sha256': sha256(ledger), 'paired_vs_reference': paired(data, baseline, adjusted)}
        print(f'{name}: {score["selection_score"]:.6%}', flush=True)
    atomic_json(OUTPUT / 'results.json', {'seed': matched.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1,
                'test_evaluations': 0, 'reference_sha256': sha256(REFERENCE), 'candidates': outcomes,
                'training_lock_sha256': sha256(OUTPUT / 'training-lock.json')})


if __name__ == '__main__':
    run()
