"""Compare official zero- and three-step MoGe-3 via a training-locked readout."""

from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_moge_capacity as matched
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_dense_features import OUTPUT as DENSE, WEIGHT_SHA256
from .metafood3d_v2_moge3_sparse_features import OUTPUT as SPARSE, FLEX_REV, SOURCE_REV, UTILS_REV
from .metafood3d_v2_seed7_moge3_resolution import LOW_STUDY, REFERENCE, forecasts
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-seed7-moge3-sparse-compare-v1'
CONTROL = ROOT / 'metafood3d-v2-moge3-sparse-zero-control-v1'
NAMES = {'tokens-1225': 'dense', 'tokens-2401': 'refined', 'resolution-mean': 'dense-refined-mean'}


def predict(data, vision, outline, geometry, fit, query, target):
    values = forecasts(data, vision, outline, geometry, fit, query, target)
    return {NAMES[name]: value for name, value in values.items()}


def run():
    data = Development.load(matched.PREPARED)
    dense, dense_stamp = matched.checked_moge(DENSE, data, WEIGHT_SHA256)
    refined, refined_stamp = matched.checked_moge(SPARSE, data, WEIGHT_SHA256)
    execution = read_json(SPARSE / 'sparse-extraction.json')
    zero = read_json(CONTROL / 'pilot.json')
    if (execution['steps'] != 3 or zero['steps'] != 0 or execution['num_tokens'] != 1225
            or execution['source_revision'] != SOURCE_REV or execution['flexgemm_revision'] != FLEX_REV
            or execution['utils_revision'] != UTILS_REV or execution['triton'] != '3.7.1'
            or zero['archive_sha256'] != sha256(CONTROL / 'pilot.npz')
            or any(dense_stamp[k] != refined_stamp[k] for k in ('input_rgb_sha256', 'features', 'source_sha256', 'tokens'))):
        raise ValueError('MoGe-3 sparse and dense controls use different weights, RGB rows, or readout conditions.')
    with np.load(CONTROL / 'pilot.npz', allow_pickle=False) as probe:
        if np.any(~np.isin(probe['train_ids'], data.train)):
            raise ValueError('Official zero-step control must use training RGB only.')
        delta = np.abs(probe['sparse'] - probe['dense'])
        zero_control = {'rows': int(np.prod(delta.shape[:2])), 'max_absolute_drift': delta.max((0, 1)).tolist(),
                        'mean_absolute_drift': delta.mean((0, 1)).tolist(), 'control_archive_sha256': zero['archive_sha256']}
    anchor = read_json(REFERENCE.parent / 'results.json')
    if anchor['ledger_sha256'] != sha256(REFERENCE):
        raise ValueError('The current shape-conditioned reference ledger changed.')
    vision, outline, dino = matched.rgb_inputs(data)
    geometry = (dense, refined, .5 * (dense + refined))
    target = np.zeros((len(data.objects), 2), dtype=np.float64)
    target[data.train] = np.log1p(data.targets[data.train])
    held = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in NAMES.values()}
    folds = []
    for fit, query in data.folds(matched.SEED):
        values = predict(data, vision, outline, geometry, fit, query, target)
        index = np.searchsorted(data.train, query)
        for name in held:
            held[name][index] = values[name]
        folds.append({'fit': fit.tolist(), 'held': query.tolist()})
        print(f'Sparse refinement training fold {len(folds)}/5 complete.', flush=True)
    base = held['dense']
    grid = matched.STRENGTHS
    choices = {}
    for name in ('refined', 'dense-refined-mean'):
        ideal = data.targets[data.train, None]
        errors = np.array([np.abs(matched.transfer(base, base, held[name], weight) - ideal).mean((0, 1)) for weight in grid])
        choices[name] = {'mae_by_weight': errors.tolist(), 'locked_weights': grid[errors.argmin(0)].tolist()}
    info = {'seed': matched.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'source_sha256_readout': sha256(Path(matched.__file__)),
            'reference_sha256': sha256(REFERENCE), 'geometry_sources': [dense_stamp, refined_stamp],
            'sparse_runtime': execution, 'zero_step_control': zero_control, 'dino_sha256': dino, 'folds': folds,
            'grid': grid.tolist(), 'training_choices': choices,
            'oof_scores': {name: metrics(data, value, data.train) for name, value in held.items()}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, info)
    dev = predict(data, vision, outline, geometry, data.train, data.val, target)
    old = LOW_STUDY / 'moge3-dense-1225.csv'
    if not np.allclose(dev['dense'], open_ledger(old, data), atol=.002, rtol=1.e-6):
        raise ValueError('Dense control could not replay the original matched readout.')
    incumbent = open_ledger(REFERENCE, data)
    candidates = {}
    for name, guess in dev.items():
        value = guess if name == 'dense' else matched.transfer(incumbent, dev['dense'], guess, np.asarray(choices[name]['locked_weights']))
        ledger = OUTPUT / f'{name}.csv'
        save_predictions(ledger, data, value, data.val)
        score = metrics(data, value, data.val)
        candidates[name] = {'metrics': score, 'ledger_sha256': sha256(ledger), 'paired_vs_reference': paired(data, incumbent, value)}
        print(f'{name}: {score["selection_score"]:.6%}', flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'seed': matched.SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'training_lock_sha256': sha256(lock), 'candidates': candidates,
                'reference': metrics(data, incumbent, data.val)})


if __name__ == '__main__':
    run()
