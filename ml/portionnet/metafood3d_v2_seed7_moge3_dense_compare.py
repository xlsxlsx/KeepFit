"""Compare MoGe-2 Base with the zero-refinement MoGe-3 dense configuration."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_moge_capacity as matched
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_dense_features import OFFICIAL_REVISION, OUTPUT as DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = matched.ROOT / 'metafood3d-v2-seed7-moge3-dense-compare-v1'
ARM_NAMES = {'rgb-outline': 'rgb-outline', 'moge2-small': 'moge2-base-400',
             'moge2-base': 'moge3-dense-1225', 'moge2-base-shuffled': 'moge3-dense-1225-shuffled'}
SHIFT_NAMES = {'small-over-rgb': 'base2-over-rgb', 'base-over-rgb': 'dense3-over-rgb',
               'base-over-small': 'dense3-over-base2'}


def geometry(data, base_path, dense_path):
    base, base_stamp = matched.checked_moge(base_path, data, matched.BASE_SHA)
    dense, dense_stamp = matched.checked_moge(dense_path, data, WEIGHT_SHA256)
    if any(base_stamp[key] != dense_stamp[key] for key in
           ('input_rgb_sha256', 'features', 'moge_revision', 'utils3d_revision', 'source_sha256')):
        raise ValueError('Geometry descriptor implementation, feature order, or RGB identity differ.')
    stamp = read_json(dense_path / 'dense-extraction.json')
    extractor = Path(__file__).with_name('metafood3d_v2_moge3_dense_features.py')
    if (base_stamp['tokens'] != 400 or dense_stamp['tokens'] != 1225 or stamp['num_tokens'] != 1225
            or stamp['refine_steps'] != 0 or stamp['limit'] is not None or stamp['dense_tensors'] != 521
            or stamp['sparse_tensors_excluded'] != 86 or stamp['images_per_prediction'] != 1
            or stamp['weights_sha256'] != WEIGHT_SHA256 or stamp['weights_release'] != OFFICIAL_REVISION
            or stamp['source_sha256'] != sha256(extractor)):
        raise ValueError('Expected the original official MoGe-3 dense zero-refinement configuration.')
    return (base, dense), base_stamp, dense_stamp, stamp


def verify_common_readout(data, args, oof, forecasts):
    # Refit each arm and verify the shared RGB and Base-2 controls against the earlier run.
    prior = read_json(args.previous / 'results.json')
    history = read_json(args.previous / 'training-lock.json')
    source = Path(matched.__file__)
    if (prior['dataset'] != data.fingerprint or history['seed'] != matched.SEED
            or prior['training_lock_sha256'] != sha256(args.previous / 'training-lock.json')
            or history['source_sha256'] != sha256(source)):
        raise ValueError('The matched source and earlier controls are from a different run.')
    comparison = {}
    for current, previous in (('rgb-outline', 'rgb-outline'), ('moge2-small', 'moge2-base')):
        saved = args.previous / f'{previous}.csv'
        if sha256(saved) != prior['candidates'][previous]['ledger_sha256']:
            raise ValueError(f'The prior {previous} ledger changed.')
        dev = open_ledger(saved, data)
        drift = np.max(np.abs(forecasts[current] - dev), axis=(0, 1))
        training_score = metrics(data, oof[current], data.train)['selection_score']
        if not np.allclose(forecasts[current], dev, atol=.002, rtol=1.e-6) or abs(
                training_score - history['oof'][previous]['selection_score']) > 2.e-7:
            raise ValueError(f'The refitted {previous} control differs from the original run.')
        comparison[ARM_NAMES[current]] = {'previous_ledger_sha256': sha256(saved),
                                           'maximum_development_drift_ml_kcal': drift.tolist(),
                                           'matched_train_oof_score': training_score}
    return comparison


def run(args):
    data = Development.load(matched.PREPARED)
    caches, base_stamp, dense_stamp, options = geometry(data, args.base2, args.dense3)
    features, outline, dino_hash = matched.rgb_inputs(data)
    points, points_hash = matched.train_geometry(data, caches)
    observed = {'moge2-base-400': points['small'], 'moge3-dense-1225': points['base']}
    targets = np.zeros((len(data.objects), 2), dtype=np.float64)
    targets[data.train] = np.log1p(data.targets[data.train])
    args.output.mkdir(parents=True, exist_ok=False)
    oof = {arm: np.full((len(data.train), VIEWS, 2), np.nan) for arm in matched.ARMS}
    folds = []
    for fit, held in data.folds(matched.SEED):
        predictions = matched.forecast(data, features, outline, caches, fit, held, targets)
        for arm, rows in predictions.items():
            oof[arm][np.searchsorted(data.train, held)] = rows
        folds.append({'fit_objects': fit.tolist(), 'held_objects': held.tolist()})
        print(f'Training fold {len(folds)}/5 complete.', flush=True)
    choices, strengths = matched.choose(data, oof)
    for arm, values in oof.items():
        save_predictions(args.output / f'{ARM_NAMES[arm]}-oof.csv', data, values, data.train)
    lock = {'seed': matched.SEED, 'dataset': data.fingerprint, 'train_objects': len(data.train),
            'development_objects': len(data.val), 'images_per_prediction': 1, 'test_evaluations': 0,
            'folds': folds, 'ridge_penalty': matched.PENALTY, 'geometry_kernel_weight': matched.GEO_WEIGHT,
            'source_sha256': sha256(Path(__file__)), 'common_readout_sha256': sha256(Path(matched.__file__)),
            'reference_sha256': sha256(args.reference), 'moge2_base': base_stamp, 'moge3_dense': dense_stamp,
            'moge3_dense_extraction': options, 'matched_dino_sha256': dino_hash,
            'shared_rgb_outline_sha256': sha256(matched.FOREGROUND), 'training_point_clouds_sha256': points_hash,
            'training_geometry_diagnostics': observed, 'strength_grid': matched.STRENGTHS.tolist(),
            'oof_mae_by_strength': {SHIFT_NAMES[k]: v for k, v in choices.items()},
            'oof_locked_strengths': {SHIFT_NAMES[k]: v.tolist() for k, v in strengths.items()},
            'oof': {ARM_NAMES[arm]: metrics(data, values, data.train) for arm, values in oof.items()}}
    atomic_json(args.output / 'training-lock.json', lock)

    incumbent = open_ledger(args.reference, data)
    forecasts = matched.forecast(data, features, outline, caches, data.train, data.val, targets)
    common_readouts = verify_common_readout(data, args, oof, forecasts)
    estimates = {'incumbent': incumbent, **{ARM_NAMES[k]: v for k, v in forecasts.items()}}
    for name, (before, after) in matched.SHIFTS.items():
        estimates[SHIFT_NAMES[name]] = matched.transfer(incumbent, forecasts[before], forecasts[after], strengths[name])
    outcomes = {}
    for name, values in estimates.items():
        path = args.output / f'{name}.csv'
        save_predictions(path, data, values, data.val)
        info = metrics(data, values, data.val)
        outcomes[name] = {'metrics': info, 'ledger_sha256': sha256(path),
                          'paired_vs_incumbent': paired(data, incumbent, values)}
        print(f'{name}: {info["selection_score"]:.6%}', flush=True)
    final = {'seed': matched.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
             'training_lock_sha256': sha256(args.output / 'training-lock.json'),
             'reference_ledger_sha256': sha256(args.reference), 'common_control_replay': common_readouts,
             'candidates': outcomes, 'dense3_vs_base2': paired(data, forecasts['moge2-small'], forecasts['moge2-base'])}
    atomic_json(args.output / 'results.json', final)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base2', type=Path, default=matched.BASE)
    parser.add_argument('--dense3', type=Path, default=DENSE)
    parser.add_argument('--previous', type=Path, default=matched.OUTPUT)
    parser.add_argument('--reference', type=Path, default=matched.ANCHOR)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
