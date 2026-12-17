"""Fit bounded, train-OOF calibration of quantities using single-image geometry."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25 import GATE, PROFILES
from .metafood3d_v2_break25_crossfit import MOGE, OUTPUT as CROSSFIT
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-calibrate-v1')
REFERENCE = Path('research/portionnet/metafood3d-v2-break25-dino-tune-v1/geometry-moge-seed7/mirror_mean-predictions.csv')


def inputs(data, source):
    check = read_json(source / 'results.json')
    with np.load(source / 'training-oof.npz', allow_pickle=False) as pack:
        if not np.array_equal(pack['ids'], data.train):
            raise ValueError('The original training object order changed.')
        oof = pack['predicted']
    val = []
    for fold in range(1, 6):
        folder = source / f'fold-{fold}'
        p = folder / 'predictions.npz'
        protocol = read_json(folder / 'complete.json')
        if protocol['predictions_sha256'] != sha256(p) or protocol['configuration']['dataset'] != data.fingerprint:
            raise ValueError('An input fold prediction does not match its provenance.')
        with np.load(p, allow_pickle=False) as pack:
            val.append(pack['development'])
    return oof, np.mean(val, axis=0), check['train_only_calibration']


def features(a, silhouettes, moge):
    outputs = np.log(a.clip(.01, None))
    center = outputs.mean(2)
    spread = outputs.std(2)
    alternate = outputs[:, :, 2, :] - outputs[:, :, 0, :]
    shape = np.concatenate((silhouettes[..., :9], silhouettes[..., 28:33],
                            moge[..., (0, 1, 6, 9, 11, 15, 16, 17, 18, 19, 20, 21)]), -1)
    return {'quantities': np.concatenate((center, spread, alternate), -1),
            'quantities_geometry': np.concatenate((center, spread, alternate, shape), -1)}


def fit(x, base, target, penalty):
    width = x.shape[-1]
    mean = x.reshape(-1, width).mean(0)
    dev = x.reshape(-1, width).std(0).clip(.001)
    normalized = ((x.reshape(-1, width) - mean) / dev).clip(-6, 6)
    design = np.column_stack((np.ones(len(normalized)), normalized))
    p = base.ravel().clip(1.)
    error = (np.broadcast_to(target[:, None], base.shape).ravel() - p)
    effective = design * p[:, None]
    regularizer = np.eye(effective.shape[1]) * penalty * len(p)
    regularizer[0, 0] *= .1
    coef = np.zeros(effective.shape[1])
    huber = .07 * max(target.mean(), 1.)
    for _ in range(25):
        w = 1 / np.maximum(np.abs(error - effective @ coef), huber)
        lhs = effective.T @ (effective * w[:, None]) + regularizer
        rhs = effective.T @ (error * w)
        step = np.linalg.solve(lhs, rhs)
        if np.linalg.norm(step - coef) < 1e-6:
            break
        coef = step
    return mean, dev, coef


def adjust(x, base, parameters):
    mean, spread, coef = parameters
    normalized = ((x - mean) / spread).clip(-6, 6)
    corrected = (coef[0] + normalized @ coef[1:]).clip(-.35, .35)
    return base.clip(1.) * (1 + corrected)


def run(args):
    data = Development.load(PREPARED)
    oof, val, recipe = inputs(data, args.input)
    moge = np.load(MOGE, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
    geometry = np.concatenate((foreground_cache(data, OLD), np.load(PROFILES, allow_pickle=False)), -1)
    fit_features = features(oof, geometry[data.train], moge[data.train])
    dev_features = features(val, geometry[data.val], moge[data.val])
    args.output.mkdir(parents=True, exist_ok=True)
    normalize = data.targets[data.train].astype(np.float64).mean(0)
    truth = data.targets[data.train]
    train_position = {i: row for row, i in enumerate(data.train)}
    folds = [(np.asarray([train_position[i] for i in train]), np.asarray([train_position[i] for i in held]))
             for train, held in data.folds(7)]
    incumbent = open_ledger(REFERENCE, data)
    historical = reference_predictions(data, 'previous_plus_mesh_delta')
    calibrated = []
    base_values = []
    settings = {}
    for j, quantity in enumerate(('volume', 'energy')):
        p = recipe[quantity]
        head_weights = np.asarray(p['head_weights'])
        base = (oof[..., j] @ head_weights) * p['scale']
        valid_base = (val[..., j] @ head_weights) * p['scale']
        candidate = [(np.abs(base - truth[:, j, None]).mean(), 'identity', 0.)]
        for variant, grid in fit_features.items():
            for penalty in (.2, 1., 5., 20., 80.):
                samples = np.empty_like(base)
                for train, held in folds:
                    parameters = fit(grid[train], base[train], truth[train, j], penalty)
                    samples[held] = adjust(grid[held], base[held], parameters)
                candidate.append((float(np.abs(samples - truth[:, j, None]).mean()), variant, penalty))
        score, method, penalty = min(candidate)
        best = valid_base
        record = {'train_oof_mae': float(score), 'method': method, 'ridge': penalty,
                  'baseline_train_oof_mae': float(candidate[0][0]), 'all_cvs': candidate}
        if method != 'identity':
            final = fit(fit_features[method], base, truth[:, j], penalty)
            best = adjust(dev_features[method], valid_base, final)
            record['calibrator'] = [part.tolist() for part in final]
        settings[quantity] = record
        base_values.append(valid_base)
        calibrated.append(best)
    calibration = np.stack(calibrated, -1)
    base = np.stack(base_values, -1)
    comparisons = {'raw_crossfit': base, 'calibrated_crossfit': calibration,
                   'calibrated_mean_incumbent': .5 * (calibration + incumbent),
                   'calibrated_quarter_incumbent': .75 * incumbent + .25 * calibration,
                   'calibrated_mean_historical': .5 * (calibration + historical)}
    result = {}
    for name, p in comparisons.items():
        file = args.output / f'{name}.csv'
        save_predictions(file, data, p, data.val)
        result[name] = {'metrics': metrics(data, p, data.val), 'predictions_sha256': sha256(file),
                        'paired_vs_incumbent': paired(data, incumbent, p)}
    winner = min(result, key=lambda name: result[name]['metrics']['selection_score'])
    atomic_json(args.output / 'results.json', {'method': 'Huber IRLS, bounded corrections, calibrated using training OOF',
                  'train_means': normalize.tolist(), 'dataset': data.fingerprint, 'training_objects': len(data.train),
                  'development_objects': len(data.val), 'test_evaluations': 0, 'views_per_prediction': 1,
                  'settings': settings, 'winning_experimental_candidate': winner, 'threshold': GATE,
                  'gate_passed': result[winner]['metrics']['selection_score'] <= GATE, 'scores': result})
    for name, item in result.items():
        print(name, item['metrics'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=CROSSFIT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
