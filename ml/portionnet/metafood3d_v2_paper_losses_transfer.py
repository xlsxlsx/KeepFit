"""Test whether a training-loss contrast safely transfers to Phase 6 energy estimates."""

from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_paper_losses import ARMS, OUTPUT, STEPS, masks, normalized_features, stored_fit
from .metafood3d_v2_phase6_tail import apply as apply_shift, incumbent
from .metafood3d_v2_phase6_tail_portion_gate import OUTPUT as PARENT
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


FIXED_EPOCH = 24
STRENGTHS = (.125, .25, .5, 1.)
BASE = 'fixed-log'
ANCHOR = PARENT / 'volume-only-predictions.csv'
PROPOSALS = tuple('-'.join(arm) for arm in ARMS)


def training_estimates(output, data, seeds, folds):
    estimates = {}
    for name in PROPOSALS:
        prediction = np.full((len(seeds), len(data.objects), VIEWS), np.nan, dtype=np.float32)
        for trial, seed in enumerate(seeds):
            for fold, (_, held) in enumerate(folds, 1):
                source = output / 'trials' / name / f'{seed}-fold-{fold}.npz'
                if read_json(source.with_suffix('.json'))['sha256'] != sha256(source):
                    raise ValueError(f'Loss trial identity changed at {source}.')
                with np.load(source, allow_pickle=False) as stored:
                    prediction[trial, held] = stored['prediction'][STEPS.index(FIXED_EPOCH), :, :, 1]
        estimate = prediction[:, data.train].mean(0).astype(np.float64)
        if not np.isfinite(estimate).all():
            raise ValueError(f'Incomplete matched training OOF predictions for {name}.')
        estimates[name] = estimate
    return estimates


def direction(before, after, forecast, threshold, gate):
    shift = (np.log1p(after) - np.log1p(before)).clip(-.5, .5)
    if gate == 'high-estimate-upward':
        shift = np.where(forecast >= threshold, np.maximum(shift, 0.), 0.)
    return shift


def choose(data, folds, slots, forecast, estimates):
    truth = data.targets[data.train, None, 1].astype(np.float64)
    groups = masks(data, folds, data.train)
    above, within = groups['above_class_range'][:, 1], groups['within_class_range'][:, 1]
    positive = truth[:, 0] > 0
    threshold = np.zeros((len(data.train), 1))
    members = []
    for fit, held in folds:
        rows = np.searchsorted(data.train, held)
        members.append(rows)
        threshold[rows, 0] = np.quantile(data.targets[fit, 1], .75)
    baseline = np.abs(forecast - truth)
    projected = {name: np.take_along_axis(values, slots, axis=1) for name, values in estimates.items()}
    trials = []
    for name in PROPOSALS[1:]:
        for gate in ('all-views', 'high-estimate-upward'):
            shift = direction(projected[BASE], projected[name], forecast, threshold, gate)
            for strength in STRENGTHS:
                difference = np.abs(apply_shift(forecast, shift, strength) - truth) - baseline
                by_fold = [float(difference[m].mean()) for m in members]
                mae, tail, common = [float(difference[mask].mean()) for mask in (slice(None), above, within)]
                mape = float(100. * (difference[positive] / truth[positive]).mean())
                wins = sum(change < 0 for change in by_fold)
                eligible = wins >= 4 and mae < 0 and tail < 0 and common <= 0 and mape <= 0
                trials.append({'arm': name, 'gate': gate, 'strength': strength, 'eligible': eligible,
                               'mae_change': mae, 'tail_mae_change': tail, 'within_class_mae_change': common,
                               'mape_pp': mape, 'wins': wins, 'fold_mae_change': by_fold})
    candidates = [trial for trial in trials if trial['eligible']]
    return min(candidates, key=lambda trial: trial['mae_change']) if candidates else None, trials


def development_estimate(output, data, name, config):
    features, _, _ = normalized_features(data)
    arm = next(arm for arm in ARMS if '-'.join(arm) == name)
    training = torch.from_numpy(data.targets)
    classes = torch.from_numpy(data.classes)
    results = []
    for seed in config['seeds']:
        record = read_json(output / f'results.json')['runs'][name]
        old = next(run for run in record if run['seed'] == seed)
        if old['epoch'] == FIXED_EPOCH:
            location = output / 'trials' / name / f'{seed}-development.npz'
            if read_json(location.with_suffix('.json'))['sha256'] != sha256(location):
                raise ValueError(f'Development loss trial identity changed at {location}.')
            with np.load(location, allow_pickle=False) as stored:
                estimate = stored['prediction']
        else:
            identity = f'{config["source"]}-{config["dataset"]}-{config["rgb_features"]}-{FIXED_EPOCH}-{name}-{seed}'
            _, estimate, _ = stored_fit(output / 'transfer' / f'{name}-{seed}.npz', identity, features,
                                        training, classes, len(data.labels), data.train, data.val, seed, arm,
                                        (FIXED_EPOCH,))
        results.append(estimate[0, ..., 1])
    return np.mean(results, axis=0).astype(np.float64)


def run(output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    data = Development.load(PREPARED)
    flow = read_json(output / 'results.json')
    config = flow['config']
    if config['dataset'] != data.fingerprint or config['test_evaluations'] != 0:
        raise ValueError('The loss experiment used a different input protocol.')
    folds = data.folds(config['fold_seed'])
    estimates = training_estimates(output, data, config['seeds'], folds)
    _, slots, forecast = incumbent.updated_reference(data)
    winner, trials = choose(data, folds, slots, forecast.astype(np.float64), estimates)
    locked = {'source_sha256': sha256(__file__), 'loss_results_sha256': sha256(output / 'results.json'),
              'epoch': FIXED_EPOCH, 'choice': winner, 'trials': trials, 'development_evaluations': 0,
              'test_evaluations': 0}
    target = output / 'transfer-training-lock.json'
    if target.exists() and read_json(target) != locked:
        raise ValueError('The training-only selection failed a fixed replay.')
    atomic_json(target, locked)
    print(f'Training-only transfer choice {winner}', flush=True)
    base = open_ledger(ANCHOR, data)
    expected_hash = read_json(PARENT / 'results.json')['variants']['volume-only']['ledger_sha256']
    if sha256(ANCHOR) != expected_hash or not np.array_equal(base[..., 1], open_ledger(incumbent.ANCHOR, data)[..., 1]):
        raise ValueError('Phase 6 volume-only ledger is no longer the energy anchor.')
    result = base.copy()
    ledger_stamp = expected_hash
    if winner is not None:
        before, after = [development_estimate(output, data, name, config) for name in (BASE, winner['arm'])]
        shift = direction(before, after, base[..., 1], np.quantile(data.targets[data.train, 1], .75), winner['gate'])
        result[..., 1] = apply_shift(base[..., 1], shift, winner['strength'])
        ledger = output / 'phase6-loss-transfer-predictions.csv'
        save_predictions(ledger, data, result, data.val)
        ledger_stamp = sha256(ledger)
    else:
        delta = np.zeros_like(base[..., 1])
        np.testing.assert_array_equal(result[..., 1] - base[..., 1], delta)
    groups = masks(data, [(data.train, data.val)], data.val)
    errors = np.abs(result[..., 1] - data.targets[data.val, None, 1])
    stress = {name: {'objects': int(group[:, 1].sum()), 'mae': float(errors[group[:, 1]].mean())}
              for name, group in groups.items()}
    reported = {'lock_sha256': sha256(target), 'predictions_sha256': ledger_stamp, 'winner': winner,
                'development_evaluations': int(winner is not None), 'test_evaluations': 0,
                'phase6': metrics(data, base, data.val), 'with_energy_transfer': metrics(data, result, data.val),
                'kcal_by_range': stress, 'paired': paired(data, base, result),
                'edited_views': int(np.count_nonzero(result[..., 1] != base[..., 1]))}
    atomic_json(output / 'transfer-results.json', reported)
    print(reported, flush=True)


if __name__ == '__main__':
    run(Path(OUTPUT))
