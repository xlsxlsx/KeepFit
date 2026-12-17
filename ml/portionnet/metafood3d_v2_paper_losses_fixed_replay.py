"""Separate GradNorm's learned task allocation from continued weight adaptation."""

import numpy as np
import torch

from . import metafood3d_v2_paper_losses as study
from .common import atomic_json, fingerprint, read_json, sha256


EPOCH = 24
ARMS = ('fixed-log', 'gradnorm-log', 'static-gradnorm-allocation')


def selected_trial(path):
    meta = read_json(path.with_suffix('.json'))
    if meta['sha256'] != sha256(path) or len(meta['history']) != EPOCH:
        raise ValueError(f'Missing frozen epoch {EPOCH} at {path}.')
    with np.load(path, allow_pickle=False) as stored:
        return stored['class'][-1], stored['prediction'][-1], meta['history']


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output = study.OUTPUT
    flow = read_json(output / 'results.json')
    if flow['config']['source'] != sha256(study.__file__):
        raise ValueError('Core study code changed.')
    data = study.Development.load(study.PREPARED)
    features, digest, _ = study.normalized_features(data)
    if digest != flow['config']['rgb_features'] or data.fingerprint != flow['config']['dataset']:
        raise ValueError('Core study inputs changed.')
    target, category = torch.from_numpy(data.targets), torch.from_numpy(data.classes)
    folds = data.folds(flow['config']['fold_seed'])
    overall = {}
    cases = {'training_oof': (data.train, folds), 'development': (data.val, [(data.train, data.val)])}
    for split, (query, parts) in cases.items():
        groups = study.masks(data, parts, query)
        results = {name: [] for name in ARMS}
        trial_predictions = {name: [] for name in ARMS}
        weight_log = []
        for seed in flow['config']['seeds']:
            label = {name: np.full((len(data.objects), study.VIEWS), -1, dtype=np.int64) for name in ARMS}
            prediction = {name: np.full((len(data.objects), study.VIEWS, 2), np.nan, dtype=np.float32) for name in ARMS}
            for index, (train, hold) in enumerate(parts, 1):
                name = f'{seed}-fold-{index}' if split == 'training_oof' else f'{seed}-development'
                local_seed = seed + index * 17 if split == 'training_oof' else seed
                for arm in ARMS[:2]:
                    bank = output / 'trials' / arm / f'{name}.npz'
                    if split == 'development' and next(row['epoch'] for row in flow['runs'][arm] if row['seed'] == seed) < EPOCH:
                        stamp = fingerprint([flow['config'], arm, name, EPOCH, 'additional-fixed-epoch'])
                        labels, values, history = study.stored_fit(output / 'fixed-replay' / arm / f'{name}.npz', stamp,
                                                                  features, target, category, len(data.labels), train,
                                                                  hold, local_seed, tuple(arm.split('-')), (EPOCH,))
                        label[arm][hold], prediction[arm][hold] = labels[0], values[0]
                    else:
                        labels, values, history = selected_trial(bank)
                        label[arm][hold], prediction[arm][hold] = labels, values
                weights = tuple(np.mean([row['weights'] for row in history if row['epoch'] >= 12], axis=0).tolist())
                stamp = fingerprint([flow['config'], name, weights, EPOCH, sha256(__file__)])
                before = study.INITIAL
                study.INITIAL = weights
                try:
                    match = output / 'fixed-replay' / ARMS[2] / f'{name}.npz'
                    labels, values, _ = study.stored_fit(match, stamp, features, target, category, len(data.labels),
                                                        train, hold, local_seed, ('fixed', 'log'), (EPOCH,))
                finally:
                    study.INITIAL = before
                label[ARMS[2]][hold], prediction[ARMS[2]][hold] = labels[0], values[0]
                weight_log.append(weights)
            for arm in ARMS:
                estimate = prediction[arm][query]
                if not np.isfinite(estimate).all() or (label[arm][query] < 0).any():
                    raise ValueError('Fold predictions do not exhaust the selected query.')
                results[arm].append(study.summarize(data, label[arm][query], estimate, query, groups))
                trial_predictions[arm].append(estimate)
            print(f'{split}: seed {seed} fixed allocation replayed', flush=True)
        dynamic = np.stack(trial_predictions['gradnorm-log'])
        fixed = np.stack(trial_predictions['static-gradnorm-allocation'])
        overall[split] = {'arms': results, 'fixed_minus_dynamic': study.paired(data, dynamic, fixed, query, groups),
                          'average_static_weights': np.mean(weight_log, axis=0).tolist()}
    atomic_json(output / 'fixed-allocation-results.json', {'results': overall, 'epoch': EPOCH, 'test_evaluations': 0,
                                                          'source_sha256': sha256(__file__)})


if __name__ == '__main__':
    run()
