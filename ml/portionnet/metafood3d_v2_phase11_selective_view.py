"""Request one extra view only when the first-image evidence predicts a benefit."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase11_multiview as multiple
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import Development, PREPARED, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase11-selective-view-v1')
BUDGET = (.25, .50, .75)
METHODS = ('predicted-first-image-error', 'predicted-gain')


def head(x, outcome, penalty):
    x = x.reshape(-1, x.shape[-1])
    y = outcome.ravel()
    median = np.median(x, axis=0)
    width = x.std(0).clip(.04)
    fit = ((x - median) / width).clip(-5., 5.)
    intercept = y.mean()
    system = fit.T @ fit + penalty * np.eye(fit.shape[-1]) * len(fit)
    weight = np.linalg.solve(system, fit.T @ (y - intercept))
    return median, width, intercept, weight


def predict(x, model):
    median, width, intercept, weight = model
    return intercept + ((x - median) / width).clip(-5., 5.) @ weight


def gain_labels(one, two, actual, factor):
    target = actual[:, None]
    prior = np.abs(one - target)
    y = ((prior - np.abs(two - target)) / factor).mean(-1)
    bound = np.quantile(np.abs(y), .95)
    return {'predicted-first-image-error': np.log1p((prior / factor).mean(-1)),
            'predicted-gain': y.clip(-bound, bound)}


def fit_candidates(data, anchor, two, y, features, denom):
    scores = {name: np.full(anchor.shape[:2], np.nan) for name in METHODS}
    seen = []
    for fit, held in data.folds(7):
        k, h = (np.searchsorted(data.train, x) for x in (fit, held))
        for method, objective in gain_labels(anchor[k], two[k], y[k], denom).items():
            scores[method][h] = predict(features[h], head(features[k], objective, .12))
        seen.append(h)
    decline = ((np.abs(two - y[:, None]) - np.abs(anchor - y[:, None])) / denom).mean(-1) * 100.
    ranked = {}
    for quota in BUDGET:
        methods = []
        for method in METHODS:
            ranks = scores[method]
            if not np.isfinite(ranks).all():
                raise ValueError('Unfilled original RGB risk prediction.')
            change = []
            for idx in seen:
                val = ranks[idx]
                edge = np.quantile(val, 1. - quota)
                change.append(float((decline[idx] * (val >= edge)).mean()))
            threshold = float(np.quantile(ranks, 1. - quota))
            methods.append({'method': method, 'threshold': threshold, 'fold_budget_deltas_pp': change,
                            'fold_average_change_pp': float(np.mean(change))})
        ranked[str(quota)] = {'choice': min(methods, key=lambda record: record['fold_average_change_pp']), 'controls': methods}
    return ranked


def run(stage):
    data = Development.load(PREPARED)
    ref, _, reference = multiple.train_reference(data)
    outline, cache = multiple.clean_features(data)
    fit_x = multiple.design(ref, outline[data.train])
    y = data.targets[data.train].astype(np.float64)
    normalizer = y.mean(0)
    parent = multiple.OUTPUT / 'training-lock.json'
    main = read_json(parent)
    if main['source_sha256'] != sha256(multiple.__file__) or main['reference_sha256'] != sha256(multiple.phase7.PARENT):
        raise ValueError('The selected two-photo rule changed.')
    rule = main['selected']
    if rule['method'] != 'plain-average':
        raise ValueError('Expected the equal arithmetic two-photo rule.')
    offset = rule['frame_offset']
    fit_two = multiple.two_views(ref, None, offset, rule['method'])
    evidence = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'multiview_lock_sha256': sha256(parent),
                'reference_sha256': sha256(multiple.phase7.PARENT), 'outline_sha256': cache, 'reference_oof_sha256': reference,
                'second_frame_offset': offset, 'test_evaluations': 0}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        choice = fit_candidates(data, ref, fit_two, y, fit_x, normalizer)
        atomic_json(lock_path, {**evidence, 'selection': choice, 'development_evaluations': 0})
        print({name: x['choice']['method'] for name, x in choice.items()}, flush=True)
        return
    signed = read_json(lock_path)
    if any(signed[k] != v for k, v in evidence.items()):
        raise ValueError('The first-photo-only selection was frozen on different inputs.')
    before = open_ledger(multiple.phase7.PARENT, data)
    at_development = multiple.design(before, outline[data.val])
    below = np.asarray(data.targets[data.val], dtype=np.float64)
    estimates = {}
    for method, objective in gain_labels(ref, fit_two, y, normalizer).items():
        estimates[method] = predict(at_development, head(fit_x, objective, .12))
    two = multiple.two_views(before, None, offset, rule['method'])
    arms = {'always-single': before, 'always-double': two}
    flags = {}
    for budget, result in signed['selection'].items():
        choice = result['choice']
        flags[budget] = estimates[choice['method']] >= choice['threshold']
        arms[budget] = np.where(flags[budget][..., None], two, before)
    table = multiple.compare(data, before, arms)
    for name, flag in flags.items():
        path = OUTPUT / f'budget-{name}.csv'
        if path.exists():
            raise FileExistsError(path)
        save_predictions(path, data, arms[name], data.val)
        np.testing.assert_array_equal(open_ledger(path, data), arms[name])
        table[name]['ledger_sha256'] = sha256(path)
        table[name]['second_photo_count'] = int(flag.sum())
        table[name]['second_photo_rate'] = float(flag.mean())
        diff = np.abs(arms[name] - below[:, None]) - np.abs(before - below[:, None])
        selected = ((diff / normalizer).mean(-1) < 0.) & flag
        table[name]['selected_photos_that_improve'] = int(selected.sum())
    path = OUTPUT / 'selection-ledger.csv'
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['object_id', 'first_rgb', *[f'request_budget_{k}' for k in flags]])
        for i, identity in enumerate(data.val):
            record = data.objects[identity]
            for j, view in enumerate(record['views']):
                writer.writerow([record['object_id'], view, *[int(panel[i, j]) for panel in flags.values()]])
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock_path),
                'selection_ledger_sha256': sha256(path), 'results': table, 'test_evaluations': 0,
                'inputs': 'The request flag uses only first-image geometry and point predictions; averaging requires another RGB.'})
    print({k: (v['metrics']['selection_score'], v.get('second_photo_rate')) for k, v in table.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
