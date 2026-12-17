"""Compare equal numbers of ordinary and large real objects in a training-only range stress test."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as inputs
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-phase6-extend-range-v1')
SCENARIOS = ('hold-second-largest', 'hold-largest')


def make_split(data, scenario):
    common, ordinary, largest, low_query, high_query = [], [], [], [], []
    for category in np.unique(data.classes[data.train]):
        members = data.train[data.classes[data.train] == category]
        if len(members) < 5:
            common.extend(members.tolist())
            continue
        order = members[np.argsort(data.targets[members, 0], kind='stable')]
        tail = order[-2:]
        if scenario == 'hold-largest':
            tail = tail[::-1]
        high, big_donor = map(int, tail)
        low, typical_donor = int(order[len(order) // 2 - 1]), int(order[-3])
        used = {high, low, big_donor, typical_donor}
        if len(used) != 4:
            raise ValueError('Reserved upper and central observations must be distinct.')
        common.extend(int(i) for i in order if i not in used)
        ordinary.append(typical_donor)
        largest.append(big_donor)
        low_query.append(low)
        high_query.append(high)
    fit = {'add-ordinary': np.sort(common + ordinary), 'add-largest': np.sort(common + largest),
           'add-both': np.sort(common + ordinary + largest)}
    groups = {'ordinary': np.asarray(low_query), 'large': np.asarray(high_query)}
    queries = np.concatenate(tuple(groups.values()))
    for ids in fit.values():
        if not np.isin(np.r_[ids, queries], data.train).all() or np.intersect1d(ids, queries).size:
            raise ValueError('Any held object and its views must be absent from the fitting set.')
    if not np.array_equal(np.sort(np.r_[queries, fit['add-both']]), data.train):
        raise ValueError('The original training pool changed.')
    return fit, groups, queries


def fit_and_predict(data, features, known, query):
    rgb, outline, geometry = features
    k, q = inputs.visual_kernel(rgb, known, query)
    for bank, weight in ((outline, .4), (geometry, .3)):
        fit, held = inputs.physical_kernel(bank, known, query)
        k += weight * fit
        q += weight * held
    truth = data.targets[known].astype(np.float64)
    fitted, _ = inputs.readout(k, q, np.log1p(truth))
    return np.expm1(fitted.clip(0., 9.3)).reshape(len(query), VIEWS, 2)


def summarize(data, fit, groups, query, predictions):
    target = data.targets[query].astype(np.float64)
    scale = data.targets[data.train].astype(np.float64).mean(0)
    errors = {name: np.abs(estimate - target[:, None]).mean(axis=1) for name, estimate in predictions.items()}
    n = len(groups['large'])
    group_rows = {'all': np.arange(2 * n), 'large': np.arange(n, 2 * n), 'ordinary': np.arange(n)}
    random = np.random.default_rng(7)
    draw = random.integers(n, size=(10000, n))
    scores = {}
    for name, error in errors.items():
        limits = np.stack([data.targets[fit[name][data.classes[fit[name]] == data.classes[i]]].max(0) for i in query])
        difference = error - errors['add-ordinary']
        scores[name] = {}
        for subset, ids in group_rows.items():
            delta = np.column_stack((difference[ids], (difference[ids] / scale).mean(1) * 100.))
            if subset == 'all':
                # Keep both held sizes of a food category together in a resample.
                delta = (delta[:n] + delta[n:]) * .5
            ci = np.quantile(delta[draw].mean(1), (.025, .975), axis=0).T
            scores[name][subset] = {'object_count': len(ids), 'images': VIEWS * len(ids),
                                    'above_class_max_by_endpoint': (target[ids] > limits[ids]).sum(0).tolist(),
                                    'mae_ml_kcal': error[ids].mean(0).tolist(),
                                    'composite_pct': float((error[ids] / scale).mean() * 100.),
                                    'change_ml_kcal_and_pp': delta.mean(0).tolist(), 'paired_ci95_ml_kcal_and_pp': ci.tolist()}
    return scores


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    rgb, outline, rgb_digest = inputs.rgb_inputs(data)
    geometry, evidence = inputs.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = rgb, outline, geometry
    cases = {}
    for scenario in SCENARIOS:
        fit, groups, query = make_split(data, scenario)
        predictions = {name: fit_and_predict(data, bank, known, query) for name, known in fit.items()}
        metrics = summarize(data, fit, groups, query, predictions)
        cases[scenario] = {'fit_counts': {name: len(x) for name, x in fit.items()},
                           'fit_objects': {name: [data.objects[i]['object_id'] for i in x] for name, x in fit.items()},
                           'held_objects': {name: [data.objects[i]['object_id'] for i in x] for name, x in groups.items()},
                           'scores': metrics}
        print(scenario, {name: {k: round(v['composite_pct'], 3) for k, v in subsets.items()}
                         for name, subsets in metrics.items()}, flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'script_sha256': sha256(__file__),
                                         'rgb_sha256': rgb_digest, 'outline_sha256': sha256(inputs.FOREGROUND),
                                         'geometry_sha256': evidence['features_sha256'], 'scenarios': cases,
                                         'images_per_prediction': 1, 'development_evaluations': 0, 'test_evaluations': 0})


if __name__ == '__main__':
    run()
