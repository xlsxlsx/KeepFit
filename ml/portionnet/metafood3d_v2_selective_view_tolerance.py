"""Stress locked second-view requests with inaccurate directions and missing images."""

import csv

import numpy as np

from . import metafood3d_v2_selective_view_next as trial
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics


SKEWS = (-3, -2, -1, 0, 1, 2, 3)
MISSING = (.25, .50)


def panel(data, ledger, budget):
    offsets = np.full((len(data.val), VIEWS), -1)
    weights = np.full((*offsets.shape, 2), -1.)
    pointers = {data.objects[i]['object_id']: (j, {v: k for k, v in enumerate(data.objects[i]['views'])})
                for j, i in enumerate(data.val)}
    with ledger.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if (row['route'], row['budget']) != ('training-threshold', budget):
                continue
            i, names = pointers[row['object_id']]
            j = names[row['first_rgb']]
            offset = int(row['offset'])
            if offsets[i, j] != -1 or offset and names[row['second_rgb']] != (j + offset) % VIEWS:
                raise ValueError('Selection ledger has a duplicate or the wrong matched second view.')
            offsets[i, j] = offset
            weights[i, j] = [float(row[name]) for name in ('volume_weight', 'energy_weight')]
    if (offsets < 0).any() or (weights < 0.).any() or not np.all(weights[offsets == 0] == 0.):
        raise ValueError('The locked policy must specify every first-image row.')
    return offsets, weights


def blend(base, offset, weights):
    groups = np.arange(len(base))[:, None]
    second = (np.arange(base.shape[1])[None, :] + offset) % VIEWS
    return (1. - weights) * base + weights * base[groups, second]


def evaluate(data, base, mixed):
    return {'point_metrics': metrics(data, mixed, data.val), 'paired_delta': paired(data, base, mixed)}


def run():
    data = Development.load(PREPARED)
    source_path = trial.OUTPUT / 'results.json'
    source = read_json(source_path)
    pairs = trial.OUTPUT / 'selected-view-pairs.csv'
    if source['dataset'] != data.fingerprint or sha256(pairs) != source['paired_view_ledger_sha256']:
        raise ValueError('The experiment needs the same first-view decisions.')
    base = open_ledger(trial.phase6.REFERENCE, data)
    cases = {}
    for budget, conditions in source['comparison']['budgets'].items():
        if conditions['oof_choice'] is None:
            continue
        offset, weight = panel(data, pairs, budget)
        asked = offset > 0
        actual = blend(base, offset, weight)
        reference = trial.OUTPUT / f'training-threshold-{budget}.csv'
        if sha256(reference) != conditions['training-threshold']['ledger_sha256']:
            raise ValueError('The original locked prediction ledger changed.')
        np.testing.assert_array_equal(actual, open_ledger(reference, data))
        outcomes = {}
        for delta in SKEWS:
            pred = blend(base, offset + delta, weight)
            outcomes[str(delta)] = evaluate(data, base, pred)
        for name, substitute in [('same-photo', 0), ('one-view-adjacent', 1), ('three-views-adjacent', 3)]:
            outcomes[name] = evaluate(data, base, blend(base, np.full(offset.shape, substitute), weight))
        target = data.targets[data.val, None]
        normalizer = data.targets[data.train].mean(0, dtype=np.float64)
        prior_error = np.abs(base - target)
        delta = (np.abs(actual - target) - prior_error) / normalizer
        value = {}
        rng = np.random.default_rng(73)
        for level in MISSING:
            retained = rng.random((4000, *asked.shape)) >= level
            projected = (np.abs(base - target) / normalizer).mean() + (delta[None] * retained[..., None]).mean((1, 2, 3))
            value[str(level)] = {'mean_pct': float(projected.mean() * 100.),
                                 'p05_p95_pct': (np.quantile(projected, [.05, .95]) * 100.).tolist()}
        cases[budget] = {'signed_actual_requests': int(asked.sum()), 'offset_stress': outcomes, 'random_missing_stress': value}
    path = trial.OUTPUT / 'second-view-tolerance.json'
    atomic_json(path, {'source_sha256': sha256(__file__), 'source_results_sha256': sha256(source_path),
                       'matched_view_ledger_sha256': sha256(pairs), 'cases': cases, 'historical_test_evaluations': 0})
    print({k: {shift: round(100 * row['point_metrics']['selection_score'], 3) for shift, row in v['offset_stress'].items()}
           for k, v in cases.items()}, flush=True)


if __name__ == '__main__':
    run()
