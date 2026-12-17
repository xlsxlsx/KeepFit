"""Swap ordinary and large measured donors in a training-only volume transfer stress test."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase6_extend_range as stress
from . import metafood3d_v2_phase7_size_donors as donors
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development


OUTPUT = Path('research/portionnet/metafood3d-v2-phase7-size-stress-v1')


def compare(data, bank, gathered, slots, rules, scenario):
    fits, groups, query = stress.make_split(data, scenario)
    hold = np.searchsorted(data.train, query)
    view_slots = slots[hold]
    # Freeze the underlying model. Only the library used by the added correction changes.
    anchor = stress.fit_and_predict(data, bank, fits['add-ordinary'], query)[np.arange(len(query))[:, None], view_slots, 0]
    actual = data.targets[query, 0, None]
    base_error = np.abs(anchor - actual).mean(1)
    n = len(groups['large'])
    masks = {'ordinary': np.arange(n), 'large': np.arange(n, len(query))}
    baseline = {key: float(base_error[mask].mean()) for key, mask in masks.items()}
    rows = {}
    for name, fit in fits.items():
        known = np.searchsorted(data.train, fit)
        actions, _, _ = donors.volume_moves(data, bank[0], fit, query, view_slots, [x[known] for x in gathered],
                                           [x[hold] for x in gathered], anchor)
        rows[name] = {}
        for arm, rule in rules.items():
            estimate = donors.tail.apply(anchor, actions[arm], rule['strength'])
            error = np.abs(estimate - actual).mean(1)
            rows[name][arm] = {key: {'mae_ml': float(error[mask].mean()),
                                     'delta_ml': float((error[mask] - base_error[mask]).mean()),
                                     'changed_images': int(np.count_nonzero((estimate != anchor)[mask]))}
                               for key, mask in masks.items()}
    return {'baseline_mae_ml': baseline, 'test_objects_per_group': n, 'views_per_object': view_slots.shape[1],
            'donor_pool_objects': {name: len(ids) for name, ids in fits.items()}, 'results': rows}


def run():
    torch.set_num_threads(2)
    data = Development.load(donors.tail.features.common.PREPARED)
    bank, receipts = donors.tail.features.inputs(data)
    _, slots, _ = donors.tail.incumbent.updated_reference(data)
    depth, tr = donors.tail.features.read_features(data, 'train', data.train, slots)
    gathered = donors.tail.gather(bank, data.train, slots, depth)
    lock_path = donors.OUTPUT / 'training-lock.json'
    lock = read_json(lock_path)
    if lock['source_sha256'] != sha256(donors.__file__) or lock['training_depth_sha256'] != tr['archive_sha256']:
        raise ValueError('The training-derived donor strengths must replay from the prior experiment.')
    arms = ['all-same-class', 'upper-physical', 'upper-two-depth']
    rules = {key: lock['exploratory'][key] for key in arms}
    scenarios = {name: compare(data, bank, gathered, slots, rules, name) for name in stress.SCENARIOS}
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'inputs': receipts,
                                         'donor_choice_sha256': sha256(lock_path), 'rules': rules, 'scenarios': scenarios,
                                         'images_per_prediction': 1, 'development_evaluations': 0, 'test_evaluations': 0})
    for key, scenario in scenarios.items():
        print(key, scenario['baseline_mae_ml'],
              {fit: {name: round(row['large']['mae_ml'], 4) for name, row in effects.items()}
               for fit, effects in scenario['results'].items()}, flush=True)


if __name__ == '__main__':
    run()
