"""Load the signed mass-hypothesis incumbent and its two training-fold references."""

import numpy as np

from . import metafood3d_v2_phase4_geo_mass_hypotheses as mass
from . import metafood3d_v2_phase4_geo_reference as ratio
from .common import read_json, sha256


ANCHOR = mass.OUTPUT / 'locked-predictions.csv'


def updated_reference(data):
    lock_path = mass.OUTPUT / 'training-lock.json'
    archive = mass.OUTPUT / 'training-oof.npz'
    plan_path = mass.OUTPUT / 'plan.json'
    result = read_json(mass.OUTPUT / 'results.json')
    locked, plan = read_json(lock_path), read_json(plan_path)
    if (result['ledger_sha256'] != sha256(ANCHOR) or result['training_lock_sha256'] != sha256(lock_path)
            or locked['archive_sha256'] != sha256(archive) or locked['plan_sha256'] != sha256(plan_path)
            or plan['dataset'] != data.fingerprint or plan['source_sha256'] != sha256(mass.__file__)
            or result['test_evaluations'] != 0):
        raise ValueError('The joint mass incumbent must match the fixed experiment artifacts.')
    strong, slots, energy = ratio.updated_reference(data)
    with np.load(archive, allow_pickle=False) as arrays:
        for key, expected in (('ids', data.train), ('frames', data.view_indices[data.train]), ('slots', slots)):
            np.testing.assert_array_equal(arrays[key], expected)
        for end, chosen in enumerate(locked['choices']):
            weight = chosen['strength']
            if not weight:
                continue
            strong[..., end] *= np.exp(weight * arrays[f"strong-{chosen['arm']}"][..., end])
            if end == 1:
                energy *= np.exp(weight * arrays[f"exact-energy-{chosen['arm']}"][..., end])
    return strong, slots, energy
