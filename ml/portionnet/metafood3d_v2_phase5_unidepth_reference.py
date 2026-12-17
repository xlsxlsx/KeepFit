"""Reconstruct the verified UniDepth anchor on its exact three training RGBs per specimen."""

import numpy as np

from . import metafood3d_v2_phase4_geo_mass_reference as prior
from . import metafood3d_v2_phase5_unidepth as uni
from .common import read_json, sha256


ANCHOR = uni.OUTPUT / 'locked-predictions.csv'


def updated_reference(data):
    archive = uni.OUTPUT / 'training-oof.npz'
    lock_path = uni.OUTPUT / 'training-lock.json'
    plan_path = uni.OUTPUT / 'plan.json'
    evidence_path = uni.OUTPUT / 'results.json'
    plan, lock, evidence = (read_json(path) for path in (plan_path, lock_path, evidence_path))
    if (plan['dataset'] != data.fingerprint or plan['source_sha256'] != sha256(uni.__file__)
            or plan['anchor_sha256'] != sha256(prior.ANCHOR) or lock['plan_sha256'] != sha256(plan_path)
            or lock['oof_sha256'] != sha256(archive) or evidence['training_lock_sha256'] != sha256(lock_path)
            or evidence['ledger_sha256'] != sha256(ANCHOR) or evidence['test_evaluations'] != 0):
        raise ValueError('The UniDepth incumbent must match the original scored artifact.')
    old, slots, energy = prior.updated_reference(data)
    match = np.arange(len(slots))[:, None], slots
    with np.load(archive, allow_pickle=False) as npz:
        for name, expected in (('ids', data.train), ('frames', data.view_indices[data.train[:, None], slots]), ('slots', slots)):
            np.testing.assert_array_equal(npz[name], expected)
        for j, selected in enumerate(lock['choices']):
            if not selected['strength']:
                continue
            idx = *match, j
            base = old[idx] if j == 0 else energy
            adjusted = uni.common.transfer(base, npz['matched'][..., j], npz[selected['arm']][..., j], selected['strength'])
            old[idx] = adjusted
            if j == 1:
                energy = adjusted
    # Only the signed RGBs received the UniDepth volume update; the other 17 views use the parent proxy.
    return old, slots, energy
