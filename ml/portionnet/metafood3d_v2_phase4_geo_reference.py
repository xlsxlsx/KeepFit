"""Reconstruct the signed shape-trust plus ordinal-ratio training and development anchors."""

import numpy as np

from . import metafood3d_v2_phase4_geo_ratio_likelihood as ratio
from . import metafood3d_v2_phase4_shape_surface as shape
from .common import read_json, sha256


ANCHOR = ratio.OUTPUT / 'locked-predictions.csv'


def updated_reference(data):
    result_path = ratio.OUTPUT / 'results.json'
    lock_path = ratio.OUTPUT / 'training-lock.json'
    archive = ratio.OUTPUT / 'training-oof.npz'
    plan_path = ratio.OUTPUT / 'plan.json'
    result, locked, plan = (read_json(path) for path in (result_path, lock_path, plan_path))
    if (result['ledger_sha256'] != sha256(ANCHOR) or result['lock_sha256'] != sha256(lock_path)
            or locked['oof_sha256'] != sha256(archive) or locked['plan_sha256'] != sha256(plan_path)
            or plan['dataset'] != data.fingerprint or plan['source_sha256'] != sha256(ratio.__file__)
            or result['test_evaluations'] != 0):
        raise ValueError('The ordinal-ratio incumbent and original fold archive must replay.')
    all_views, slots, energy = shape.updated_reference(data)
    with np.load(archive, allow_pickle=False) as arrays:
        for key, expected in (('ids', data.train), ('frames', data.view_indices[data.train]), ('slots', slots)):
            np.testing.assert_array_equal(arrays[key], expected)
        for dim, selected in enumerate(locked['selected']):
            strength = selected['strength']
            if not strength:
                continue
            all_views[..., dim] *= np.exp(strength * arrays[f"strong-{selected['arm']}"][..., dim])
            if dim == 1:
                energy *= np.exp(strength * arrays[f"exact-energy-{selected['arm']}"][..., dim])
    return all_views, slots, energy
