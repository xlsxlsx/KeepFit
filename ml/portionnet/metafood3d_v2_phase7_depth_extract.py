"""Recreate the pinned UniDepth descriptors for the exact original development RGBs."""

import sys
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase5_unidepth as uni
from .common import atomic_json, sha256
from .metafood3d_v2_phase7_depth_consensus import OUTPUT


def run():
    sys.path.extend(str(Path(p).resolve()) for p in ('.cache/foreground-deps', '.cache/official-moge2/deps'))
    uni.torch.set_num_threads(2)
    for name, wanted in (('model.safetensors', uni.MODEL_SHA), ('config.json', uni.CONFIG_SHA), ('source.zip', uni.SOURCE_SHA)):
        if sha256(uni.CACHE / name) != wanted:
            raise ValueError(f'The pinned UniDepth artifact changed: {name}.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'unidepth-dev.npz'
    if path.exists():
        raise FileExistsError(path)
    data = uni.Development.load(uni.common.PREPARED)
    frames = data.view_indices[data.val]
    values = uni.extract(data, frames, 16)
    np.savez_compressed(path, frames=frames, values=values)
    atomic_json(OUTPUT / 'unidepth-dev.json', {'dataset': data.fingerprint, 'feature_sha256': sha256(path),
                'features': list(uni.FIELDS), 'weights_sha256': uni.MODEL_SHA, 'images': frames.size,
                'images_per_prediction': 1, 'test_evaluations': 0})


if __name__ == '__main__':
    run()
