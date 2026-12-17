"""Encode paired same-photo exposure and white-balance controls."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase8_occlusion as original
from .common import atomic_json, sha256


OUTPUT = Path('research/portionnet/metafood3d-v2-phase11-photo-v1')
LIGHT = {'original': (1., (1., 1., 1.)), 'dim': (1.55, (.8, .8, .8)),
         'bright': (.68, (1., 1., 1.)), 'warm': (1.05, (1.23, .95, .67)),
         'cool-dark': (1.32, (.59, .77, .98))}
SEEN = ('dim', 'bright', 'warm')
SHIFTS = (*SEEN, 'cool-dark')


def rendering(pixels, condition, normalize):
    gamma, gain = LIGHT[condition]
    mask = pixels.max(-1) > 2
    colors = np.clip((pixels[mask].astype(np.float32) / 255.) ** gamma * np.asarray(gain, dtype=np.float32), 0., 1.)
    if normalize:
        luma = np.sum(colors * np.asarray((.2126, .7152, .0722), dtype=np.float32), axis=1)
        level = np.quantile(luma, .8)
        colors = np.minimum(colors * np.clip(.60 / max(level, .02), .4, 3.), 1.)
    result = np.zeros_like(pixels)
    result[mask] = np.maximum(np.rint(colors * 255.), 3.).astype(np.uint8)
    return result


def frames_for(data, side):
    return original.train_indices(data)[1] if side == 'train' else data.view_indices[data.val]


def arms_for(side):
    normal = ('original',) if side == 'train' else tuple(LIGHT)
    return (*(SEEN if side == 'train' else SHIFTS), *[f'normalize-{name}' for name in normal])


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    data = original.Development.load(original.uni.common.PREPARED)
    if sha256(original.dino_paths.CHECKPOINT) != original.dino.HF_SHA:
        raise ValueError('Pinned DINOv2 weights changed.')
    gpu = torch.device('cuda')
    model = original.dino.load_model(original.dino_paths.CHECKPOINT, original.dino_paths.SOURCE, gpu, torch.bfloat16)
    center = torch.tensor([.485, .456, .406], device=gpu)[None, :, None, None]
    width = torch.tensor([.229, .224, .225], device=gpu)[None, :, None, None]
    raw = data.rgb_cache()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for side in ('train', 'dev'):
        path = OUTPUT / f'{side}-features.npz'
        if path.exists():
            raise FileExistsError(path)
        frames = frames_for(data, side)
        arms = arms_for(side)
        indices = frames.ravel()
        step = 40 // len(arms)
        values = np.empty((len(indices), len(arms), original.dino.DIMENSION), dtype=np.float32)
        for start in range(0, len(indices), step):
            stop = min(start + step, len(indices))
            pictures = np.stack([rendering(rgb, name.removeprefix('normalize-'), name.startswith('normalize-'))
                                 for rgb in raw[indices[start:stop]] for name in arms])
            pixels = torch.from_numpy(pictures).to(gpu).permute(0, 3, 1, 2)
            encoded = model.forward_features(((pixels.float() / 255. - center) / width).to(torch.bfloat16))
            values[start:stop] = encoded['x_norm_clstoken'].float().cpu().numpy().reshape(stop - start, len(arms), -1)
            if stop == len(indices) or stop % (step * 50) == 0:
                print(f'{side}: {stop}/{len(indices)} pictures, {len(arms)} lighting conditions.', flush=True)
        np.savez_compressed(path, frames=frames, arms=np.asarray(arms), features=values.reshape(*frames.shape, len(arms), -1))
        atomic_json(path.with_suffix('.json'), {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                    'weights_sha256': original.dino.HF_SHA, 'feature_sha256': sha256(path), 'frames': frames.size,
                    'conditions': list(arms), 'test_evaluations': 0})


if __name__ == '__main__':
    run()
