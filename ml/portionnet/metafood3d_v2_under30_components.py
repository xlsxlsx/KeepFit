"""Test physical mass and energy-density components from compatible RGB models."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import metrics, save_predictions
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_rebalance import crop_embeddings
from .metafood3d_v2_under30_rgb import ASSETS


@torch.inference_mode()
def predict(head, crop, full, shape, query, device):
    expert = PortionExperts(head['shape_mean'], head['shape_std'], head['prior'], 0.).to(device).eval()
    expert.load_state_dict(head)
    results = []
    for selected in query.split(48):
        rgb = unit_chunks(torch.cat((crop[selected], full[selected]), -1))
        _, output = expert(rgb, shape[selected])
        results.append(output.exp().cpu())
    return torch.cat(results).numpy().reshape(len(query) // VIEWS, VIEWS, 4)


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device).flatten(0, 1)
    objects = torch.as_tensor(data.val, device=device)
    query = (objects[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    checkpoint = {name: args.output / 'runs' / name / 'best.pt'
                  for name in ('spatial_crop_full_tune', 'deeper_scale_head', 'texture_pooling')}
    reference = args.output / 'runs/spatial_crop_deeper/best.pt'
    projection = args.output / 'spatial-projection.pt'
    outputs = {}
    for name, path in checkpoint.items():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        summary = read_json(path.with_name('summary.json'))
        if sha256(path) != summary['best_checkpoint_sha256']:
            raise ValueError(f'Unrecognized checkpoint for {name}.')
        if name == 'texture_pooling':
            projected = torch.load(args.output / 'texture_pooling-projection.pt', map_location=device, weights_only=True)
            views = torch.as_tensor(np.load(args.assets / 'spatial-texture.npy', allow_pickle=False), device=device)
            crops = torch.as_tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False), device=device)
            full = torch.as_tensor(np.load(args.assets / 'imagenet-full.npy', allow_pickle=False), device=device).flatten(0, 1)
            projected_sam = ((views - projected['mean']) / projected['std']) @ projected['basis']
            crop = torch.cat((crops[..., :768], projected_sam), -1).flatten(0, 1)
        else:
            encoder = saved['encoder'] if saved.get('encoder') is not None else torch.load(
                reference, map_location='cpu', weights_only=True)['encoder']
            crop, full = crop_embeddings(args, data, device, projection, encoder)
        values = predict(saved['head'], crop, full, shape, query, device)
        observed = metrics(data, values[..., :2], data.val)
        if abs(observed['selection_score'] - summary['validation']['selection_score']) > 3e-6:
            raise ValueError(f'Saved checkpoint prediction does not replay for {name}.')
        outputs[name] = values
    high, scale, texture = [outputs[name] for name in ('spatial_crop_full_tune', 'deeper_scale_head', 'texture_pooling')]
    cases = {
        'texture_mass_full_density': (texture[..., 0], texture[..., 2] * high[..., 3]),
        'scale_mass_full_density': (texture[..., 0], scale[..., 2] * high[..., 3]),
        'average_mass_full_density': ((texture[..., 0] + scale[..., 0]) / 2,
                                      (high[..., 2] + scale[..., 2] + texture[..., 2]) / 3 * high[..., 3]),
        'average_volume_full_energy': ((texture[..., 0] + scale[..., 0]) / 2, high[..., 1]),
    }
    result = []
    for name, values in cases.items():
        pred = np.stack(values, -1)
        score = metrics(data, pred, data.val)
        path = args.output / 'runs' / name
        path.mkdir(parents=True, exist_ok=True)
        save_predictions(path / 'validation-rgb-predictions.csv', data, pred, data.val)
        result.append({'arm': name, 'validation': score})
        print(f"{name} score {score['selection_score']:.6f}.", flush=True)
    atomic_json(args.output / 'components-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': result,
                'source_weights': {k: sha256(v) for k, v in checkpoint.items()}, 'source_sha256': sha256(Path(__file__))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
