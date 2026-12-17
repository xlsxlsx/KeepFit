"""Adapt the texture model to volume while holding the energy predictor fixed."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS
from .metafood3d_v2_under30_tasks import fit_task, open_predictions


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source = args.output / 'runs/texture_pooling/best.pt'
    digest = sha256(source)
    if digest != read_json(source.with_name('summary.json'))['best_checkpoint_sha256']:
        raise ValueError('Texture checkpoint changed.')
    spec = torch.load(source, map_location='cpu', weights_only=True)
    projection = torch.load(args.output / 'texture_pooling-projection.pt', map_location=device, weights_only=True)
    texture = torch.as_tensor(np.load(args.assets / 'spatial-texture.npy', allow_pickle=False), device=device)
    crop = torch.as_tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False), device=device)[..., :768]
    full = torch.as_tensor(np.load(args.assets / 'imagenet-full.npy', allow_pickle=False), device=device)
    pooled = ((texture - projection['mean']) / projection['std']) @ projection['basis']
    rgb = unit_chunks(torch.cat((crop, pooled, full), -1)).flatten(0, 1)
    outline = torch.as_tensor(foreground_cache(data, args.output), device=device).flatten(0, 1)
    y = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    labels = torch.as_tensor(data.classes, device=device)
    base_file = args.output / 'runs/texture_volume_and_full_energy/validation-rgb-predictions.csv'
    baseline = open_predictions(base_file, data)
    fit_args = argparse.Namespace(epochs=args.epochs, output=args.output / 'texture-volume')
    row, volume = fit_task(fit_args, data, (rgb, outline, y, labels), spec['head'], baseline, 0, device, digest)
    row['arm'] = 'texture_volume_rebalance'
    row['run_directory'] = 'texture-volume/runs/volume_only_rebalance'
    cases = [row]
    if row['validation']['selection_score'] > GATE:
        scale = open_predictions(args.output / 'runs/deeper_scale_head/validation-rgb-predictions.csv', data)
        hybrid = np.stack(((volume + scale[..., 0]) / 2, baseline[..., 1]), -1)
        name = 'rebalanced_volume_blend'
        path = args.output / 'runs' / name
        path.mkdir(parents=True, exist_ok=True)
        save_predictions(path / 'validation-rgb-predictions.csv', data, hybrid, data.val)
        cases.append({'arm': name, 'validation': metrics(data, hybrid, data.val)})
    atomic_json(args.output / 'volume-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': cases,
                'source_sha256': sha256(Path(__file__)), 'reference_predictions_sha256': sha256(base_file)})
    for case in cases:
        print(f"{case['arm']} score {case['validation']['selection_score']:.6f}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
