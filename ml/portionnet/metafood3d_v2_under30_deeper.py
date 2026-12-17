"""Extend RGB fine-tuning to additional crop encoder blocks on seed 7."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30_crop_tune import CropWithSpatialContext
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_nutrient import evaluate, train, training_mass
from .metafood3d_v2_under30_refine import feature_inputs
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parent = args.output / 'runs/spatial_crop_tuned/best.pt'
    previous = read_json(parent.with_name('summary.json'))
    digest = sha256(parent)
    if digest != previous['best_checkpoint_sha256']:
        raise ValueError('Parent checkpoint does not match the selected short fine-tune.')
    state = torch.load(parent, map_location='cpu', weights_only=True)
    weights = state['head']
    head = PortionExperts(weights['shape_mean'], weights['shape_std'], weights['prior'], 0.).to(device)
    head.load_state_dict(weights)
    head.amount.requires_grad_(False)
    head.outline.requires_grad_(False)
    head.full_frame.requires_grad_(False)
    projection = args.output / 'spatial-projection.pt'
    learned, full = feature_inputs(data, args.assets, device, projection)
    reference = torch.as_tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False), device=device)
    source = args.assets / 'native-crops.npy'
    pixels = torch.from_numpy(np.load(source, mmap_mode='c', allow_pickle=False)).to(device)
    checkpoints = {name: WEIGHTS / Path(weight.url).name for name, weight in BACKBONES.items()}
    encoder = CropWithSpatialContext(checkpoints, pixels, learned[:, 768:], reference.flatten(0, 1)[:, 768:]).to(device)
    encoder.load_state_dict(state['encoder'])
    del state
    encoder.vit.encoder.layers[-6:].requires_grad_(True)
    encoder.resnet.layer3.requires_grad_(True)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    indices = torch.arange(len(pixels), device=device)
    query = torch.as_tensor(data.val, device=device)
    views = (query[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    initial, _ = evaluate(data, head, encoder, indices, full, shape.flatten(0, 1), views, labels, 48)
    if abs(initial['selection_score'] - previous['validation']['selection_score']) > 2e-6:
        raise ValueError('Parent fine-tune failed an independent replay before continuation.')
    print(f"Replayed seed-7 crop state at {initial['selection_score']:.6f}.", flush=True)
    config = {'seed': SCREEN_SEED, 'threshold': GATE, 'dataset_fingerprint': data.fingerprint,
              'parent_sha256': digest, 'source_sha256': sha256(Path(__file__)),
              'projection_sha256': sha256(projection), 'initial_validation': initial,
              'additional_trainable_layers': 'ViT blocks 6 through 9 and ResNet layer3'}
    result = train(data, args, device, 'spatial_crop_deeper', head, encoder, (indices, full, labels), shape, targets,
                   config, args.epochs, 48)
    atomic_json(args.output / 'deeper-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': [result]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=18)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
