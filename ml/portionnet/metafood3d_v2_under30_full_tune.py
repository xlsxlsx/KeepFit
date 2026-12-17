"""Test a complete crop-encoder fine-tune after the scale head is rebalanced."""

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
    encoder_path = args.output / 'runs/spatial_crop_deeper/best.pt'
    head_path = args.output / 'runs/deeper_scale_head/best.pt'
    hashes = {p.parent.name: sha256(p) for p in (encoder_path, head_path)}
    for path in (encoder_path, head_path):
        if hashes[path.parent.name] != read_json(path.with_name('summary.json'))['best_checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed for {path.parent.name}.')
    head_state = torch.load(head_path, map_location='cpu', weights_only=True)['head']
    head = PortionExperts(head_state['shape_mean'], head_state['shape_std'], head_state['prior'], 0.).to(device)
    head.load_state_dict(head_state)
    for branch in (head.amount, head.outline, head.full_frame):
        branch.requires_grad_(False)
    projection = args.output / 'spatial-projection.pt'
    hybrid, full = feature_inputs(data, args.assets, device, projection)
    ref = torch.as_tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False), device=device)
    crops = torch.from_numpy(np.load(args.assets / 'native-crops.npy', mmap_mode='c', allow_pickle=False)).to(device)
    weights = {name: WEIGHTS / Path(weight.url).name for name, weight in BACKBONES.items()}
    encoder = CropWithSpatialContext(weights, crops, hybrid[:, 768:], ref.flatten(0, 1)[:, 768:]).to(device)
    encoder.load_state_dict(torch.load(encoder_path, map_location='cpu', weights_only=True)['encoder'])
    encoder.requires_grad_(True)
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    images = torch.arange(len(crops), device=device)
    val = torch.as_tensor(data.val, device=device)
    views = (val[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    initial, _ = evaluate(data, head, encoder, images, full, shape.flatten(0, 1), views, labels, args.batch_size)
    previous = read_json(head_path.with_name('summary.json'))
    if abs(initial['selection_score'] - previous['validation']['selection_score']) > 3e-6:
        raise ValueError('The rebalanced model failed RGB replay before full fine-tuning.')
    print(f"Replayed seed-7 model at {initial['selection_score']:.6f} for complete crop fine-tuning.", flush=True)
    config = {'seed': SCREEN_SEED, 'threshold': GATE, 'dataset_fingerprint': data.fingerprint,
              'encoder_train_scope': 'all crop ViT and ResNet parameters', 'head_train_scope': 'appearance and density',
              'parent_checkpoints': hashes, 'source_sha256': sha256(Path(__file__)), 'projection_sha256': sha256(projection),
              'initial_validation': initial}
    best = train(data, args, device, 'spatial_crop_full_tune', head, encoder, (images, full, labels), shape,
                 targets, config, args.epochs, args.batch_size)
    atomic_json(args.output / 'full-tune-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': [best]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=48)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.batch_size % 2:
        parser.error('Use positive epochs and a positive even batch size.')
    run(args)
