"""Fine-tune appearance cues while keeping the scale expert initialized from its best checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_nutrient import CropEncoder, evaluate, train, training_mass
from .metafood3d_v2_under30_refine import feature_inputs
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS


class CropWithSpatialContext(CropEncoder):
    def __init__(self, checkpoints, images, spatial, reference):
        super().__init__(checkpoints)
        self.register_buffer('images', images, persistent=False)
        self.register_buffer('spatial', spatial, persistent=False)
        self.register_buffer('reference', reference, persistent=False)

    def forward(self, indices):
        updated = super().forward(self.images[indices])
        # Use the frozen spatial summary with a trainable texture residual.
        correction = (updated[:, 768:] - self.reference[indices]) * .25
        return torch.cat([updated[:, :768], self.spatial[indices] + correction], -1)


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state_path = args.output / 'runs/spatial_and_vit_crop/best.pt'
    parent = read_json(state_path.with_name('summary.json'))
    if sha256(state_path) != parent['best_checkpoint_sha256']:
        raise ValueError('Parent checkpoint does not match its training record.')
    state = torch.load(state_path, map_location='cpu', weights_only=True)['head']
    head = PortionExperts(state['shape_mean'], state['shape_std'], state['prior'], 0.).to(device)
    head.load_state_dict(state)
    head.amount.requires_grad_(False)
    head.outline.requires_grad_(False)
    head.full_frame.requires_grad_(False)
    projection = args.output / 'spatial-projection.pt'
    hybrid, full = feature_inputs(data, args.assets, device, projection)
    reference = torch.as_tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False), device=device)
    crop_path = args.assets / 'native-crops.npy'
    pixels = torch.from_numpy(np.load(crop_path, mmap_mode='c', allow_pickle=False)).to(device)
    checkpoints = {name: WEIGHTS / Path(weight.url).name for name, weight in BACKBONES.items()}
    encoder = CropWithSpatialContext(checkpoints, pixels, hybrid[:, 768:], reference.flatten(0, 1)[:, 768:]).to(device)
    labels = torch.as_tensor(data.classes, device=device)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    indices = torch.arange(len(pixels), device=device)
    query = torch.as_tensor(data.val, device=device)
    views = (query[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    initial, _ = evaluate(data, head, encoder, indices, full, shape.flatten(0, 1), views, labels, 48)
    print(f"Replayed hybrid RGB score {initial['selection_score']:.6f} before the update.", flush=True)
    config = {'seed': SCREEN_SEED, 'gate': GATE, 'dataset_fingerprint': data.fingerprint,
              'head_path': str(state_path), 'parent_sha256': parent['best_checkpoint_sha256'],
              'projection_sha256': sha256(projection), 'crops_sha256': sha256(crop_path),
              'source_sha256': sha256(Path(__file__)), 'tune_mode': 'crop appearance and density branches',
              'initial_validation': initial, 'encoder_weights': {k: sha256(p) for k, p in checkpoints.items()}}
    result = train(data, args, device, 'spatial_crop_tuned', head, encoder, (indices, full, labels),
                   shape, targets, config, args.epochs, 48)
    atomic_json(args.output / 'crop-tune-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': [result]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
