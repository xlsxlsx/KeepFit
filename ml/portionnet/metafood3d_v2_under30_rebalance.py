"""Re-estimate the scale head after updating the crop encoder."""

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


@torch.inference_mode()
def crop_embeddings(args, data, device, projection, state):
    hybrid, full = feature_inputs(data, args.assets, device, projection)
    reference = torch.as_tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False), device=device)
    crop = torch.from_numpy(np.load(args.assets / 'native-crops.npy', mmap_mode='c', allow_pickle=False)).to(device)
    initial = {name: WEIGHTS / Path(weight.url).name for name, weight in BACKBONES.items()}
    model = CropWithSpatialContext(initial, crop, hybrid[:, 768:], reference.flatten(0, 1)[:, 768:]).to(device)
    model.load_state_dict(state)
    model.eval()
    rgb = torch.cat([model(selected) for selected in torch.arange(len(crop), device=device).split(48)])
    return rgb, full


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parent = args.output / 'runs/spatial_crop_deeper/best.pt'
    saved = read_json(parent.with_name('summary.json'))
    digest = sha256(parent)
    if saved['best_checkpoint_sha256'] != digest:
        raise ValueError('The deeper crop checkpoint has changed.')
    state = torch.load(parent, map_location='cpu', weights_only=True)
    head_weights = state['head']
    projection = args.output / 'spatial-projection.pt'
    crop, full = crop_embeddings(args, data, device, projection, state['encoder'])
    del state
    crop, full = crop.clone(), full.clone()
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    query = torch.as_tensor(data.val, device=device)
    views = (query[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    trials = []
    for name in ('deeper_scale_head', 'deeper_all_heads'):
        seed_everything(SCREEN_SEED)
        head = PortionExperts(head_weights['shape_mean'], head_weights['shape_std'], head_weights['prior'], 0.).to(device)
        head.load_state_dict(head_weights)
        if name == 'deeper_scale_head':
            for branch in (head.semantic, head.category, head.density):
                branch.requires_grad_(False)
        initial, _ = evaluate(data, head, None, crop, full, shape.flatten(0, 1), views, labels, 48)
        if abs(initial['selection_score'] - saved['validation']['selection_score']) > 2e-6:
            raise ValueError('Frozen embeddings do not replay the deeper crop model.')
        config = {'seed': SCREEN_SEED, 'gate': GATE, 'dataset_fingerprint': data.fingerprint,
                  'source_sha256': sha256(Path(__file__)), 'parent_sha256': digest, 'initial_validation': initial,
                  'projection_sha256': sha256(projection), 'optimizes': 'scale only' if name == 'deeper_scale_head' else 'complete head'}
        result = train(data, args, device, name, head, None, (crop, full, labels), shape, targets, config, args.epochs, 128)
        trials.append(result)
        if result['validation']['selection_score'] <= GATE:
            break
    atomic_json(args.output / 'rebalance-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': trials})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
