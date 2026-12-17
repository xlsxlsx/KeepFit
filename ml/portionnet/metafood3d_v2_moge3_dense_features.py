"""Measure the official MoGe-3 ViT-L dense estimate before sparse refinement."""

import argparse
from pathlib import Path
import sys

import torch

from . import metafood3d_v2_moge_features as geometry
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/metafood3d-v2-moge3-dense-v1')
WEIGHTS = Path('models/portionnet/pretrained/moge-3-vitl.pt')
WEIGHT_SHA256 = '9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925'
OFFICIAL_REVISION = '184008f877d7ad1ad4c2cd2182a9bd1f63d0e5be'


def load_dense_model(weights, dependencies, device):
    for relative in ('deps', 'hub-deps', f'src/MoGe-{geometry.MOGE_REVISION}', f'src/utils3d-{geometry.UTILS_REVISION}'):
        sys.path.insert(0, str((dependencies / relative).resolve()))
    from moge.model.v2 import MoGeModel

    checkpoint = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
    config = checkpoint['model_config'].copy()
    config.pop('refiner')
    config.pop('refiner_depth_resolution')
    config['remap_output'] = 'exp'
    tensors = checkpoint['model']
    dense = {key: value for key, value in tensors.items() if not key.startswith('refiner.')}
    if len(tensors) != 607 or len(dense) != 521:
        raise ValueError('The original dense/sparse tensor split does not match the official checkpoint.')
    model = MoGeModel(**config)
    model.load_state_dict(dense, strict=True, assign=True)
    model.enable_pytorch_native_sdpa()
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=geometry.PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--dependencies', type=Path, default=geometry.DEPENDENCIES)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--tokens', type=int, default=1225)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    checksum = sha256(args.weights)
    if checksum != WEIGHT_SHA256:
        raise ValueError('The MoGe-3 checkpoint does not match its official SHA-256.')
    args.output.mkdir(parents=True, exist_ok=True)
    contract = args.output / 'dense-extraction.json'
    options = {'weights_sha256': checksum, 'weights_release': OFFICIAL_REVISION, 'num_tokens': args.tokens,
               'limit': args.limit, 'dense_tensors': 521, 'sparse_tensors_excluded': 86, 'refine_steps': 0,
               'source_sha256': sha256(Path(__file__)), 'device': args.device, 'images_per_prediction': 1,
               'shared_dense_source_revision': geometry.MOGE_REVISION}
    has_features = any(args.output.glob('moge-features*.npy'))
    if contract.exists() and read_json(contract) != options and has_features:
        raise ValueError('The previous dense feature extraction used a different configuration.')
    atomic_json(contract, options)
    previous = geometry.WEIGHT_HASH, geometry.load_model
    try:
        geometry.WEIGHT_HASH, geometry.load_model = WEIGHT_SHA256, load_dense_model
        geometry.run(args)
    finally:
        geometry.WEIGHT_HASH, geometry.load_model = previous


if __name__ == '__main__':
    main()
