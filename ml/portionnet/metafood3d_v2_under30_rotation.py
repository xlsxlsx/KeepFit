"""Average crop features across in-plane rotations of the same input photograph."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache, mean_and_std
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_nutrient import CropEncoder, class_prior, train, training_mass
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS
from .metafood3d_v2_under30_spatial import SAM_ASSETS, dependencies, foreground_pool


@torch.inference_mode()
def extract_rotated(data, assets, device):
    path = assets / 'rotation-crops.npy'
    stamp_path = path.with_suffix('.json')
    pixels_path = assets / 'native-crops.npy'
    checkpoint = SAM_ASSETS / 'sam2.1_hiera_tiny.pt'
    weights = {name: WEIGHTS / Path(weight.url).name for name, weight in BACKBONES.items()}
    provenance = {'dataset_fingerprint': data.fingerprint, 'crops_sha256': sha256(pixels_path),
                  'sam_sha256': sha256(checkpoint), 'vit_sha256': sha256(weights['vit']),
                  'source_sha256': sha256(Path(__file__)), 'rotations': [0, 90, 180, 270]}
    if path.exists() and stamp_path.exists() and read_json(stamp_path) == provenance:
        return np.load(path, allow_pickle=False)
    if read_json(SAM_ASSETS / 'sources.json')['checkpoint_sha256'] != provenance['sam_sha256']:
        raise ValueError('Unexpected spatial checkpoint.')
    _, predictor = dependencies()
    features = predictor.model.image_encoder.eval()
    vit = CropEncoder(weights).to(device).eval().vit
    pixels = np.load(pixels_path, mmap_mode='r', allow_pickle=False)
    output = np.empty((len(pixels), 2048), np.float32)
    mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    for start in range(0, len(pixels), 48):
        batch = torch.from_numpy(pixels[start:start + 48].copy()).to(device).permute(0, 3, 1, 2)
        values = []
        for turn in range(4):
            rgb = batch.rot90(turn, (2, 3))
            mask = rgb.amax(1, keepdim=True) > 2
            image = (rgb.float() / 255 - mean) / std
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                appearance = vit(image).float()
                spatial = features(F.interpolate(image, size=(256, 256), mode='bilinear', align_corners=False))
            first, second, final = [foreground_pool(layer, mask) for layer in spatial['backbone_fpn']]
            values.append(torch.cat((appearance, first[0], second[0], *final), -1))
        output[start:start + len(batch)] = torch.stack(values).mean(0).cpu().numpy()
        if start % 1536 == 0:
            print(f'Rotation features {start + len(batch)}/{len(pixels)} views.', flush=True)
    tmp = path.with_suffix('.tmp.npy')
    output = output.reshape(len(data.objects), VIEWS, -1)
    np.save(tmp, output, allow_pickle=False)
    tmp.replace(path)
    atomic_json(stamp_path, provenance)
    return output


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rotated = torch.as_tensor(extract_rotated(data, args.assets, device), device=device)
    sam = rotated[..., 768:]
    mean, std = mean_and_std(sam[data.train])
    x = (sam - mean) / std
    train_x = x[data.train].flatten(0, 1)
    _, basis = torch.linalg.eigh(train_x.T @ train_x / len(train_x))
    basis = basis[:, -512:].contiguous()
    path = args.output / 'rotation-projection.pt'
    atomic_checkpoint(path, {'mean': mean.cpu(), 'std': std.cpu(), 'basis': basis.cpu()})
    crop = torch.cat([rotated[..., :768], x @ basis], -1).flatten(0, 1)
    full = torch.as_tensor(np.load(args.assets / 'imagenet-full.npy', allow_pickle=False), device=device).flatten(0, 1)
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    shape_mean, shape_std = mean_and_std(shape[data.train])
    prior = class_prior(labels, targets, shape, data.train, len(data.labels))
    seed_everything(SCREEN_SEED)
    head = PortionExperts(shape_mean, shape_std, prior, 0.).to(device)
    config = {'seed': SCREEN_SEED, 'gate': GATE, 'dataset_fingerprint': data.fingerprint,
              'source_sha256': sha256(Path(__file__)), 'rotation_features_sha256': sha256(args.assets / 'rotation-crops.npy'),
              'rotation_projection_sha256': sha256(path), 'views_per_prediction': 1}
    record = train(data, args, device, 'rotated_crop_features', head, None, (crop, full, labels), shape,
                   targets, config, args.epochs, 128)
    atomic_json(args.output / 'rotation-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': [record]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
