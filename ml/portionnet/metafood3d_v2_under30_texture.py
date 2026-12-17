"""Test whether local food texture is more informative than the whole silhouette."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache, mean_and_std
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_nutrient import class_prior, train, training_mass
from .metafood3d_v2_under30_rgb import ASSETS
from .metafood3d_v2_under30_spatial import SAM_ASSETS, dependencies, foreground_pool


def texture_weights(rgb):
    support = (rgb.amax(1, keepdim=True) > 2 / 255).float()
    luma = rgb[:, :1] * .30 + rgb[:, 1:2] * .59 + rgb[:, 2:] * .11
    background_edge = F.avg_pool2d(support, 7, stride=1, padding=3) > .9
    local = F.avg_pool2d(luma, 9, stride=1, padding=4)
    variance = F.avg_pool2d(luma.square(), 9, stride=1, padding=4) - local.square()
    chroma = rgb.amax(1, keepdim=True) - rgb.amin(1, keepdim=True)
    energy = (variance.clamp_min(0).sqrt() + .16 * chroma).square()
    energy = energy * background_edge * support
    return (.035 * support + energy / energy.amax((2, 3), keepdim=True).clamp_min(.001)).clamp_max(1)


@torch.inference_mode()
def texture_cache(data, assets, device):
    path = assets / 'spatial-texture.npy'
    stamp = path.with_suffix('.json')
    saved = SAM_ASSETS / 'sam2.1_hiera_tiny.pt'
    if sha256(saved) != read_json(SAM_ASSETS / 'sources.json')['checkpoint_sha256']:
        raise ValueError('Expected the pinned SAM2.1 weights.')
    input_path = assets / 'native-crops.npy'
    config = {'dataset_fingerprint': data.fingerprint, 'crops_sha256': sha256(input_path), 'sam_sha256': sha256(saved),
              'source_sha256': sha256(Path(__file__))}
    if path.exists() and stamp.exists() and read_json(stamp) == config:
        return np.load(path, allow_pickle=False)
    _, predictor = dependencies()
    net = predictor.model.image_encoder.eval()
    pixels = np.load(input_path, mmap_mode='r', allow_pickle=False)
    output = np.empty((len(pixels), 1280), np.float32)
    mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    for start in range(0, len(pixels), 48):
        rgb = torch.from_numpy(pixels[start:start + 48].copy()).to(device).permute(0, 3, 1, 2).float() / 255
        weight = texture_weights(rgb)
        normalized = (rgb - mean) / std
        image = F.interpolate(normalized, size=(256, 256), mode='bilinear', align_corners=False)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            maps = net(image)['backbone_fpn']
        first, second, last = [foreground_pool(feature, weight) for feature in maps]
        features = torch.cat([first[0], second[0], *last], -1)
        if not torch.isfinite(features).all():
            raise ValueError('Invalid texture-weighted feature.')
        output[start:start + len(rgb)] = features.cpu().numpy()
        if start % 1536 == 0:
            print(f'Texture-weighted crop features {start + len(rgb)}/{len(pixels)}.', flush=True)
    temp = path.with_suffix('.tmp.npy')
    output = output.reshape(len(data.objects), VIEWS, -1)
    np.save(temp, output, allow_pickle=False)
    temp.replace(path)
    atomic_json(stamp, config)
    return output


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    spatial_texture = torch.as_tensor(texture_cache(data, args.assets, device), device=device)
    sam_global = torch.as_tensor(np.load(args.assets / 'sam-crop.npy', allow_pickle=False), device=device)
    crop, full = [torch.as_tensor(np.load(args.assets / f'imagenet-{view}.npy', allow_pickle=False), device=device)
                  for view in ('crop', 'full')]
    full = full.flatten(0, 1)
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    shape_mean, shape_std = mean_and_std(shape[data.train])
    prior = class_prior(labels, targets, shape, data.train, len(data.labels))
    config = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'gate': GATE,
              'source_sha256': sha256(Path(__file__)), 'texture_cache_sha256': sha256(args.assets / 'spatial-texture.npy')}
    records = []
    for name, tensor in (('texture_pooling', spatial_texture), ('global_and_texture_pooling', .5 * (spatial_texture + sam_global))):
        mean, spread = mean_and_std(tensor[data.train])
        values = (tensor - mean) / spread
        training = values[data.train].flatten(0, 1)
        _, components = torch.linalg.eigh(training.T @ training / len(training))
        projection = components[:, -512:].contiguous()
        source = args.output / f'{name}-projection.pt'
        atomic_checkpoint(source, {'mean': mean.cpu(), 'std': spread.cpu(), 'basis': projection.cpu()})
        rgb = torch.cat([crop[..., :768], values @ projection], -1).flatten(0, 1)
        seed_everything(SCREEN_SEED)
        head = PortionExperts(shape_mean, shape_std, prior, 0.).to(device)
        record = train(data, args, device, name, head, None, (rgb, full, labels), shape, targets,
                       {**config, 'projection_sha256': sha256(source)}, args.epochs, 128)
        records.append(record)
        if record['validation']['selection_score'] <= GATE:
            break
    atomic_json(args.output / 'texture-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': records})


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
