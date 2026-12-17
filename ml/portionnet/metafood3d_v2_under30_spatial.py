"""Evaluate pretrained foreground-pooled spatial features for RGB portion estimation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache, mean_and_std
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_nutrient import class_prior, train, training_mass
from .metafood3d_v2_under30_rgb import ASSETS
from .nutrition5k_sam2_foreground import ASSETS as SAM_ASSETS, dependencies


def foreground_pool(feature, support):
    mask = F.adaptive_avg_pool2d(support.float(), feature.shape[2:])
    feature = feature.float()
    normalize = mask.sum((2, 3)).clamp_min(1e-5)
    average = (feature * mask).sum((2, 3)) / normalize
    variance = ((feature - average[..., None, None]).square() * mask).sum((2, 3)) / normalize
    largest = feature.masked_fill(mask < 1e-4, -torch.inf).amax((2, 3))
    return average, variance.sqrt(), largest


@torch.inference_mode()
def spatial_cache(data, assets, device):
    path = assets / 'sam-crop.npy'
    provenance = path.with_suffix('.json')
    checkpoint = sha256(SAM_ASSETS / 'sam2.1_hiera_tiny.pt')
    if checkpoint != read_json(SAM_ASSETS / 'sources.json')['checkpoint_sha256']:
        raise ValueError('Unexpected SAM2.1 checkpoint.')
    crop = assets / 'native-crops.npy'
    config = {'fingerprint': data.fingerprint, 'crops_sha256': sha256(crop), 'sam_checkpoint_sha256': checkpoint,
              'source_sha256': sha256(Path(__file__)), 'encoder_resolution': 256}
    if path.exists() and provenance.exists() and read_json(provenance) == config:
        return np.load(path, allow_pickle=False)
    _, predictor = dependencies()
    encoder = predictor.model.image_encoder.eval()
    pixels = np.load(crop, mmap_mode='r', allow_pickle=False)
    features = np.empty((len(pixels), 1280), dtype=np.float32)
    mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    for offset in range(0, len(pixels), 48):
        index = pixels[offset:offset + 48].copy()
        rgb = torch.from_numpy(index).to(device).permute(0, 3, 1, 2)
        support = rgb.amax(1, keepdim=True) > 2
        normalized = (rgb.float() / 255 - mean) / spread
        image = F.interpolate(normalized, size=(256, 256), mode='bilinear', align_corners=False)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            maps = encoder(image)['backbone_fpn']
        first, second, final = [foreground_pool(feature, support) for feature in maps]
        pooled = torch.cat([first[0], second[0], *final], -1)
        if not torch.isfinite(pooled).all():
            raise ValueError('Invalid foreground features from spatial encoder.')
        features[offset:offset + len(index)] = pooled.cpu().numpy()
        if offset % 1536 == 0:
            print(f'Foreground-pooled spatial features {offset + len(index)}/{len(pixels)}.', flush=True)
    output = features.reshape(len(data.objects), VIEWS, -1)
    tmp = path.with_suffix('.tmp.npy')
    np.save(tmp, output, allow_pickle=False)
    tmp.replace(path)
    atomic_json(provenance, config)
    return output


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sam = torch.as_tensor(spatial_cache(data, args.assets, device), device=device)
    sam_mean, sam_std = mean_and_std(sam[data.train])
    sam = (sam - sam_mean) / sam_std
    train_sam = sam[data.train].flatten(0, 1)
    cov = train_sam.T @ train_sam / len(train_sam)
    _, components = torch.linalg.eigh(cov)
    projected = sam @ components[:, -512:]
    paths = [args.assets / f'imagenet-{view}.npy' for view in ('crop', 'full')]
    crop, full = [torch.as_tensor(np.load(p, allow_pickle=False), device=device) for p in paths]
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    shape_mean, shape_std = mean_and_std(shape[data.train])
    prior = class_prior(labels, targets, shape, data.train, len(data.labels))
    config = {'seed': SCREEN_SEED, 'gate': GATE, 'dataset_fingerprint': data.fingerprint,
              'source_sha256': sha256(Path(__file__)), 'sam_cache_sha256': sha256(args.assets / 'sam-crop.npy'),
              'features_sha256': {p.name: sha256(p) for p in paths}}
    results = []
    for name, representation in (('spatial_only_crop', sam), ('spatial_and_vit_crop', torch.cat((crop[..., :768], projected), -1))):
        seed_everything(SCREEN_SEED)
        model = PortionExperts(shape_mean, shape_std, prior, 0.).to(device)
        result = train(data, args, device, name, model, None,
                       (representation.flatten(0, 1), full.flatten(0, 1), labels), shape, targets, config, args.epochs, 128)
        results.append(result)
        if result['validation']['selection_score'] <= GATE:
            break
    atomic_json(args.output / 'spatial-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': results})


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
