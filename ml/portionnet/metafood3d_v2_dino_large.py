"""Extract official DINOv2 ViT-L/14 features from one RGB per prediction."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED, load_index
from .metafood3d_v2_moge_features import DEPENDENCIES, MOGE_REVISION
from .metafood3d_v2_under30 import VIEWS
from .metafood3d_v2_under30_rgb import ASSETS, SIZE


OUTPUT = Path('research/portionnet/metafood3d-v2-dino-large-v1')
WEIGHTS = Path('models/portionnet/pretrained/dinov2_vitl14_pretrain.pth')
OFFICIAL_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth'
HF_URL = 'https://huggingface.co/facebook/dinov2-large/resolve/260875d/pytorch_model.bin'
HF_SHA = '8320e4778a7f8850d10f30d97e9138438e1851af1576fea789c43746140cc655'
DIMENSION, PATCH = 1024, 14
GROUPS = {'crop': ('crop', 'parts'), 'full': ('full',)}


def remap_huggingface(state):
    keys = {'cls_token': 'embeddings.cls_token', 'mask_token': 'embeddings.mask_token',
            'pos_embed': 'embeddings.position_embeddings'}
    for field in ('weight', 'bias'):
        keys[f'patch_embed.proj.{field}'] = f'embeddings.patch_embeddings.projection.{field}'
        keys[f'norm.{field}'] = f'layernorm.{field}'
    for index in range(24):
        dst, src = f'blocks.{index}', f'encoder.layer.{index}'
        for field in ('weight', 'bias'):
            for layer in ('norm1', 'norm2', 'mlp.fc1', 'mlp.fc2'):
                keys[f'{dst}.{layer}.{field}'] = f'{src}.{layer}.{field}'
            keys[f'{dst}.attn.proj.{field}'] = f'{src}.attention.output.dense.{field}'
        for layer in (1, 2):
            keys[f'{dst}.ls{layer}.gamma'] = f'{src}.layer_scale{layer}.lambda1'
    converted = {dst: state[src] for dst, src in keys.items()}
    converted['mask_token'] = converted['mask_token'].reshape(1, DIMENSION)
    for index in range(24):
        source = f'encoder.layer.{index}.attention.attention'
        for field in ('weight', 'bias'):
            converted[f'blocks.{index}.attn.qkv.{field}'] = torch.cat(
                [state[f'{source}.{projection}.{field}'] for projection in ('query', 'key', 'value')])
    return converted


def load_model(weights, source, device, dtype):
    sys.path.insert(0, str(source.resolve()))
    from moge.model.dinov2.hub.backbones import dinov2_vitl14
    from moge.model.utils import wrap_dinov2_attention_with_sdpa

    state = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
    if 'embeddings.cls_token' in state:
        state = remap_huggingface(state)
    with torch.device('meta'):
        model = dinov2_vitl14(pretrained=False, drop_path_uniform=True)
    model.load_state_dict(state, strict=True, assign=True)
    for block in model.blocks:
        wrap_dinov2_attention_with_sdpa(block.attn)
    return model.requires_grad_(False).eval().to(device, dtype=dtype)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    manifest = load_index(args.prepared)
    objects = [row for row in manifest['objects'] if row['split'] in ('train', 'val')]
    if any(len(row['views']) != VIEWS for row in objects):
        raise ValueError('The single-view cache requires the original twenty RGB identities per object.')
    indices = (np.asarray([row['first_view'] for row in objects])[:, None] + np.arange(VIEWS)).ravel()
    total = len(indices)
    if args.limit:
        indices = indices[:args.limit]

    args.output.mkdir(parents=True, exist_ok=True)
    crop_path = args.assets / 'native-crops.npy'
    crops = np.load(crop_path, mmap_mode='r', allow_pickle=False)
    full = np.load(args.prepared / 'rgb.npy', mmap_mode='r', allow_pickle=False)
    if crops.shape != (total, SIZE, SIZE, 3) or full.shape[1:] != (SIZE, SIZE, 3):
        raise ValueError('The crop and full caches must both contain original 224-pixel views.')
    source_root = args.source / 'moge/model/dinov2'
    checkpoint_hash = sha256(args.weights)
    specified_hf = args.weights.suffix == '.bin'
    if specified_hf and checkpoint_hash != HF_SHA:
        raise ValueError('The PyTorch model export does not match the Meta/Hugging Face SHA-256.')
    protocol = {'source': sha256(Path(__file__)), 'official_checkpoint_url': HF_URL if specified_hf else OFFICIAL_URL,
                'official_checkpoint_sha256': checkpoint_hash, 'official_checkpoint_bytes': args.weights.stat().st_size,
                'moge_snapshot_with_meta_dinov2_source': MOGE_REVISION,
                'dino_source_sha256': sha256(source_root / 'models/vision_transformer.py'),
                'dataset': manifest['fingerprint'], 'crop_sha256': sha256(crop_path),
                'full_rgb_sha256': manifest['cache_sha256']['rgb.npy'], 'views': len(indices), 'test_views': 0,
                'inference_images_per_row': 1, 'precision': str(dtype),
                'features': 'DINOv2-L native cls tokens for crop and full; foreground-weighted patch mean for crop'}
    protocol_path = args.output / 'protocol.json'
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError('Output path already contains a different extraction protocol.')
    atomic_json(protocol_path, protocol)

    archive = args.output / 'dinov2-large-features.npz'
    summary_path = args.output / 'dinov2-large-features.json'
    if archive.exists() and summary_path.exists():
        summary = read_json(summary_path)
        if summary['inputs'] == protocol and summary['sha256'] == sha256(archive):
            print(f'Already verified {len(indices)} single-image rows.', flush=True)
            return

    progress_path = args.output / 'progress.json'
    progress = read_json(progress_path) if progress_path.exists() else {k: 0 for k in GROUPS}
    features = {}
    for group, names in GROUPS.items():
        for name in names:
            staging = args.output / f'{name}.npy'
            if progress[group] and not staging.exists():
                raise ValueError(f'Checkpointed group {group} is missing its {name} array.')
            array = np.lib.format.open_memmap(staging, mode='r+' if staging.exists() else 'w+',
                                              dtype=np.float32, shape=(len(indices), DIMENSION))
            if array.dtype != np.float32 or array.shape != (len(indices), DIMENSION):
                raise ValueError(f'Feature staging shape or dtype differs: {staging.name}.')
            features[name] = array

    model = load_model(args.weights, args.source, device, dtype)
    mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    scale = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    for group, names in GROUPS.items():
        saved = progress[group]
        for start in range(saved, len(indices), args.batch):
            stop = min(start + args.batch, len(indices))
            image = crops[start:stop] if group == 'crop' else full[indices[start:stop]]
            pixels = torch.from_numpy(np.array(image, copy=True)).to(device).permute(0, 3, 1, 2)
            rgb = ((pixels.float() / 255 - mean) / scale).to(dtype)
            outputs = model.forward_features(rgb)
            features[group][start:stop] = outputs['x_norm_clstoken'].float().cpu().numpy()
            if group == 'crop':
                valid = (pixels.amax(1, keepdim=True) > 2).float()
                area = F.avg_pool2d(valid, PATCH, PATCH).flatten(1)
                tokens = outputs['x_norm_patchtokens'].float()
                pooled = (tokens * area.unsqueeze(-1)).sum(1) / area.sum(1, keepdim=True).clamp_min(.01)
                features['parts'][start:stop] = pooled.cpu().numpy()
            if stop == len(indices) or start == saved or stop - saved >= 512:
                for name in names:
                    features[name].flush()
                saved = progress[group] = stop
                atomic_json(progress_path, progress)
                allocated = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0
                print(f'DINOv2-L {group} {stop}/{len(indices)} RGB views, peak {allocated:.0f} MiB.', flush=True)
    if any(not np.isfinite(value).all() for value in features.values()):
        raise ValueError('Feature extraction produced nonfinite values.')
    stage = archive.with_suffix('.tmp.npz')
    np.savez(stage, **features)
    stage.replace(archive)
    atomic_json(summary_path, {'inputs': protocol, 'sha256': sha256(archive),
                'arrays': {name: list(x.shape) for name, x in features.items()},
                'cuda_peak_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--source', type=Path, default=DEPENDENCIES / 'src' / f'MoGe-{MOGE_REVISION}')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--limit', type=int)
    run(parser.parse_args())
