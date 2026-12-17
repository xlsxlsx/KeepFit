"""Extract OpenAI CLIP ViT-B/16 image embeddings from the original single RGB."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED, load_index
from .metafood3d_v2_under30 import VIEWS
from .metafood3d_v2_under30_rgb import ASSETS, SIZE


OUTPUT = Path('research/portionnet/metafood3d-v2-clip-b16-v1')
WEIGHTS = Path('models/portionnet/pretrained/clip-openai-vit-b16.pt')
PUBLIC_SHA = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
PUBLIC_URL = f'https://openaipublic.azureedge.net/clip/models/{PUBLIC_SHA}/ViT-B-16.pt'
PATCH = 16


def projected_crop(visual, image, raw):
    """Replay the visual transformer and read one foreground-weighted patch mean."""
    tokens = visual.conv1(image.to(visual.conv1.weight.dtype)).flatten(2).transpose(1, 2)
    cls = visual.class_embedding.to(tokens.dtype).reshape(1, 1, -1).expand(len(tokens), 1, -1)
    tokens = torch.cat((cls, tokens), dim=1) + visual.positional_embedding.to(tokens.dtype)
    tokens = visual.ln_pre(tokens)
    tokens = visual.transformer(tokens.transpose(0, 1)).transpose(0, 1)
    cls = visual.ln_post(tokens[:, 0]) @ visual.proj
    patch = (visual.ln_post(tokens[:, 1:]) @ visual.proj).float()
    mask = F.avg_pool2d((raw.amax(1, keepdim=True) > 2).float(), PATCH, PATCH).flatten(1)
    parts = (patch * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(.01)
    return cls.float(), parts


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    if sha256(args.weights) != PUBLIC_SHA:
        raise ValueError('The CLIP checkpoint does not match the SHA-256 in OpenAI’s release.')
    device = torch.device('cuda:0')
    manifest = load_index(args.prepared)
    objects = [row for row in manifest['objects'] if row['split'] in ('train', 'val')]
    if any(len(row['views']) != VIEWS for row in objects):
        raise ValueError('The development objects do not have the original 20 RGB views.')
    indices = (np.asarray([row['first_view'] for row in objects])[:, None] + np.arange(VIEWS)).ravel()
    count = len(indices)
    indices = indices[:args.limit] if args.limit else indices

    args.output.mkdir(parents=True, exist_ok=True)
    crop_path = args.assets / 'native-crops.npy'
    crops = np.load(crop_path, mmap_mode='r', allow_pickle=False)
    full = np.load(args.prepared / 'rgb.npy', mmap_mode='r', allow_pickle=False)
    if crops.shape != (count, SIZE, SIZE, 3) or full.shape[1:] != (SIZE, SIZE, 3):
        raise ValueError('Wrong source RGB array shape.')
    protocol = {'source': sha256(Path(__file__)), 'official_checkpoint_url': PUBLIC_URL,
                'official_checkpoint_sha256': PUBLIC_SHA, 'dataset': manifest['fingerprint'],
                'crop_sha256': sha256(crop_path), 'full_rgb_sha256': manifest['cache_sha256']['rgb.npy'],
                'views': len(indices), 'test_views': 0, 'inference_images_per_row': 1,
                'features': 'OpenAI CLIP ViT-B/16 projected cls embeddings for full and crop; crop foreground-weighted projected patches'}
    record = args.output / 'clip-b16-features.json'
    archive = args.output / 'clip-b16-features.npz'
    if archive.exists() and record.exists():
        old = read_json(record)
        if old['inputs'] == protocol and old['sha256'] == sha256(archive):
            print(f'Already verified {len(indices)} RGB feature rows.', flush=True)
            return

    model = torch.jit.load(str(args.weights), map_location=device).eval()
    mean = torch.tensor([.48145466, .4578275, .40821073], device=device).reshape(1, 3, 1, 1)
    std = torch.tensor([.26862954, .26130258, .27577711], device=device).reshape(1, 3, 1, 1)
    torch.cuda.reset_peak_memory_stats(device)
    features = {}
    parts = np.empty((len(indices), 512), dtype=np.float32)
    max_replay_difference = None
    for kind, images in (('crop', crops), ('full', full)):
        table = np.empty((len(indices), 512), dtype=np.float32)
        for start in range(0, len(indices), args.batch):
            stop = min(len(indices), start + args.batch)
            rgb = images[start:stop] if kind == 'crop' else images[indices[start:stop]]
            frame = torch.from_numpy(np.array(rgb, copy=True)).to(device).permute(0, 3, 1, 2)
            standardized = (frame.float() / 255 - mean) / std
            if kind == 'crop':
                encoded, local = projected_crop(model.visual, standardized, frame)
                parts[start:stop] = local.cpu().numpy()
                if start == 0:
                    official = model.encode_image(standardized).float()
                    max_replay_difference = float((encoded - official).abs().max())
                    if not torch.allclose(encoded, official, atol=.01, rtol=.003):
                        raise ValueError(f'Projected class-token replay differs from official CLIP by {max_replay_difference:.6g}.')
                    print(f'CLIP visual class replay maximum difference {max_replay_difference:.6g}.', flush=True)
            else:
                encoded = model.encode_image(standardized).float()
            table[start:stop] = encoded.cpu().numpy()
            if start == 0 or stop % 512 == 0 or stop == len(indices):
                peak = torch.cuda.max_memory_allocated(device) / 2**20
                print(f'CLIP {kind} {stop}/{len(indices)} RGB views, peak {peak:.0f} MiB.', flush=True)
        if not np.isfinite(table).all():
            raise ValueError('CLIP image features contain a nonfinite value.')
        features[kind] = table
    if not np.isfinite(parts).all():
        raise ValueError('CLIP patch features contain a nonfinite value.')
    features['parts'] = parts
    partial = archive.with_suffix('.tmp.npz')
    np.savez(partial, **features)
    partial.replace(archive)
    atomic_json(record, {'inputs': protocol, 'sha256': sha256(archive),
                        'arrays': {k: list(v.shape) for k, v in features.items()},
                        'class_replay_max_abs_diff': max_replay_difference,
                        'cuda_peak_mib': torch.cuda.max_memory_allocated(device) / 2**20})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--limit', type=int)
    run(parser.parse_args())
