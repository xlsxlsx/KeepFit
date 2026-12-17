"""Extract the pinned Recipe1M-trained IR-CLIP vision encoder on original RGBs."""

import argparse
import json
from pathlib import Path
from struct import unpack

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-irclip-large-v1')
WEIGHTS = Path('models/portionnet/pretrained/irclip-large.safetensors')
CROP = Path('.cache/metafood3d-v2-break25-crop-detail/crops-336.npy')
SOURCES = Path('.cache/irclip-author')
REVISION = 'b9afc15505597035321081efb124149cef75aa86'
WEIGHT_SHA = '34ea83d5333cea16f1e67e6b72da2055dd0876a35b6536cc61489fd2c5bb629b'
WIDTH, PROJECTION, HEADS, BLOCKS, PATCH, SIZE = 1024, 768, 16, 24, 14, 336
ORDERS = {'crop': ('crop', 'parts', 'recipe_crop', 'recipe_parts'), 'full': ('full', 'recipe_full')}


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(WIDTH, WIDTH)
        self.k_proj = nn.Linear(WIDTH, WIDTH)
        self.v_proj = nn.Linear(WIDTH, WIDTH)
        self.out_proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        batch, tokens, _ = x.shape
        q, k, v = (layer(x).reshape(batch, tokens, HEADS, -1).transpose(1, 2)
                   for layer in (self.q_proj, self.k_proj, self.v_proj))
        attended = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(attended.transpose(1, 2).reshape(batch, tokens, WIDTH))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, 4096)
        self.fc2 = nn.Linear(4096, WIDTH)

    def forward(self, x):
        h = self.fc1(x)
        return self.fc2(h * (1.702 * h).sigmoid())


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(WIDTH, eps=1.e-5)
        self.layer_norm2 = nn.LayerNorm(WIDTH, eps=1.e-5)
        self.self_attn = Attention()
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class Embedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.class_embedding = nn.Parameter(torch.empty(WIDTH))
        self.patch_embedding = nn.Conv2d(3, WIDTH, PATCH, PATCH, bias=False)
        self.position_embedding = nn.Embedding((SIZE // PATCH) ** 2 + 1, WIDTH)

    def forward(self, rgb):
        patch = self.patch_embedding(rgb).flatten(2).transpose(1, 2)
        cls = self.class_embedding.expand(len(patch), 1, -1)
        return torch.cat((cls, patch), dim=1) + self.position_embedding.weight


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = Embedding()
        self.pre_layrnorm = nn.LayerNorm(WIDTH, eps=1.e-5)
        self.encoder = nn.Module()
        self.encoder.layers = nn.Sequential(*(Block() for _ in range(BLOCKS)))
        self.post_layernorm = nn.LayerNorm(WIDTH, eps=1.e-5)

    def forward(self, rgb):
        return self.post_layernorm(self.encoder.layers(self.pre_layrnorm(self.embeddings(rgb))))


class IRClipVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = Vision()
        self.visual_projection = nn.Linear(WIDTH, PROJECTION, bias=False)

    def forward(self, rgb, mask=None):
        tokens = self.vision_model(rgb)
        cls = tokens[:, 0]
        if mask is None:
            return cls.float(), self.visual_projection(cls).float()
        local = (tokens[:, 1:].float() * mask).sum(1) / mask.sum(1).clamp_min(.01)
        return cls.float(), local, self.visual_projection(cls).float(), self.visual_projection(local.to(cls.dtype)).float()


def load_vision(path, device):
    checksum = sha256(path)
    if checksum != WEIGHT_SHA:
        raise ValueError('IR-CLIP safetensors do not match the official published hash.')
    with torch.device('meta'):
        model = IRClipVision()
    expected = model.state_dict()
    tensors = {}
    with path.open('rb') as stream:
        (length,) = unpack('<Q', stream.read(8))
        if not 1 <= length <= 2 * 1024 ** 2:
            raise ValueError('Invalid safetensors header size.')
        header = json.loads(stream.read(length))
        names = {name for name in header if name.startswith(('vision_model.', 'visual_projection.'))}
        if names != set(expected):
            raise ValueError('Published vision tensor names do not match the encoder architecture.')
        for name, shape in expected.items():
            spec = header[name]
            start, stop = spec['data_offsets']
            if (spec['dtype'] != 'BF16' or shape.shape != torch.Size(spec['shape']) or stop - start != 2 * shape.numel()
                    or start < 0 or 8 + length + stop > path.stat().st_size):
                raise ValueError(f'Invalid official vision tensor {name}.')
            stream.seek(8 + length + start)
            tensors[name] = torch.frombuffer(bytearray(stream.read(stop - start)), dtype=torch.bfloat16).reshape(shape.shape)
    model.load_state_dict(tensors, strict=True, assign=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(3)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    crop = np.load(CROP, mmap_mode='r', allow_pickle=False)
    full = data.rgb_cache()
    image_ids = data.view_indices.ravel()
    if crop.shape != (len(image_ids), SIZE, SIZE, 3) or crop.dtype != np.uint8:
        raise ValueError('Native 336 crop cache does not match the original RGB frames.')
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output
    proto = {'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)), 'weights_sha256': WEIGHT_SHA,
             'weight_release': REVISION, 'views': len(image_ids), 'test_views': 0, 'inference_images_per_row': 1,
             'input_size': SIZE, 'native_crop_sha256': sha256(CROP),
             'full_rgb_sha256': read_json(data.root / 'dataset.json')['cache_sha256']['rgb.npy'],
             'author_config_sha256': sha256(SOURCES / 'config.json'),
             'author_preprocessing_sha256': sha256(SOURCES / 'preprocessor_config.json'),
             'scope': 'same-image full resized to 336 and native crop with masked patch pooling'}
    lock = out / 'protocol.json'
    if lock.exists() and read_json(lock) != proto:
        raise ValueError('IR-CLIP extraction protocol changed.')
    atomic_json(lock, proto)
    preprocess = read_json(SOURCES / 'preprocessor_config.json')
    mean = torch.tensor(preprocess['image_mean'], device=device).view(1, 3, 1, 1)
    scale = torch.tensor(preprocess['image_std'], device=device).view(1, 3, 1, 1)
    model = load_vision(args.weights, device)
    status = out / 'progress.json'
    progress = read_json(status) if status.exists() else dict.fromkeys(ORDERS, 0)
    archive = out / 'irclip-features.npz'
    result_path = archive.with_suffix('.json')
    if archive.exists() and result_path.exists():
        verified = read_json(result_path)
        if verified['sha256'] == sha256(archive) and verified['inputs'] == proto:
            print(f'Verified cached IR-CLIP features for {len(image_ids)} original RGB rows.', flush=True)
            return
    features = {}
    for group, columns in ORDERS.items():
        start = progress[group]
        for name in columns:
            path = out / f'{name}.npy'
            if start and not path.exists():
                raise ValueError('Missing partial IR-CLIP feature file for a completed batch.')
            width = PROJECTION if name.startswith('recipe_') else WIDTH
            features[name] = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+', dtype=np.float32,
                                                      shape=(len(image_ids), width))
        for offset in range(start, len(image_ids), args.batch):
            end = min(offset + args.batch, len(image_ids))
            frame = crop[offset:end] if group == 'crop' else full[image_ids[offset:end]]
            pixels = torch.from_numpy(np.array(frame, copy=True)).to(device).permute(0, 3, 1, 2).float()
            mask = None
            if group == 'full':
                pixels = F.interpolate(pixels, (SIZE, SIZE), mode='bicubic', antialias=True, align_corners=False).clamp(0, 255)
            else:
                mask = F.avg_pool2d((pixels.amax(1, keepdim=True) > 2).float(), PATCH).flatten(1).unsqueeze(2)
            standardized = ((pixels / 255. - mean) / scale).to(torch.bfloat16)
            for name, result in zip(columns, model(standardized, mask), strict=True):
                features[name][offset:end] = result.cpu().numpy()
            if end - progress[group] >= 512 or end == len(image_ids):
                for name in columns:
                    features[name].flush()
                progress[group] = end
                atomic_json(status, progress)
                print(f'IR-CLIP-L {group}: {end}/{len(image_ids)} original RGB views.', flush=True)
    if any(not np.isfinite(array).all() for array in features.values()):
        raise ValueError('IR-CLIP features contain nonfinite values.')
    temporary = archive.with_suffix('.tmp.npz')
    np.savez(temporary, **features)
    temporary.replace(archive)
    atomic_json(result_path, {'inputs': proto, 'sha256': sha256(archive),
                'arrays': {n: list(v.shape) for n, v in features.items()}, 'vision_weights': len(model.state_dict())})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=32)
    run(parser.parse_args())
