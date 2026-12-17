"""Load the public DINOv2 ViT-B/14 backbone as a frozen RGB feature extractor."""

from collections import OrderedDict
from pathlib import Path
from pickle import UnpicklingError
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import torch
from torch import nn
from torch.nn import functional as F

from .common import sha256


MODEL_DIR = Path('models/portionnet/pretrained')
META_NAME = 'dinov2_vitb14_pretrain.pth'
HF_NAME = 'dinov2-base-pytorch_model.bin'
SOURCES = (
    (META_NAME, 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth', None),
    (HF_NAME, 'https://huggingface.co/facebook/dinov2-base/resolve/main/pytorch_model.bin',
     '014965d9e330e7f4bff8ddcbee9df5e4f2ca032b2f5180942a6edb454783e75d'),
)
WIDTH, HEADS, BLOCKS = 768, 12, 12
SIZE, PATCH, PRETRAIN_GRID = 224, 14, 37
SECOND_WIDTH = 512
ATTENTION_HEAD_WIDTH = WIDTH // HEADS


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x):
        return x * self.gamma


class DinoBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.attn.proj = nn.Linear(WIDTH, WIDTH)
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.mlp = nn.Sequential(OrderedDict((('fc1', nn.Linear(WIDTH, 4 * WIDTH)),
                                             ('gelu', nn.GELU()), ('fc2', nn.Linear(4 * WIDTH, WIDTH)))))
        self.ls2 = LayerScale()

    def forward(self, x):
        batch, tokens, _ = x.shape
        qkv = self.attn.qkv(self.norm1(x)).reshape(batch, tokens, 3, HEADS, ATTENTION_HEAD_WIDTH)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(q, k, v)
        x = x + self.ls1(self.attn.proj(attention.transpose(1, 2).reshape(batch, tokens, WIDTH)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DinoV2RGB(nn.Module):
    """Expose 768 class-token and 512 projected mean patch features."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Sequential(OrderedDict((('proj', nn.Conv2d(3, WIDTH, PATCH, stride=PATCH)),)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.mask_token = nn.Parameter(torch.zeros(1, WIDTH))
        self.pos_embed = nn.Parameter(torch.zeros(1, PRETRAIN_GRID ** 2 + 1, WIDTH))
        self.blocks = nn.Sequential(*(DinoBlock() for _ in range(BLOCKS)))
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)

    def prepare_inference(self, seed):
        # The official register-free model interpolates with a 0.1-patch offset.
        scale = (SIZE / PATCH + .1) / PRETRAIN_GRID
        grid = self.pos_embed.detach()[:, 1:].float().transpose(1, 2).reshape(1, WIDTH, PRETRAIN_GRID, PRETRAIN_GRID)
        pos = F.interpolate(grid, mode='bicubic', scale_factor=scale, align_corners=False, antialias=False)
        self.register_buffer('position_224', torch.cat((self.pos_embed.detach()[:, :1], pos.flatten(2).transpose(1, 2)),
                                                     dim=1), persistent=False)
        generator = torch.Generator(device='cpu').manual_seed(seed)
        projection, _ = torch.linalg.qr(torch.randn(WIDTH, SECOND_WIDTH, generator=generator), mode='reduced')
        self.register_buffer('projection', projection, persistent=False)
        self.register_buffer('rgb_mean', torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer('rgb_std', torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1), persistent=False)
        return self.eval().requires_grad_(False)

    def forward(self, crop):
        if crop.ndim != 4 or tuple(crop.shape[1:]) != (SIZE, SIZE, 3) or crop.dtype != torch.uint8:
            raise ValueError('DINOv2 expects a batch of 224x224 RGB uint8 crops')
        x = (crop.permute(0, 3, 1, 2).float() / 255 - self.rgb_mean) / self.rgb_std
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                            enabled=x.is_cuda and torch.cuda.is_bf16_supported()):
            patches = self.patch_embed(x).flatten(2).transpose(1, 2)
            tokens = torch.cat((self.cls_token.expand(len(x), -1, -1), patches), dim=1) + self.position_224
            output = self.norm(self.blocks(tokens)).float()
        return torch.cat((output[:, 0], output[:, 1:].mean(1) @ self.projection), dim=-1)


def _convert_hugging_face(state):
    keys = {'cls_token': 'embeddings.cls_token', 'mask_token': 'embeddings.mask_token',
            'pos_embed': 'embeddings.position_embeddings'}
    for field in ('weight', 'bias'):
        keys[f'patch_embed.proj.{field}'] = f'embeddings.patch_embeddings.projection.{field}'
        keys[f'norm.{field}'] = f'layernorm.{field}'
    for index in range(BLOCKS):
        dst, src = f'blocks.{index}', f'encoder.layer.{index}'
        for field in ('weight', 'bias'):
            for layer in ('norm1', 'norm2', 'mlp.fc1', 'mlp.fc2'):
                keys[f'{dst}.{layer}.{field}'] = f'{src}.{layer}.{field}'
            keys[f'{dst}.attn.proj.{field}'] = f'{src}.attention.output.dense.{field}'
        for layer in (1, 2):
            keys[f'{dst}.ls{layer}.gamma'] = f'{src}.layer_scale{layer}.lambda1'
    converted = {name: state[source] for name, source in keys.items()}
    for index in range(BLOCKS):
        for field in ('weight', 'bias'):
            source = f'encoder.layer.{index}.attention.attention'
            converted[f'blocks.{index}.attn.qkv.{field}'] = torch.cat(
                [state[f'{source}.{piece}.{field}'] for piece in ('query', 'key', 'value')])
    converted['mask_token'] = converted['mask_token'].reshape(1, WIDTH)
    return converted


def load_encoder(path, seed):
    path = Path(path)
    values = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(values, dict):
        raise ValueError('Expected the DINOv2 ViT-B/14 feature backbone state dictionary')
    if 'embeddings.cls_token' in values:
        values = _convert_hugging_face(values)
        origin = 'facebook/dinov2-base PyTorch export'
    else:
        origin = 'Meta DINOv2 native state dictionary'
    with torch.device('meta'):
        encoder = DinoV2RGB()
    encoder.load_state_dict(values, strict=True, assign=True)
    return encoder.prepare_inference(seed), origin


def acquire_encoder(directory, explicit, seed):
    """Return a verified encoder plus a record of any download attempts."""
    if explicit is not None:
        encoder, origin = load_encoder(explicit, seed)
        return encoder, {'status': 'ready', 'local_path': str(explicit.resolve()), 'sha256': sha256(explicit),
                         'format': origin, 'bytes': explicit.stat().st_size, 'attempts': []}
    attempts = []
    for filename, url, digest in SOURCES:
        path = directory / filename
        partial = None
        try:
            if not path.is_file():
                request = Request(url, headers={'User-Agent': 'KeepFit-MetaFood3D'})
                with urlopen(request, timeout=12) as response:
                    directory.mkdir(parents=True, exist_ok=True)
                    with NamedTemporaryFile(prefix=filename + '.', suffix='.part', dir=directory, delete=False) as stream:
                        partial = Path(stream.name)
                        size = 0
                        while chunk := response.read(1024 * 1024):
                            size += len(chunk)
                            if size > 400 * 1024 ** 2:
                                raise ValueError('DINOv2 response exceeds the expected ViT-B/14 size')
                            stream.write(chunk)
                target = partial
            else:
                target = path
            observed = sha256(target)
            if digest and observed != digest:
                raise ValueError('Checkpoint SHA-256 differs from the published file')
            encoder, origin = load_encoder(target, seed)
            if partial is not None:
                partial.rename(path)
            attempts.append({'url': url, 'status': 'ready', 'cached': partial is None})
            return encoder, {'status': 'ready', 'local_path': str(path.resolve()), 'sha256': observed,
                             'format': origin, 'bytes': path.stat().st_size, 'attempts': attempts}
        except (OSError, EOFError, UnpicklingError, ValueError, KeyError, RuntimeError) as exc:
            attempts.append({'url': url, 'status': 'error', 'reason': str(exc)})
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)
    return None, {'status': 'blocked', 'attempts': attempts}
