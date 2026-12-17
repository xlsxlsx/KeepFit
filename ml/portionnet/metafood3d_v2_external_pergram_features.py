"""Read a frozen Nutrition5k per-gram model from a single RGB and a crop of that RGB."""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import inception_v3

from .common import atomic_json, sha256
from .metafood3d_v2_single_structure_features import crops
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/portionnet-external-pergram-v1')
WEIGHTS = Path('.cache/nutrition5k-portion-independent/exp1.pt')
CHECKSUM = '6489b8810648fec5af639b2345fb6dab8d04d8ce9dd3dc6f3efdc20c6fb6c3f7'
RELEASE = 'https://huggingface.co/T0MYYY/nutrition5k-experiments/tree/a4b8a8b881e3ed4294a5e68265cfd80b4672b037/exp1'
CODE = 'https://github.com/T0MYYY/nutrition5k-calorie-estimation/tree/ed37fbefd5582e7963c08c2815761ab4566cd838'
TASKS = ('cal_per_g', 'fat_per_g', 'carb_per_g', 'protein_per_g')


class PerGram(nn.Module):
    def __init__(self):
        super().__init__()
        origin = inception_v3(weights=None, init_weights=False, aux_logits=False)
        ordered = ['Conv2d_1a_3x3', 'Conv2d_2a_3x3', 'Conv2d_2b_3x3', 'maxpool1', 'Conv2d_3b_1x1',
                   'Conv2d_4a_3x3', 'maxpool2', 'Mixed_5b', 'Mixed_5c', 'Mixed_5d', 'Mixed_6a',
                   'Mixed_6b', 'Mixed_6c', 'Mixed_6d', 'Mixed_6e', 'Mixed_7a', 'Mixed_7b', 'Mixed_7c']
        names = ['conv1', 'conv2', 'conv3', 'pool1', 'conv4', 'conv5', 'pool2'] + [
            k.replace('Mixed_', 'mixed') for k in ordered[7:]]
        layers = OrderedDict((k, getattr(origin, v)) for k, v in zip(names, ordered, strict=True))
        layers['pool3'] = nn.AvgPool2d(3, stride=2)
        self.backbone = nn.Sequential(layers)
        self.shared = nn.Sequential(nn.Linear(8192, 4096), nn.ReLU(), nn.Linear(4096, 4096), nn.ReLU())
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(), nn.Linear(4096, 1))
                                    for k in TASKS})

    def forward(self, image):
        shared = self.shared(self.backbone(image).flatten(1))
        return torch.cat([self.heads[k](shared) for k in TASKS], 1)


@torch.inference_mode()
def outputs(model, images):
    # The default transform follows the release's square-input resize and center crop.
    # The second framing preserves the whole foreground, including narrow objects.
    original = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255.
    full = F.interpolate(original, size=(292, 292), mode='bilinear', align_corners=False)[:, :, 18:274, 18:274]
    crop = crops(images)[1]
    joined = torch.cat((full, crop))
    joined = (joined - joined.new_tensor((.485, .456, .406))[None, :, None, None]) / joined.new_tensor(
        (.229, .224, .225))[None, :, None, None]
    heads = model(joined)
    return torch.stack(heads.chunk(2), dim=1).cpu().numpy()


def run():
    if sha256(WEIGHTS) != CHECKSUM:
        raise ValueError('Incorrect public model checksum.')
    bundle = torch.load(WEIGHTS, weights_only=True, map_location='cpu', mmap=True)
    print('Checkpoint', list(bundle)[:10], flush=True)
    state = next((bundle[k] for k in ('model_state_dict', 'model', 'state_dict') if k in bundle), bundle)
    model = PerGram()
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    data = Development.load(PREPARED)
    rgb = data.rgb_cache()
    ids = data.view_indices.ravel()
    blocks = []
    for i in range(0, len(ids), 40):
        blocks.append(outputs(model, rgb[ids[i:i + 40]]))
        if i % 1600 == 0:
            print('External per-gram estimates', i, '/', len(ids), flush=True)
    values = np.concatenate(blocks)
    delta = float(abs(outputs(model, rgb[ids[:1]])[0] - values[0]).max())
    if delta > .005 or not np.isfinite(values).all():
        raise ValueError('Nonfinite or batch-dependent single-image output.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'image-density.npz'
    np.savez_compressed(path, inputs=data.view_indices, estimates=values.reshape(*data.view_indices.shape, 2, 4))
    atomic_json(OUTPUT / 'features.json', {'dataset': data.fingerprint, 'sha256': sha256(path), 'release': RELEASE,
                'release_code': CODE, 'weight_sha256': CHECKSUM, 'source_sha256': sha256(__file__),
                'standalone_max_abs_delta': delta, 'images': len(ids), 'historical_test_images': 0, 'order': TASKS})


if __name__ == '__main__':
    run()
