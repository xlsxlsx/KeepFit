"""Pool the local SAM 2 image trunk on the visible food in one RGB at two scales."""

from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED
from .nutrition5k_sam2_assets import ASSETS


OUTPUT = Path('research/portionnet/portionnet-single-structure-v1')
ARCHIVE = OUTPUT / 'image-features.npz'
SIZE = 256


def encoder():
    for path in (ASSETS / 'source', Path('.cache/nutrition5k-sam2-deps')):
        sys.path.insert(0, str(path.resolve()))
    from sam2.modeling.backbones.hieradet import Hiera

    weights = ASSETS / 'sam2.1_hiera_tiny.pt'
    checked = sha256(weights)
    if checked != read_json(ASSETS / 'sources.json')['checkpoint_sha256']:
        raise ValueError('Unexpected SAM 2 checkpoint.')
    model = Hiera(embed_dim=96, num_heads=1, stages=(1, 2, 7, 2), global_att_blocks=(5, 7, 9),
                  window_pos_embed_bkg_spatial_size=(7, 7))
    state = torch.load(weights, map_location='cpu', weights_only=True)['model']
    prefix = 'image_encoder.trunk.'
    model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    return model.cuda().eval(), checked


def crops(images):
    bounds = []
    for pic in images:
        y, x = np.nonzero(pic.max(2) > 2)
        side = max(np.ptp(y) + 1, np.ptp(x) + 1) * 1.16
        bounds.append(((x.min() + x.max() + 1) / pic.shape[1] - 1.,
                       (y.min() + y.max() + 1) / pic.shape[0] - 1., side / pic.shape[1]))
    tensor = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255.
    box = tensor.new_tensor(bounds)
    matrix = tensor.new_zeros((len(box), 2, 3))
    matrix[:, 0, 0] = matrix[:, 1, 1] = box[:, 2]
    matrix[:, :, 2] = box[:, :2]
    grid = F.affine_grid(matrix, (len(box), 3, SIZE, SIZE), align_corners=False)
    return (F.interpolate(tensor, (SIZE, SIZE), mode='bilinear', align_corners=False),
            F.grid_sample(tensor, grid, align_corners=False))


def statistics(features, mask):
    pixels = features.float().flatten(2)
    weights = F.adaptive_avg_pool2d(mask.float(), features.shape[-2:]).flatten(2)
    weights /= weights.sum(-1, keepdim=True).clamp_min(1.e-6)
    average = (pixels * weights).sum(-1)
    variance = ((pixels - average.unsqueeze(-1)).square() * weights).sum(-1)
    return torch.cat((average, variance.clamp_min(1.e-8).sqrt()), 1)


@torch.inference_mode()
def encode(model, images):
    columns = []
    for view in crops(images):
        mask = view.amax(1, keepdim=True) > 2. / 255.
        inputs = (view - view.new_tensor((.485, .456, .406))[None, :, None, None]) / view.new_tensor(
            (.229, .224, .225))[None, :, None, None]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pyramid = model(inputs)
        columns.append(torch.cat([statistics(x, mask) for x in pyramid[1:]], 1))
    return torch.stack(columns, 1).cpu().numpy()


def run():
    data = Development.load(PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model, digest = encoder()
    rgb = data.rgb_cache()
    ids = data.view_indices.ravel()
    if not np.array_equal(np.sort(np.r_[data.train, data.val]), np.arange(len(data.objects))):
        raise ValueError('The image cache must contain training and development food only.')
    groups = []
    for idx in range(0, len(ids), 32):
        block = encode(model, rgb[ids[idx:idx + 32]])
        groups.append(block.astype(np.float16))
        if idx % 1024 == 0:
            print('Structure images', idx, '/', len(ids), flush=True)
    features = np.concatenate(groups)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite structure descriptor.')
    single = encode(model, rgb[ids[:1]])[0]
    agreement = float(np.sum(single * features[0], dtype=np.float64) /
                      (np.linalg.norm(single) * np.linalg.norm(features[0].astype(np.float32))))
    if agreement < .999:
        raise ValueError('Standalone inference differs from batched descriptors.')
    np.savez(ARCHIVE, descriptors=features.reshape(*data.view_indices.shape, *features.shape[1:]),
             view_indices=data.view_indices)
    atomic_json(OUTPUT / 'image-features.json', {'sha256': sha256(ARCHIVE), 'dataset': data.fingerprint,
                'checkpoint_sha256': digest, 'source_sha256': sha256(__file__), 'size': SIZE,
                'standalone_cosine': agreement, 'images': len(ids), 'historical_test_images': 0})
    print('Saved structure descriptors', features.shape, agreement, flush=True)


if __name__ == '__main__':
    run()
