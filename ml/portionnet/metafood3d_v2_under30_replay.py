"""Replay a selected optimized model from raw single-view RGB."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_smoke import read_render
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import Development, OUTPUT, SCREEN_SEED, VIEWS, foreground_features
from .metafood3d_v2_under30_crop_tune import CropWithSpatialContext
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import CropEncoder
from .metafood3d_v2_validation import read_ledger
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS, native_crop
from .metafood3d_v2_under30_spatial import dependencies, foreground_pool


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(args.prepared)
    candidate = min((item for name in ('rebalance', 'deeper', 'full-tune')
                     for item in read_json(args.output / f'{name}-results.json')['candidates']),
                    key=lambda item: item['validation']['selection_score'])
    name = candidate['arm']
    head_file = args.output / 'runs' / name / 'best.pt'
    head_info = torch.load(head_file, map_location='cpu', weights_only=True)
    state = head_info['head']
    head = PortionExperts(state['shape_mean'], state['shape_std'], state['prior'], 0.).to(device).eval()
    head.load_state_dict(state)
    body_file = head_file if head_info.get('encoder') is not None else args.output / 'runs/spatial_crop_deeper/best.pt'
    encoder_state = head_info['encoder'] if body_file == head_file else torch.load(
        body_file, map_location='cpu', weights_only=True)['encoder']
    basis_file = args.output / 'spatial-projection.pt'
    projection = torch.load(basis_file, map_location=device, weights_only=True)
    data_info = read_json(args.prepared / 'dataset.json')
    _, predictor = dependencies()
    sam = predictor.model.image_encoder.eval()
    weight_files = {key: WEIGHTS / Path(weight.url).name for key, weight in BACKBONES.items()}
    initial = CropEncoder(weight_files).to(device).eval()
    with (head_file.parent / 'validation-rgb-predictions.csv').open(encoding='utf-8', newline='') as file:
        saved = read_ledger(file, data)
    cases = []
    for i, view in ((0, 0), (len(data.val) // 2, 8), (len(data.val) - 1, 19)):
        obj = data.val[i]
        member = data.objects[obj]['views'][view]
        with ZipFile(data_info['archive']) as archive:
            render = ImageOps.exif_transpose(read_render(archive, member)).convert('RGB')
            bitmap = np.array(ImageOps.pad(render, (224, 224), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))
            with Image.open(BytesIO(archive.read(member))) as raw:
                crop = native_crop(raw).copy()
        if not np.array_equal(bitmap, data.rgb_cache()[data.view_indices[obj, view]]):
            raise ValueError('Raw RGB resize differs from data preparation.')
        expected_crop = np.load(args.assets / 'native-crops.npy', mmap_mode='r', allow_pickle=False)[obj * VIEWS + view]
        if not np.array_equal(crop, expected_crop):
            raise ValueError('Raw RGB crop differs from data preparation.')
        image, cut = [torch.from_numpy(p).to(device)[None] for p in (bitmap, crop)]
        full, original_crop = initial(image), initial(cut)
        support = cut.permute(0, 3, 1, 2).amax(1, keepdim=True) > 2
        normalized = (cut.permute(0, 3, 1, 2).float() / 255 - initial.mean) / initial.spread
        scaled = F.interpolate(normalized, size=(256, 256), mode='bilinear', align_corners=False)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            maps = sam(scaled)['backbone_fpn']
        one, two, final = [foreground_pool(layer, support) for layer in maps]
        features = torch.cat([one[0], two[0], *final], -1)
        spatial = ((features - projection['mean']) / projection['std']) @ projection['basis']
        encoder = CropWithSpatialContext(weight_files, cut, spatial, original_crop[:, 768:]).to(device).eval()
        encoder.load_state_dict(encoder_state)
        visual = unit_chunks(torch.cat([encoder(torch.zeros(1, dtype=torch.long, device=device)), full], -1))
        outline = torch.from_numpy(foreground_features(bitmap)).to(device)[None]
        _, logs = head(visual, outline)
        values = logs[0, :2].exp().cpu().numpy()
        delta = np.abs(values - saved[i, view])
        if not np.allclose(values, saved[i, view], rtol=.015, atol=.1):
            raise ValueError(f'Raw single-view RGB prediction differs for {member}: {delta.tolist()}')
        cases.append({'rgb_member': member, 'volume_ml': float(values[0]), 'energy_kcal': float(values[1]),
                      'max_absolute_difference': float(delta.max())})
    result = {'seed': SCREEN_SEED, 'candidate': name, 'device': str(device), 'head_sha256': sha256(head_file),
              'crop_encoder_sha256': sha256(body_file), 'preprocess_checked': True, 'raw_rgb_predictions_checked': len(cases),
              'cases': cases}
    atomic_json(args.output / 'raw-rgb-replay.json', result)
    print(f'Raw RGB replay for {name} passed {len(cases)} separately loaded validation views.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
