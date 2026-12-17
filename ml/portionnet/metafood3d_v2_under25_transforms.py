"""Replay the calibrated model on label-preserving transforms of one RGB image."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import read_json, seed_everything, sha256
from .metafood3d_v2_validation import density_design, residual
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under25 import ASSETS, CALIBRATION, OUTPUT, PREPARED, REFERENCE, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30 import foreground_features
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import CropEncoder
from .metafood3d_v2_under30_rgb import WEIGHTS
from .metafood3d_v2_under30_spatial import SAM_ASSETS, dependencies, foreground_pool
from .metafood3d_v2_under30_texture import texture_weights


MODELS = ('spatial_crop_full_tune', 'deeper_scale_head', 'texture_pooling')


def shift_image(pixels, dx):
    width = abs(dx)
    source_edge = pixels[:, :, -width:] if dx > 0 else pixels[:, :, :width]
    valid = source_edge.max((1, 2, 3)) <= 2
    result = pixels.copy()
    left, right = slice(None, -width), slice(width, None)
    target, source = (right, left) if dx > 0 else (left, right)
    result[valid] = 0
    result[valid, :, target] = pixels[valid, :, source]
    return result


@torch.inference_mode()
def spatial(encoder, crop, device):
    rgb = torch.from_numpy(crop).to(device).permute(0, 3, 1, 2).float() / 255
    mean = rgb.new_tensor([.485, .456, .406])[None, :, None, None]
    spread = rgb.new_tensor([.229, .224, .225])[None, :, None, None]
    image = F.interpolate((rgb - mean) / spread, size=(256, 256), mode='bilinear', align_corners=False)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        maps = encoder(image)['backbone_fpn']
    support = (rgb.amax(1, keepdim=True) > 2 / 255, texture_weights(rgb))
    features = []
    for weight in support:
        first, second, last = [foreground_pool(layer, weight) for layer in maps]
        features.append(torch.cat([first[0], second[0], *last], -1))
    return features


@torch.inference_mode()
def network_outputs(study, assets):
    data, device = study.data, study.device
    native = np.load(assets / 'native-crops.npy', mmap_mode='r', allow_pickle=False)
    full_frame = data.rgb_cache()
    view_native = (data.val[:, None] * VIEWS + np.arange(VIEWS)).flatten()
    view_full = data.view_indices[data.val].flatten()
    published = read_json(REFERENCE / 'components-results.json')['source_weights']
    backbones = {name: WEIGHTS / Path(backbone.url).name for name, backbone in BACKBONES.items()}
    frozen = CropEncoder(backbones).to(device).eval()
    heads, encoders, model_hashes = {}, {}, {}
    for name in MODELS:
        source = REFERENCE / 'runs' / name / 'best.pt'
        model_hashes[name] = sha256(source)
        if model_hashes[name] != published[name]:
            raise ValueError(f'Original checkpoint mismatch at {name}.')
        state = torch.load(source, weights_only=True, map_location='cpu')
        weights = state['head']
        model = PortionExperts(weights['shape_mean'], weights['shape_std'], weights['prior'], 0.)
        model.load_state_dict(weights)
        heads[name] = model.eval().to(device)
        if name != 'texture_pooling':
            encoder_state = state.get('encoder')
            if encoder_state is None:
                encoder_state = torch.load(REFERENCE / 'runs/spatial_crop_deeper/best.pt', map_location='cpu',
                                           weights_only=True)['encoder']
            encoder = CropEncoder(backbones)
            encoder.load_state_dict(encoder_state)
            encoders[name] = encoder.to(device).eval()
        del state
    projections = [torch.load(REFERENCE / f'{name}-projection.pt', weights_only=True, map_location=device)
                   for name in ('spatial', 'texture_pooling')]
    saved = sha256(SAM_ASSETS / 'sam2.1_hiera_tiny.pt')
    if saved != read_json(SAM_ASSETS / 'sources.json')['checkpoint_sha256']:
        raise ValueError('Wrong frozen SAM2 weights.')
    _, predictor = dependencies()
    sam = predictor.model.image_encoder.eval()
    raw = {key: study.tensor(np.load(assets / f'{asset}.npy', allow_pickle=False)[data.val].reshape(len(view_full), -1))
           for key, asset in (('crop', 'imagenet-crop'), ('full', 'imagenet-full'), ('sam', 'sam-crop'),
                              ('texture', 'spatial-texture'))}
    calibrator = torch.load(CALIBRATION / 'supplemental-calibrator.pt', weights_only=True, map_location='cpu')
    outline = study.tensor(study.outline[data.val].reshape(len(view_full), -1))
    recorded, reference_crops = {}, {}
    for mode in ('identity', 'mirror', 'darken', 'lighten', 'translate_right', 'translate_left'):
        outcomes = []
        for first in range(0, len(view_full), 48):
            sl = slice(first, first + 48)
            if mode == 'identity':
                crop = native[view_native[sl]]
                full = raw['full'][sl]
                fixed_crop = raw['crop'][sl]
                sam_global, sam_texture = raw['sam'][sl], raw['texture'][sl]
                physical = outline[sl]
            else:
                frames = full_frame[view_full[sl]]
                if mode.startswith('translate'):
                    frames = shift_image(frames, 6 if mode == 'translate_right' else -6)
                else:
                    crop = native[view_native[sl]]
                    if mode == 'mirror':
                        crop, frames = (array[:, :, ::-1].copy() for array in (crop, frames))
                    else:
                        factor = .90 if mode == 'darken' else 1.10
                        crop, frames = (np.rint(np.clip(array * factor, 0., 255.)).astype(np.uint8)
                                        for array in (crop, frames))
                    fixed_crop = frozen(torch.from_numpy(crop).to(device))
                    sam_global, sam_texture = spatial(sam, crop, device)
                full = frozen(torch.from_numpy(frames).to(device))
                physical = study.tensor(np.stack([foreground_features(frame) for frame in frames]))
            if mode.startswith('translate'):
                appearance = reference_crops[first]
            else:
                p_global, p_texture = [((feature - state['mean']) / state['std']) @ state['basis']
                                       for feature, state in zip((sam_global, sam_texture), projections, strict=True)]
                pixels = torch.from_numpy(crop).to(device)
                appearance = {}
                for name, encoder in encoders.items():
                    feature = encoder(pixels)
                    residual_texture = (feature[:, 768:] - fixed_crop[:, 768:]) * .25
                    appearance[name] = torch.cat((feature[:, :768], p_global + residual_texture), dim=-1)
                appearance['texture_pooling'] = torch.cat((fixed_crop[:, :768], p_texture), dim=-1)
                if mode == 'identity':
                    reference_crops[first] = appearance
            amount = {}
            for name, model in heads.items():
                logits, logs = model(unit_chunks(torch.cat((appearance[name], full), -1)), physical)
                amount[name] = logs.exp()
                if name == 'spatial_crop_full_tune':
                    prob = logits.double().softmax(-1).cpu().numpy()[None]
                    w = amount[name][:, 2].double().cpu().numpy()
                    d = amount[name][:, 1].double().cpu().numpy() / w
                    energy = w * residual(d, density_design(d[None], prob, calibrator), calibrator['parameters'])[0]
            volume = .5 * (amount['deeper_scale_head'][:, 0] + amount['texture_pooling'][:, 0]).cpu().numpy()
            outcomes.append(np.column_stack((volume, energy, w)))
        recorded[mode] = np.concatenate(outcomes).reshape(len(data.val), VIEWS, 3)
        print(f'Calibrated outputs for {mode}, from {len(view_full)} original RGB views.', flush=True)
    return recorded, model_hashes


def run(args):
    seed_everything(SCREEN_SEED)
    study = Study.load(args.prepared, args.output)
    outputs, hashes = network_outputs(study, args.assets)
    reference = np.concatenate((study.baseline, study.mass[study.data.val, :, None]), axis=-1)
    difference = abs(outputs['identity'] - reference)
    if not np.allclose(outputs['identity'], reference, rtol=8e-6, atol=.002):
        raise ValueError(f'Identity checkpoint replay differs, max deviations {difference.max((0,1))}.')
    outputs['identity'] = reference
    exposure = (outputs['darken'] + outputs['lighten']) / 2
    shift = (outputs['translate_right'] + outputs['translate_left']) / 2
    setups = {'mirror_only': outputs['mirror'], 'mirror_ensemble': (reference + outputs['mirror']) / 2,
              'exposure_ensemble': (reference + exposure) / 2, 'translation_ensemble': (reference + shift) / 2,
              'all_same_image': .5 * reference + (outputs['mirror'] + exposure + shift) / 6}
    candidates = {name: (value[..., :2], value[..., 2]) for name, value in setups.items()}
    study.write_stage('transforms', candidates,
                      {'source_sha256': sha256(Path(__file__)), 'anchor_checkpoints': hashes,
                       'reference_replay_max_absolute_by_volume_energy_mass': difference.max((0, 1)).tolist(),
                       'transforms': ['horizontal mirror', 'paired exposure x0.90 and x1.10', 'paired safe horizontal translation 6px'],
                       'inference_uses_other_physical_views': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
