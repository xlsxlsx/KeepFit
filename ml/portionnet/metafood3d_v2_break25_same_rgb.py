"""Replay the current ensemble on fixed transforms of one RGB image."""

import argparse
from math import cos, radians, sin
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, seed_everything, sha256
from .dinov2_rgb import load_encoder
from .metafood3d_v2_break25 import view_ids
from .metafood3d_v2_break25_dense import evaluate as evaluate_full
from .metafood3d_v2_break25_dino_tune import OUTPUT as CROP_RUNS, evaluate as evaluate_crop
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_large_tune import ANCHOR
from .metafood3d_v2_break25_paths import OUTPUT as EXPORTED
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_break25_seeds import ARMS, ASSETS, DINO_CACHE, WEIGHTS, original_protocol, setup_model
from .metafood3d_v2_break25_weight_average import SOURCES, compatible_state
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-same-rgb-v1')
MIX = {'mirror': ('identity', 'mirror'), 'rotate': ('identity', 'rot-left', 'rot-right'),
       'exposure': ('identity', 'darker', 'lighter'),
       'all': ('identity', 'mirror', 'rot-left', 'rot-right', 'darker', 'lighter')}
SEED = 7


def transform(images, name):
    if name == 'mirror':
        return images.flip(2)
    if name in ('darker', 'lighter'):
        scale = .90 if name == 'darker' else 1.10
        return (scale * images.float()).round().clamp(0, 255).to(torch.uint8)
    if name in ('rot-left', 'rot-right'):
        angle = radians(12 if name == 'rot-left' else -12)
        x = images.to(torch.float32).permute(0, 3, 1, 2)
        matrix = x.new_tensor([[cos(angle), -sin(angle), 0], [sin(angle), cos(angle), 0]])
        grid = F.affine_grid(matrix.expand(len(x), -1, -1), x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    raise ValueError(f'Unexpected image transform {name}.')


@torch.inference_mode()
def embed(net, images):
    vectors = []
    for part in images.split(64):
        rgb = (part.float().permute(0, 3, 1, 2) / 255 - net.rgb_mean) / net.rgb_std
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            x = net.patch_embed(rgb).flatten(2).transpose(1, 2)
            x = torch.cat((net.cls_token.expand(len(x), -1, -1), x), 1)
            x = net.norm(net.blocks(x + net.position_224)).float()
        vectors.append(x[:, 0])
    return torch.cat(vectors)


def load_member(name, state, data, train, labels, truth, device):
    original = 'dense' if name == 'averaged' else name
    protocol, record = original_protocol(original)
    model, _, _ = setup_model(data, original, SEED, protocol, train, labels, truth, device)
    if name == 'averaged':
        path = EXPORTED / 'averaged-encoder.pt'
        if sha256(path) != state['checkpoint_sha256']:
            raise ValueError('Exported average model changed.')
        weights = torch.load(path, weights_only=True, map_location='cpu', mmap=True)['model']
    elif name.startswith('geometry'):
        path = CROP_RUNS / f'{name}-seed7' / 'best.pt'
        if sha256(path) != record['sha256']:
            raise ValueError(f'The original crop checkpoint changed for {name}.')
        weights = torch.load(path, weights_only=True, map_location='cpu', mmap=True)['model']
    else:
        path = SOURCES[name] / 'best.pt'
        weights, _ = compatible_state(name, model.state_dict())
    model.load_state_dict(weights)
    return model.eval(), sha256(path)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(SEED)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    train_rows, dev_rows = view_ids(train), view_ids(dev)
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    weights = {'historical': .375, 'averaged': .25, **{name: .09375 for name in ARMS}}
    old = open_ledger(ANCHOR, data)
    historical = reference_predictions(data, 'previous_plus_mesh_delta')
    export = read_json(EXPORTED / 'verification.json')['averaged_encoder_export']
    if sha256(ANCHOR) != export['combined_predictions_sha256']:
        raise ValueError('The current replay anchor changed.')
    if sum(weights.values()) != 1:
        raise ValueError('Invalid replay weights.')
    rgb_files = {'full': data.root / 'rgb.npy', 'crop': ASSETS / 'native-crops.npy'}
    rgb_cache = data.rgb_cache()[data.view_indices[data.val].ravel()]
    crop_cache = np.load(rgb_files['crop'], mmap_mode='r', allow_pickle=False)[dev_rows.cpu().numpy()]
    views = {'full': torch.from_numpy(rgb_cache).to(device), 'crop': torch.from_numpy(crop_cache).to(device)}
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
                'source_sha256': sha256(Path(__file__)), 'anchor_sha256': sha256(ANCHOR), 'mixtures': MIX,
                'component_weights': weights, 'dino_inputs_sha256': sha256(DINO_CACHE),
                'rgb_sha256': {name: sha256(path) for name, path in rgb_files.items()},
                'transforms': {'mirror': 'horizontal', 'rotation_degrees': 12, 'exposure_multipliers': [.90, 1.10]}}
    atomic_json(folder / 'protocol.json', protocol)
    encoder, _ = load_encoder(WEIGHTS, SEED)
    encoder = encoder.to(device).eval()
    matters = set(MIX['all']) - {'identity'}
    pictures, normalized = {}, {}
    with np.load(DINO_CACHE, allow_pickle=False) as bank:
        for key, images in views.items():
            train_features = torch.from_numpy(bank[key][train_rows.cpu().numpy()]).to(device)
            center, scale = train_features.mean(0), train_features.std(0).clamp_min(1.e-5)
            pictures[key] = {aug: transform(images, aug) for aug in sorted(matters)}
            normalized[key] = {aug: ((embed(encoder, px) - center) / scale).clamp(-10, 10)
                               for aug, px in pictures[key].items()}
    del encoder
    forecasts = {aug: weights['historical'] * historical for aug in MIX['all']}
    provenance = {}
    for name in (*ARMS, 'averaged'):
        model, provenance[name] = load_member(name, export, data, train, labels, truth, device)
        is_crop = name.startswith('geometry')
        primary, supplementary = ('crop', 'full') if is_crop else ('full', 'crop')
        pixels = model.images if is_crop else model.rgb
        vectors = model.full if is_crop else model.crop
        fn = evaluate_crop if is_crop else evaluate_full
        readout = 'direct' if is_crop else 'factor'
        forecasts['identity'] += weights[name] * fn(model, dev_rows, len(dev))[readout]
        for aug in sorted(matters):
            pixels[dev_rows], vectors[dev_rows] = pictures[primary][aug], normalized[supplementary][aug]
            forecasts[aug] += weights[name] * fn(model, dev_rows, len(dev))[readout]
        print(f'Finished {name} original RGB and five same-image variants.', flush=True)
        del model, pixels, vectors
    drift = np.abs(forecasts['identity'] - old).max((0, 1))
    if not np.allclose(forecasts['identity'], old, rtol=1.e-6, atol=.002):
        raise ValueError(f'Identity ensemble does not replay the baseline: {drift.tolist()}')
    results = {}
    for name, operations in MIX.items():
        prediction = np.mean([forecasts[aug] for aug in operations], axis=0)
        path = folder / f'{name}.csv'
        save_predictions(path, data, prediction, data.val)
        result = metrics(data, prediction, data.val)
        results[name] = {'metrics': result, 'ledger_sha256': sha256(path), 'paired_vs_identity': paired(data, old, prediction)}
        print(f'{name}: {result["selection_score"]:.6%}', flush=True)
    atomic_json(folder / 'results.json', {'protocol': protocol, 'checkpoint_sha256': provenance, 'results': results,
                'maximum_absolute_identity_drift': drift.tolist(), 'baseline': metrics(data, old, data.val)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
