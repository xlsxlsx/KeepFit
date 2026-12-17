"""Replay the selected crop DINOv2 model from checkpoint on independent RGB rows."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .dinov2_rgb import META_NAME, MODEL_DIR, load_encoder
from .metafood3d_v2_break25 import OUTPUT as CACHE, PROFILES, SingleViewRegressor, model_inputs, view_ids
from .metafood3d_v2_break25_dino_tune import GeometryDino, OUTPUT, evaluate
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS


@torch.inference_mode()
def same_image_augmentation(model, frames, data, initial, previous, reference, choice, folder):
    original = model.images[frames].clone()
    outcomes = {'identity': initial}
    transforms = {'mirror': lambda x: x.flip(2), 'dark': lambda x: (x.float() * .92).round().to(torch.uint8),
                  'light': lambda x: (x.float() * 1.08).round().clamp_max(255).to(torch.uint8)}
    try:
        for name, transform in transforms.items():
            model.images[frames] = transform(original)
            outcomes[name] = evaluate(model, frames, len(data.val))
    finally:
        model.images[frames] = original
    methods = {'mirror_mean': ('identity', 'mirror'), 'four_crop_mean': tuple(outcomes)}
    result = {}
    for name, members in methods.items():
        outputs = {k: np.mean([outcomes[variant][k] for variant in members], axis=0) for k in initial}
        for key, value in tuple(outputs.items()):
            outputs[f'{key}_with_old_energy'] = np.stack((value[..., 0], previous[..., 1]), -1)
            outputs[f'{key}_with_old_volume'] = np.stack((previous[..., 0], value[..., 1]), -1)
            outputs[f'{key}_avg'] = .5 * (value + reference)
        prediction = outputs[choice]
        scores = metrics(data, prediction, data.val)
        ledger = folder / f'{name}-predictions.csv'
        save_predictions(ledger, data, prediction, data.val)
        result[name] = {'transforms': members, 'metrics': scores, 'ledger_sha256': sha256(ledger)}
        print(f'{name}: {scores["selection_score"]:.4%}', flush=True)
    return result


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    folder = args.run
    entry = read_json(folder / 'best.json')
    config = read_json(folder / 'protocol.json')
    path = folder / 'best.pt'
    digest = sha256(path)
    if config['dataset'] != data.fingerprint or digest != entry['sha256']:
        raise ValueError('The selected checkpoint or evaluation split changed.')
    if config['encoder_weights_sha256'] != sha256(args.weights):
        raise ValueError('The original DINOv2 weights changed.')
    if config['features_sha256'] != sha256(args.features):
        raise ValueError('The frozen RGB feature cache changed.')
    train, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    training_frames = view_ids(train)
    profiles = np.load(PROFILES, allow_pickle=False)
    if config['moge_features_sha256']:
        if sha256(args.moge) != config['moge_features_sha256']:
            raise ValueError('The single-image MoGe-2 feature cache changed.')
        depth = np.load(args.moge, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
        profiles = np.concatenate((profiles, depth), 2)
    shape = torch.as_tensor(np.concatenate((foreground_cache(data, OLD), profiles), 2), device=device).flatten(0, 1)
    with np.load(args.features, allow_pickle=False) as f:
        full = torch.as_tensor(f['full'], device=device)
    texture = torch.as_tensor(np.load(ASSETS / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    visual = model_inputs({'full': full, 'texture': texture}, training_frames)
    encoder, _ = load_encoder(args.weights, config['seed'])
    saved = torch.load(path, map_location=device, weights_only=True, mmap=False)
    state = saved['model']
    head = SingleViewRegressor({'crop': 768, 'parts': 768, 'full': 768, 'texture': texture.shape[1]},
                               state['regressor.shape_mean'], state['regressor.shape_std'], state['regressor.priors'])
    crops = torch.as_tensor(np.load(ASSETS / 'native-crops.npy', mmap_mode='c', allow_pickle=False), device=device)
    model = GeometryDino(encoder, head, crops, visual['full'], visual['texture'], shape,
                         config['trainable_dino_blocks'], state['mean_extent']).to(device).eval()
    model.load_state_dict(state)
    del saved, state
    frames = view_ids(dev)
    initial = evaluate(model, frames, len(dev))
    scores = dict(initial)
    previous = reference_predictions(data, 'previous_reference')
    reference = reference_predictions(data, 'previous_plus_mesh_delta')
    for name, values in tuple(scores.items()):
        scores[f'{name}_with_old_energy'] = np.stack((values[..., 0], previous[..., 1]), -1)
        scores[f'{name}_with_old_volume'] = np.stack((previous[..., 0], values[..., 1]), -1)
        scores[f'{name}_avg'] = .5 * (values + reference)
    estimate = scores[entry['choice']]
    expected = open_ledger(folder / 'best-predictions.csv', data)
    delta = np.max(np.abs(estimate - expected), axis=(0, 1))
    if not np.allclose(estimate, expected, rtol=1e-5, atol=.002):
        raise ValueError(f'Prediction replay drift: {delta.tolist()}')
    record = {'checkpoint_sha256': digest, 'dataset': data.fingerprint, 'recipe': entry['choice'],
              'epoch': entry['epoch'], 'maximum_absolute_drift': delta.tolist(), 'evaluated_split': 'development',
              'metrics': metrics(data, estimate, data.val), 'ledger_sha256': sha256(folder / 'best-predictions.csv'),
              'inputs_per_prediction': {'rgb': 1, 'measured_depth': 0}, 'test_evaluations': 0}
    if args.augment:
        record['same_image_augmentations'] = same_image_augmentation(model, frames, data, initial, previous, reference,
                                                                     entry['choice'], folder)
    atomic_json(folder / 'checkpoint-replay.json', record)
    print(record, flush=True)


def run_full_frame(args):
    from .metafood3d_v2_break25_dense import FullFrameDepthModel, evaluate as evaluate_dense

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    folder = args.run
    entry = read_json(folder / 'best.json')
    cfg = read_json(folder / 'protocol.json')
    path = folder / 'best.pt'
    digest = sha256(path)
    if (cfg['dataset'] != data.fingerprint or cfg['weights_sha256'] != sha256(args.weights)
            or cfg['rgb_features_sha256'] != sha256(args.features) or entry['sha256'] != digest):
        raise ValueError('The dense checkpoint or one of its inputs changed.')
    state = torch.load(path, weights_only=True, map_location=device)['model']
    train, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    with np.load(args.features, allow_pickle=False) as archive:
        crop = torch.as_tensor(archive['crop'], device=device)
    texture = torch.as_tensor(np.load(ASSETS / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    visual = model_inputs({'crop': crop, 'texture': texture}, view_ids(train))
    outline = torch.as_tensor(np.concatenate((foreground_cache(data, OLD), np.load(PROFILES, allow_pickle=False)), -1),
                              device=device).flatten(0, 1)
    rgb = torch.as_tensor(data.rgb_cache()[data.view_indices.ravel()], device=device)
    encoder, _ = load_encoder(args.weights, cfg['seed'])
    head = SingleViewRegressor({'full': 768, 'surface': 768, 'crop': 768, 'texture': texture.shape[1]},
                               state['regressor.shape_mean'], state['regressor.shape_std'], state['regressor.priors'])
    model = FullFrameDepthModel(encoder, head, rgb, visual['crop'], visual['texture'], outline, cfg['blocks']).to(device)
    model.load_state_dict(state)
    variants = evaluate_dense(model, view_ids(dev), len(dev))
    reference = reference_predictions(data, 'previous_plus_mesh_delta')
    old = reference_predictions(data, 'previous_reference')
    for name, quantity in tuple(variants.items()):
        variants[f'{name}_average'] = .5 * (quantity + reference)
        variants[f'{name}_with_old_energy'] = np.stack((quantity[..., 0], old[..., 1]), -1)
        variants[f'{name}_with_old_volume'] = np.stack((old[..., 0], quantity[..., 1]), -1)
    estimate = variants[entry['choice']]
    ledger = folder / 'best-predictions.csv'
    expected = open_ledger(ledger, data)
    drift = np.max(np.abs(estimate - expected), axis=(0, 1))
    if not np.allclose(estimate, expected, rtol=1e-5, atol=.002):
        raise ValueError(f'Dense prediction replay drift: {drift.tolist()}')
    record = {'checkpoint_sha256': digest, 'dataset': data.fingerprint, 'recipe': entry['choice'],
              'epoch': entry['epoch'], 'maximum_absolute_drift': drift.tolist(), 'evaluated_split': 'development',
              'metrics': metrics(data, estimate, data.val), 'ledger_sha256': sha256(ledger),
              'inputs_per_prediction': {'rgb': 1, 'measured_depth': 0}, 'test_evaluations': 0}
    atomic_json(folder / 'checkpoint-replay.json', record)
    print(record, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=OUTPUT / 'geometry-moge-seed7')
    parser.add_argument('--weights', type=Path, default=MODEL_DIR / META_NAME)
    parser.add_argument('--features', type=Path, default=CACHE / 'dinov2-features.npz')
    parser.add_argument('--moge', type=Path, default=Path('research/portionnet/metafood3d-v2-moge-v1/moge-features.npy'))
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--full-frame', action='store_true')
    args = parser.parse_args()
    (run_full_frame if args.full_frame else run)(args)
