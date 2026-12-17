"""Replay the matched MoGe-conditioned DINO heads on the original single-view rows."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, seed_everything, sha256
from .dinov2_rgb import load_encoder
from .metafood3d_v2_break25 import PROFILES, SingleViewRegressor, model_inputs, view_ids
from .metafood3d_v2_break25_cloud_shape import REF
from .metafood3d_v2_break25_dino_tune import GeometryDino, OUTPUT as LEGACY, evaluate
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_break25_seeds import ASSETS, DINO_CACHE, WEIGHTS
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-break25-moge-deep-v1'
UPDATED = ROOT / 'metafood3d-v2-seed7-moge3-dense-compare-v1/dense3-over-base2.csv'
SOURCES = {'small': (LEGACY / 'geometry-moge-seed7', ROOT / 'metafood3d-v2-moge-v1'),
           'base': (OUTPUT / 'geometry-moge-base-seed7', ROOT / 'metafood3d-v2-moge-base-v1'),
           'v3': (OUTPUT / 'geometry-moge-v3-seed7', ROOT / 'metafood3d-v2-moge3-dense-v1')}


def replay(data, train, dev, device, raw_shape, crop, full, texture, directory, geometry):
    best = read_json(directory / 'best.json')
    config = read_json(directory / 'protocol.json')
    history = read_json(directory / 'history.json')
    path = directory / 'best.pt'
    feature = geometry / 'moge-features.npy'
    if (config['dataset'] != data.fingerprint or config['seed'] != 7 or config['inference_images'] != 1
            or config['test_evaluations'] != 0 or len(history) != config['epochs'] or sha256(path) != best['sha256']
            or config['moge_features_sha256'] != sha256(feature) or config['features_sha256'] != sha256(DINO_CACHE)
            or config['encoder_weights_sha256'] != sha256(WEIGHTS)):
        raise ValueError('A geometry comparison model or an input feature changed.')
    geo = np.load(feature, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
    shape = torch.as_tensor(np.concatenate((raw_shape, geo), 2), device=device).flatten(0, 1)
    norm = model_inputs({'full': full, 'texture': texture}, view_ids(train))
    state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)['model']
    head = SingleViewRegressor({'crop': 768, 'parts': 768, 'full': 768, 'texture': texture.shape[1]},
                               state['regressor.shape_mean'], state['regressor.shape_std'], state['regressor.priors'])
    encoder, _ = load_encoder(WEIGHTS, 7)
    model = GeometryDino(encoder, head, crop, norm['full'], norm['texture'], shape,
                         config['trainable_dino_blocks'], state['mean_extent']).to(device)
    model.load_state_dict(state, strict=True)
    raw = evaluate(model, view_ids(dev), len(dev))
    original = reference_predictions(data, 'previous_reference')
    historical = reference_predictions(data, 'previous_plus_mesh_delta')
    matched = dict(raw)
    for name, v in raw.items():
        matched[f'{name}_with_old_energy'] = np.stack((v[..., 0], original[..., 1]), -1)
        matched[f'{name}_with_old_volume'] = np.stack((original[..., 0], v[..., 1]), -1)
        matched[f'{name}_avg'] = .5 * (v + historical)
    reproduced = matched[best['choice']]
    ledger = directory / 'best-predictions.csv'
    expected = open_ledger(ledger, data)
    drift = np.abs(reproduced - expected).max((0, 1))
    if not np.allclose(reproduced, expected, rtol=1.e-6, atol=.002):
        raise ValueError(f'Geometry checkpoint drift: {drift.tolist()}')
    return raw, {**config, 'checkpoint_sha256': best['sha256'], 'best_ledger': str(ledger),
                 'best_ledger_sha256': sha256(ledger), 'epoch': best['epoch'], 'recipe': best['choice'],
                 'replayed_score': metrics(data, reproduced, data.val), 'maximum_replay_drift': drift.tolist()}


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    data = Development.load(PREPARED)
    device = torch.device('cuda')
    train, dev = (torch.as_tensor(ids, device=device) for ids in (data.train, data.val))
    with np.load(DINO_CACHE, allow_pickle=False) as bank:
        full = torch.as_tensor(bank['full'], device=device)
    texture = torch.as_tensor(np.load(ASSETS / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    crop = torch.as_tensor(np.load(ASSETS / 'native-crops.npy', mmap_mode='c', allow_pickle=False), device=device)
    shape = np.concatenate((foreground_cache(data, OLD), np.load(PROFILES, allow_pickle=False)), 2)
    version = read_json(REF.parent / 'results.json')['candidates']['metaf-direct']
    if version['ledger_sha256'] != sha256(REF):
        raise ValueError('Latest 27.477% reference changed.')
    baseline = open_ledger(REF, data)
    updated = read_json(UPDATED.parent / 'results.json')['candidates']['dense3-over-base2']
    if updated['ledger_sha256'] != sha256(UPDATED):
        raise ValueError('MoGe-3 difference-corrected reference changed.')
    corrected = open_ledger(UPDATED, data)
    raw, sources = {}, {}
    for deployment in ('small', *args.arms):
        raw[deployment], sources[deployment] = replay(data, train, dev, device, shape, crop, full, texture, *SOURCES[deployment])
        print(f'{deployment}: checkpoint replay {sources[deployment]["replayed_score"]["selection_score"]:.5%}', flush=True)
    outcomes = {}
    for deployment in args.arms:
        variant = sources[deployment]['recipe'].split('_with_old', 1)[0].removesuffix('_avg')
        if variant not in raw[deployment]:
            raise ValueError(f'Unsupported raw readout {variant}.')
        adjustments = [(deployment, baseline, raw[deployment]['direct'] - raw['small']['direct'])]
        if variant != 'direct':
            difference = raw[deployment][variant] - raw['small']['direct']
            adjustments.extend(((f'{deployment}-selected', baseline, difference),
                                (f'{deployment}-selected-current', corrected, difference)))
        for key, anchor, delta in adjustments:
            for strength in (.09375, .25):
                prediction = np.maximum(anchor + strength * delta, 0.)
                name = f'{key}-delta-{strength}'
                ledger = OUTPUT / f'{name}.csv'
                save_predictions(ledger, data, prediction, data.val)
                scores = metrics(data, prediction, data.val)
                outcomes[name] = {'metrics': scores, 'ledger_sha256': sha256(ledger),
                                  'paired_vs_baseline': paired(data, anchor, prediction)}
                print(f'{name}: {scores["selection_score"]:.5%}', flush=True)
    atomic_json(OUTPUT / 'review.json', {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1,
                'test_evaluations': 0, 'source_sha256': sha256(Path(__file__)), 'reference_sha256': sha256(REF),
                'current_reference_sha256': sha256(UPDATED), 'reference': metrics(data, baseline, data.val),
                'sources': sources, 'candidates': outcomes})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=('base', 'v3'), default=['base'])
    run(parser.parse_args())
