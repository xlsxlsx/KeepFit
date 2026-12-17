"""Compare the official SigLIP2 RGB encoder with matched DINO single-view heads."""

import argparse
import json
from pathlib import Path
from struct import unpack

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_phase4_shape_surface as surface
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-siglip-v1'
WEIGHTS = Path('models/portionnet/pretrained/siglip2-base-patch16-224.safetensors')
REVISION = '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'
WEIGHT_SHA = '612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b'
WEIGHT_BYTES = 1500800904
ARCH = 'https://raw.githubusercontent.com/huggingface/transformers/v4.49.0/src/transformers/models/siglip/modeling_siglip.py'
SIZE, PATCH, WIDTH, HEADS, BLOCKS = 224, 16, 768, 12, 12
MODES = ('dino', 'siglip', 'equal', 'siglip-quarter')
STRENGTHS = (0., .125, .25, .5, .75, 1.)
FEATURES = ('crop', 'full', 'parts')


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(WIDTH, WIDTH)
        self.k_proj = nn.Linear(WIDTH, WIDTH)
        self.v_proj = nn.Linear(WIDTH, WIDTH)
        self.out_proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        shape = (len(x), x.shape[1], HEADS, WIDTH // HEADS)
        q, k, v = (layer(x).reshape(shape).transpose(1, 2) for layer in (self.q_proj, self.k_proj, self.v_proj))
        output = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        return self.out_proj(output)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, 4 * WIDTH)
        self.fc2 = nn.Linear(4 * WIDTH, WIDTH)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate='tanh'))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(WIDTH, eps=1.e-6)
        self.layer_norm2 = nn.LayerNorm(WIDTH, eps=1.e-6)
        self.self_attn = Attention()
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class Embedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv2d(3, WIDTH, PATCH, PATCH)
        self.position_embedding = nn.Embedding((SIZE // PATCH) ** 2, WIDTH)

    def forward(self, rgb):
        return self.patch_embedding(rgb).flatten(2).transpose(1, 2) + self.position_embedding.weight


class Pooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.probe = nn.Parameter(torch.empty(1, 1, WIDTH))
        self.attention = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.layernorm = nn.LayerNorm(WIDTH, eps=1.e-6)
        self.mlp = MLP()

    def forward(self, x):
        out, _ = self.attention(self.probe.expand(len(x), -1, -1), x, x, need_weights=False)
        return (out + self.mlp(self.layernorm(out)))[:, 0]


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = Embedding()
        self.encoder = nn.Module()
        self.encoder.layers = nn.Sequential(*(Block() for _ in range(BLOCKS)))
        self.post_layernorm = nn.LayerNorm(WIDTH, eps=1.e-6)
        self.head = Pooling()

    def forward(self, rgb):
        tokens = self.post_layernorm(self.encoder.layers(self.embeddings(rgb)))
        return self.head(tokens), tokens


def load_model(path, device):
    if path.stat().st_size != WEIGHT_BYTES or sha256(path) != WEIGHT_SHA:
        raise ValueError('The SigLIP2 checkpoint does not match the official release hash.')
    with torch.device('meta'):
        model = Vision()
    with path.open('rb') as stream:
        (length,) = unpack('<Q', stream.read(8))
        if not 1 <= length <= 2 * 1024 ** 2:
            raise ValueError('Invalid safetensors header.')
        header = json.loads(stream.read(length))
        prefix = 'vision_model.'
        selected = {name.removeprefix(prefix): description for name, description in header.items() if name.startswith(prefix)}
        expected = model.state_dict()
        if selected.keys() != expected.keys():
            raise ValueError('Published vision tensor names differ from the reference encoder.')
        values = {}
        for name, tensor in expected.items():
            spec = selected[name]
            start, end = spec['data_offsets']
            if (spec['dtype'] != 'F32' or tuple(spec['shape']) != tuple(tensor.shape) or end - start != 4 * tensor.numel()
                    or start < 0 or 8 + length + end > WEIGHT_BYTES):
                raise ValueError(f'Invalid official tensor {name}.')
            stream.seek(8 + length + start)
            values[name] = torch.frombuffer(bytearray(stream.read(end - start)), dtype=torch.float32).reshape(tensor.shape)
    model.load_state_dict(values, strict=True, assign=True)
    return model.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)


@torch.inference_mode()
def extract(data, ids, path, out, batch):
    out.mkdir(parents=True, exist_ok=True)
    names = {'train': data.train, 'development': data.val}
    split = next((name for name, items in names.items() if np.array_equal(items, ids)), None)
    if split is None:
        raise ValueError('Unexpected feature split.')
    model_contract = {'dataset': data.fingerprint, 'seed': common.SEED, 'source_sha256': sha256(__file__),
                      'published_weights_sha256': WEIGHT_SHA, 'published_revision': REVISION,
                      'architecture_reference': ARCH, 'size': SIZE, 'precision': 'bfloat16',
                      'normalization_mean_std': [.5, .5], 'batch': batch, 'split': split, 'predictions_per_input_rgb': 1,
                      'original_rgb_sha256': read_json(data.root / 'dataset.json')['cache_sha256']['rgb.npy'],
                      'native_crop_sha256': sha256(ASSETS / 'native-crops.npy')}
    archive = out / f'{split}-features.npz'
    manifest = out / f'{split}-features.json'
    if manifest.exists() and archive.exists():
        saved = read_json(manifest)
        if saved != {'source': model_contract, 'feature_sha256': sha256(archive)}:
            raise ValueError('Existing RGB features do not match their source contract.')
    else:
        device = torch.device('cuda')
        vision = load_model(path, device)
        frame_ids = data.view_indices[ids].ravel()
        crop_ids = (ids[:, None] * VIEWS + np.arange(VIEWS)).ravel()
        progress_file = out / f'{split}-progress.json'
        previous = read_json(progress_file) if progress_file.exists() else {'source': model_contract, 'built': {'crop': 0, 'full': 0}}
        if previous['source'] != model_contract:
            raise ValueError('Incomplete extraction uses a different feature contract.')
        built = previous['built']
        if any(not 0 <= value <= len(frame_ids) for value in built.values()):
            raise ValueError('Incomplete extraction has invalid frame positions.')
        atomic_json(progress_file, previous)
        stored = {}
        for name in FEATURES:
            partial = out / f'{split}-{name}.npy'
            prior_rows = built['crop' if name == 'parts' else name]
            if prior_rows and not partial.exists():
                raise ValueError('A checkpointed feature group lost its partial array.')
            data_shape = (len(frame_ids), WIDTH)
            stored[name] = np.lib.format.open_memmap(partial, mode='r+' if partial.exists() else 'w+',
                                                     dtype=np.float32, shape=data_shape)
            if stored[name].dtype != np.float32 or stored[name].shape != data_shape:
                raise ValueError('The resumed feature array has changed dtype or shape.')
        banks = {'crop': (np.load(ASSETS / 'native-crops.npy', mmap_mode='r'), crop_ids),
                 'full': (data.rgb_cache(), frame_ids)}
        for name, (images, rows) in banks.items():
            if images.dtype != np.uint8 or images.shape[1:] != (SIZE, SIZE, 3):
                raise ValueError('Unexpected original RGB pixel cache.')
            for start in range(built[name], len(rows), batch):
                take = rows[start:start + batch]
                pixels = torch.from_numpy(images[take]).to(device).permute(0, 3, 1, 2)
                image = ((pixels.float() / 255. - .5) / .5).to(torch.bfloat16)
                pooled, tokens = vision(image)
                if start == built[name] == 0:
                    replay, _ = vision(image[:1])
                    torch.testing.assert_close(replay[0].float(), pooled[0].float(), atol=.05, rtol=.02)
                stored[name][start:start + len(take)] = pooled.float().cpu().numpy()
                if name == 'crop':
                    coverage = F.avg_pool2d((pixels.amax(1, keepdim=True) > 2).float(), PATCH, PATCH).flatten(1)
                    if (coverage.sum(1) <= 0.).any():
                        raise ValueError('The published crop cache contains an empty image.')
                    parts = (tokens.float() * coverage[..., None]).sum(1) / coverage.sum(1, keepdim=True)
                    stored['parts'][start:start + len(take)] = parts.cpu().numpy()
                stop = start + len(take)
                if stop - built[name] >= 1024 or stop == len(rows):
                    for key in (('crop', 'parts') if name == 'crop' else ('full',)):
                        stored[key].flush()
                    built[name] = stop
                    atomic_json(progress_file, previous)
                    print(f'{split} {name}: {stop}/{len(rows)} RGBs.', flush=True)
        if not all(np.isfinite(x).all() for x in stored.values()):
            raise ValueError('The frozen encoder produced nonfinite features.')
        partial = archive.with_suffix('.partial.npz')
        np.savez(partial, ids=ids, frames=data.view_indices[ids], **stored)
        partial.replace(archive)
        atomic_json(manifest, {'source': model_contract, 'feature_sha256': sha256(archive)})
    with np.load(archive, allow_pickle=False) as found:
        np.testing.assert_array_equal(found['ids'], ids)
        np.testing.assert_array_equal(found['frames'], data.view_indices[ids])
        return [found[name].reshape(len(ids), VIEWS, WIDTH) for name in FEATURES]


def predict(data, dino, siglip, outline, geometry, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Each training object and its 20 images stay in separate grouped folds.')
    label = np.log1p(data.targets[fit].astype(np.float64))
    old_kernel = common.visual_kernel(dino, fit, held)
    new_kernel = common.visual_kernel(siglip, fit, held)
    geometry_kernel = [a * .4 + b * common.GEO_WEIGHT for a, b in zip(common.physical_kernel(outline, fit, held),
                       common.physical_kernel(geometry, fit, held), strict=True)]
    records = {}
    for mode, weight in zip(MODES, (0., 1., .5, .25), strict=True):
        gram, cross = [np.asarray(a * (1. - weight) + b * weight + c) for a, b, c in
                       zip(old_kernel, new_kernel, geometry_kernel, strict=True)]
        logged, _ = common.readout(gram, cross, label)
        records[mode] = np.expm1(logged.clip(0., 9.3)).reshape(len(held), VIEWS, 2)
    return records


def select(data, arms, strong, energy_slots, strong_energy):
    chosen, candidates = [], []
    truth = data.targets[data.train, None].astype(np.float64)
    by_fold = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    exact = np.arange(len(data.train))[:, None], energy_slots
    for endpoint in (0, 1):
        records = []
        a = arms['dino'][..., endpoint]
        for variant in MODES[1:]:
            b = arms[variant][..., endpoint]
            references = {'matched': (a, a, b), 'shape_trust': (strong[..., endpoint], a, b)}
            if endpoint == 1:
                references['exact_energy_views'] = (strong_energy, a[exact], b[exact])
            for weight in STRENGTHS:
                proof = {}
                for name, (anchor, control, candidate) in references.items():
                    shifted = common.transfer(anchor, control, candidate, weight) if weight else anchor
                    delta = (np.abs(shifted - truth[..., endpoint]) - np.abs(anchor - truth[..., endpoint])).mean(1)
                    fold = [float(delta[group].mean()) for group in by_fold]
                    proof[name] = {'change': float(delta.mean()), 'folds': fold, 'wins': sum(x < 0. for x in fold)}
                eligible = weight == 0. or all(row['wins'] >= 4 and row['change'] < 0. for row in proof.values())
                records.append({'variant': variant, 'strength': weight, 'evidence': proof, 'eligible': eligible,
                                'worst_change': max(row['change'] for row in proof.values())})
        candidates.append(records)
        chosen.append(min((r for r in records if r['eligible']), key=lambda r: r['worst_change']))
    return chosen, candidates


def run(args):
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    dino, outline, visual_hash = common.rgb_inputs(data)
    geometry, geometry_stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    train_features = extract(data, data.train, args.weights, args.output, args.batch)
    bank = [np.zeros((len(data.objects), VIEWS, WIDTH), dtype=np.float32) for _ in FEATURES]
    for dst, src in zip(bank, train_features, strict=True):
        dst[data.train] = src
    lock_path = args.output / 'training-lock.json'
    fit_archive = args.output / 'training-oof.npz'
    protocol = {'dataset': data.fingerprint, 'seed': common.SEED, 'code_sha256': sha256(__file__),
                'anchor_sha256': sha256(surface.PARENT), 'dino_features_sha256': visual_hash,
                'moge_features_sha256': geometry_stamp['features_sha256'], 'outline_sha256': sha256(common.FOREGROUND),
                'siglip_train_manifest_sha256': sha256(args.output / 'train-features.json'),
                'incumbent_training_oof_sha256': sha256(surface.trust.OUTPUT / 'training-oof.npz'),
                'signature_of_incumbent_training': sha256(surface.trust.OUTPUT / 'training-lock.json'),
                'test_evaluations': 0, 'images_per_prediction': 1}
    if args.stage == 'train':
        if lock_path.exists() or fit_archive.exists():
            raise FileExistsError('This SigLIP2 training experiment is already locked.')
        oof = {mode: np.full((len(data.train), VIEWS, 2), np.nan) for mode in MODES}
        proof = []
        for fit, held in data.folds(common.SEED):
            forecasts = predict(data, dino, bank, outline, geometry, fit, held)
            for mode in MODES:
                oof[mode][np.searchsorted(data.train, held)] = forecasts[mode]
            proof.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
            print(f'SigLIP2 original training fold {len(proof)}/5 complete.', flush=True)
        if any(not np.isfinite(x).all() for x in oof.values()):
            raise ValueError('The original training ledger is incomplete.')
        strong, slots, energy = surface.updated_reference(data)
        choices, grid = select(data, oof, strong, slots, energy)
        np.savez_compressed(fit_archive, ids=data.train, frames=data.view_indices[data.train], **oof)
        record = {'protocol': protocol, 'training_oof_sha256': sha256(fit_archive), 'choices': choices, 'grid': grid,
                  'grouped_folds': proof, 'development_evaluations': 0,
                  'mae_ml_kcal': {key: np.abs(value - data.targets[data.train, None]).mean((0, 1)).tolist() for key, value in oof.items()}}
        atomic_json(lock_path, record)
        print(record['mae_ml_kcal'], [(x['variant'], x['strength']) for x in choices], flush=True)
        return
    lock = read_json(lock_path)
    if lock['protocol'] != protocol or lock['training_oof_sha256'] != sha256(fit_archive):
        raise ValueError('The training-only feature lock changed before development scoring.')
    if not any(r['strength'] for r in lock['choices']):
        print('No nonzero transfer passed the grouped gate. Development scoring skipped.', flush=True)
        return
    if (args.output / 'results.json').exists():
        raise FileExistsError('This SigLIP2 experiment has already scored development.')
    development_features = extract(data, data.val, args.weights, args.output, args.batch)
    for dst, src in zip(bank, development_features, strict=True):
        dst[data.val] = src
    outcomes = predict(data, dino, bank, outline, geometry, data.train, data.val)
    anchor = open_ledger(surface.PARENT, data)
    proposed = anchor.copy()
    for j, recipe in enumerate(lock['choices']):
        if recipe['strength']:
            proposed[..., j] = common.transfer(anchor[..., j], outcomes['dino'][..., j],
                                               outcomes[recipe['variant']][..., j], recipe['strength'])
    ledger = args.output / 'locked-predictions.csv'
    save_predictions(ledger, data, proposed, data.val)
    replay = open_ledger(ledger, data)
    np.testing.assert_array_equal(replay, proposed)
    record = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, replay, data.val),
              'paired': paired(data, anchor, replay), 'training_lock_sha256': sha256(lock_path),
              'development_features_sha256': sha256(args.output / 'development-features.npz'),
              'ledger_sha256': sha256(ledger), 'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(args.output / 'results.json', record)
    print(f"Locked SigLIP2 score: {record['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=96)
    run(parser.parse_args())
