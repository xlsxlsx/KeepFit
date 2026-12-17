"""Test caption-based portion-size directions on the frozen SigLIP2 image space."""

import argparse
import json
from pathlib import Path
from struct import unpack
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_phase4_geo_reference as reference
from . import metafood3d_v2_phase4_siglip as siglip
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = siglip.OUTPUT / 'amount-text'
TOKENIZER = Path('models/portionnet/pretrained/siglip2-tokenizer.json')
TOKENIZER_SHA = 'cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322'
TOKENIZER_DEPS = Path('.cache/siglip2-tokenizer-deps')
common = siglip.common
WIDTH = siglip.WIDTH
DEFINITIONS = ('a photo of {food}.', 'a small serving of {food}.', 'a large serving of {food}.',
               'a small amount of {food}.', 'a large amount of {food}.',
               'a few pieces of {food}.', 'many pieces of {food}.')
GENERIC = (('a tiny amount of food.', 'a large amount of food.'), ('a small serving of food.', 'a large serving of food.'),
           ('a few pieces of food.', 'many pieces of food.'), ('a single small bite of food.', 'a large pile of food.'))
ALIASES = {'Almond(bowl)': 'almonds in a bowl', 'Blueberry(bowl)': 'blueberries in a bowl',
           'Corn(bowl)': 'corn in a bowl', 'Corn_Stick': 'cornbread sticks', 'Mac': 'macaroni and cheese',
           'French_Fry': 'french fries', 'Pasta_mixed_dishes': 'pasta with sauce', 'Melons': 'melon chunks'}
ARMS = ('matched', 'generic', 'food-conditioned', 'all-text')


@torch.inference_mode()
def text_vectors(prompts, weights, tokenizer_path):
    if sha256(tokenizer_path) != TOKENIZER_SHA or sha256(weights) != siglip.WEIGHT_SHA:
        raise ValueError('Published SigLIP2 weights or tokenizer hash changed.')
    sys.path.insert(0, str(TOKENIZER_DEPS.resolve()))
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = np.asarray([item.ids for item in tokenizer.encode_batch(list(prompts))], dtype=np.int64)
    if ids.shape != (len(prompts), 64) or not np.all(np.sum(ids == tokenizer.token_to_id('<eos>'), axis=1) == 1):
        raise ValueError('The official tokenizer must provide one EOS and 64 positions per prompt.')

    def load(spec, stream, offset):
        start, stop = spec['data_offsets']
        length = stop - start
        if spec['dtype'] != 'F32' or length != 4 * np.prod(spec['shape']) or start < 0 or offset + stop > siglip.WEIGHT_BYTES:
            raise ValueError('Invalid text tensor header.')
        stream.seek(offset + start)
        return torch.frombuffer(bytearray(stream.read(length)), dtype=torch.float32).reshape(spec['shape'])

    with weights.open('rb') as stream:
        (header_length,) = unpack('<Q', stream.read(8))
        header = json.loads(stream.read(header_length))
        offset = header_length + 8
        prefix = 'text_model.'
        token_key = prefix + 'embeddings.token_embedding.weight'
        token_embedding = header[token_key]
        state = {key.removeprefix(prefix): load(spec, stream, offset) for key, spec in header.items()
                 if key.startswith(prefix) and key != token_key}
        token_bank = np.memmap(weights, mode='r', offset=offset + token_embedding['data_offsets'][0],
                               shape=tuple(token_embedding['shape']), dtype='<f4')
        vectors = []
        for tokens in np.array_split(ids, int(np.ceil(len(ids) / 64))):
            attention_mask = torch.from_numpy(tokens != tokenizer.token_to_id('<pad>'))[:, None, None, :]
            x = torch.as_tensor(token_bank[tokens]) + state['embeddings.position_embedding.weight']
            for block in range(siglip.BLOCKS):
                layer = f'encoder.layers.{block}.'

                def normalize(values, name):
                    return F.layer_norm(values, (WIDTH,), state[layer + name + '.weight'], state[layer + name + '.bias'], 1.e-6)

                def linear(values, name):
                    return F.linear(values, state[layer + name + '.weight'], state[layer + name + '.bias'])

                source = normalize(x, 'layer_norm1')
                q, k, v = (linear(source, f'self_attn.{part}_proj').reshape(len(x), 64, siglip.HEADS, -1).transpose(1, 2)
                           for part in ('q', 'k', 'v'))
                read = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
                x = x + linear(read.transpose(1, 2).reshape_as(x), 'self_attn.out_proj')
                hidden = F.gelu(linear(normalize(x, 'layer_norm2'), 'mlp.fc1'), approximate='tanh')
                x = x + linear(hidden, 'mlp.fc2')
            pooled = F.layer_norm(x[:, -1], (WIDTH,), state['final_layer_norm.weight'], state['final_layer_norm.bias'], 1.e-6)
            vectors.append(F.normalize(F.linear(pooled, state['head.weight'], state['head.bias']), dim=-1).numpy())
            if len(vectors) % 4 == 0 or sum(len(x) for x in vectors) == len(prompts):
                print(f'Encoded {sum(len(x) for x in vectors)}/{len(prompts)} locked captions.', flush=True)
    return np.concatenate(vectors)


def captions(data, args):
    labels = tuple(ALIASES.get(label, label.replace('_', ' ').replace('-', ' ')).lower() for label in data.labels)
    prompts = tuple(prompt.format(food=label) for label in labels for prompt in DEFINITIONS) + tuple(x for pair in GENERIC for x in pair)
    archive = args.output / 'caption-features.npz'
    marker = archive.with_suffix('.json')
    plan = {'dataset': data.fingerprint, 'prompts': list(prompts), 'weights_sha256': siglip.WEIGHT_SHA,
            'tokenizer_sha256': TOKENIZER_SHA, 'encoder_reference': siglip.ARCH, 'source_sha256': sha256(__file__)}
    if archive.exists() and marker.exists():
        if read_json(marker) != {'source': plan, 'sha256': sha256(archive)}:
            raise ValueError('Cached text features differ from the locked caption source.')
        with np.load(archive, allow_pickle=False) as src:
            return src['vectors']
    encoded = text_vectors(prompts, args.weights, args.tokenizer)
    if encoded.shape != (len(prompts), WIDTH) or not np.isfinite(encoded).all():
        raise ValueError('Incomplete frozen text embedding output.')
    np.savez(archive, vectors=encoded)
    atomic_json(marker, {'source': plan, 'sha256': sha256(archive)})
    return encoded


def scalar_signals(visual, vectors, classes):
    words = vectors[:classes * len(DEFINITIONS)].reshape(classes, len(DEFINITIONS), WIDTH)
    generic = vectors[classes * len(DEFINITIONS):].reshape(-1, 2, WIDTH)
    visual = [common.unit(x) for x in visual[:2]]
    neutral = .5 * (visual[0] + visual[1]) @ words[:, 0].T
    nearest = np.argpartition(neutral, -4, axis=-1)[..., -4:]
    weights = np.take_along_axis(neutral, nearest, axis=-1)
    affinity = np.exp(24. * (weights - weights.max(-1, keepdims=True)))
    affinity /= affinity.sum(-1, keepdims=True)
    basic = [x @ common.unit(generic[:, 1] - generic[:, 0]).T for x in visual]
    own = []
    for x in visual:
        for a, b in ((1, 2), (3, 4), (5, 6)):
            scores = x @ common.unit(words[:, b] - words[:, a]).T
            own.append((np.take_along_axis(scores, nearest, axis=-1) * affinity).sum(-1))
    generic_full = np.concatenate((*basic, basic[1] - basic[0]), axis=-1)
    class_full = np.stack(own, axis=-1)
    return generic_full, np.concatenate((class_full, class_full[..., 3:] - class_full[..., :3]), axis=-1)


def predict(data, visual, outline, geometry, signal, fitted, query):
    if np.intersect1d(fitted, query).size or not np.isin(fitted, data.train).all():
        raise ValueError('Training identities cannot enter the query folds.')
    targets = np.log1p(data.targets[fitted].astype(np.float64))
    shared = [common.visual_kernel(visual, fitted, query), common.physical_kernel(outline, fitted, query),
              common.physical_kernel(geometry, fitted, query)]
    control = [a + .4 * b + common.GEO_WEIGHT * c for a, b, c in zip(*shared, strict=True)]
    txt = [common.physical_kernel(x, fitted, query) for x in signal]
    kernels = [control, [v + .3 * a for v, a in zip(control, txt[0], strict=True)],
               [v + .3 * a for v, a in zip(control, txt[1], strict=True)],
               [v + .15 * (a + b) for v, a, b in zip(control, *txt, strict=True)]]
    outcomes = {}
    for name, (gram, cross) in zip(ARMS, kernels, strict=True):
        prediction, _ = common.readout(gram, cross, targets)
        outcomes[name] = np.expm1(prediction.clip(0., 9.3)).reshape(len(query), VIEWS, 2)
    return outcomes


def run(args):
    torch.set_num_threads(8)
    data = Development.load(common.PREPARED)
    args.output.mkdir(parents=True, exist_ok=True)
    vectors = captions(data, args)
    dino, outline, dino_sha = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(siglip.dense.DENSE, data, siglip.dense.WEIGHT_SHA256)
    source = siglip.extract(data, data.train, args.weights, siglip.OUTPUT, args.batch)
    train_signals = scalar_signals(source, vectors, len(data.labels))
    inputs = [np.zeros((len(data.objects), VIEWS, x.shape[-1]), np.float32) for x in train_signals]
    for dest, values in zip(inputs, train_signals, strict=True):
        dest[data.train] = values
    declaration = {'seed': common.SEED, 'dataset': data.fingerprint, 'anchor_sha256': sha256(reference.ANCHOR),
                   'dino_sha256': dino_sha, 'moge3_sha256': stamp['features_sha256'],
                   'siglip_train_sha256': sha256(siglip.OUTPUT / 'train-features.npz'),
                   'caption_archive_sha256': sha256(args.output / 'caption-features.npz'),
                   'source_sha256': sha256(__file__), 'images_per_prediction': 1, 'test_evaluations': 0}
    lock, archive = args.output / 'training-lock.json', args.output / 'training-oof.npz'
    if args.stage == 'train':
        if archive.exists() or lock.exists():
            raise FileExistsError('The text-control training experiment is already complete.')
        proof = []
        out = {x: np.full((len(data.train), VIEWS, 2), np.nan) for x in ARMS}
        for fit, held in data.folds(common.SEED):
            for name, values in predict(data, dino, outline, geometry, inputs, fit, held).items():
                out[name][np.searchsorted(data.train, held)] = values
            proof.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
        if not all(np.isfinite(x).all() for x in out.values()):
            raise ValueError('Training fold coverage is incomplete.')
        strong, slots, exact_energy = reference.updated_reference(data)
        remapped = {name: x for name, x in zip(siglip.MODES, out.values(), strict=True)}
        picks, scan = siglip.select(data, remapped, strong, slots, exact_energy)
        keys = dict(zip(siglip.MODES, ARMS, strict=True))
        for records in scan:
            for row in records:
                row['variant'] = keys[row['variant']]
        np.savez_compressed(archive, ids=data.train, source_frames=data.view_indices[data.train], **out)
        mae = {key: np.abs(pred - data.targets[data.train, None]).mean((0, 1)).tolist() for key, pred in out.items()}
        atomic_json(lock, {'plan': declaration, 'training_oof_sha256': sha256(archive), 'grouped_folds': proof,
                           'selected': picks, 'grid': scan, 'mae_ml_kcal': mae, 'development_evaluations': 0})
        print('SigLIP2 portion caption OOF:', mae, picks, flush=True)
        return

    signed = read_json(lock)
    if signed['plan'] != declaration or signed['training_oof_sha256'] != sha256(archive):
        raise ValueError('Caption predictor training lock changed.')
    if not any(row['strength'] for row in signed['selected']):
        print('No caption correction qualified for development scoring.', flush=True)
        return
    path = args.output / 'results.json'
    if path.exists():
        raise FileExistsError(path)
    dev = siglip.extract(data, data.val, args.weights, siglip.OUTPUT, args.batch)
    for dest, values in zip(inputs, scalar_signals(dev, vectors, len(data.labels)), strict=True):
        dest[data.val] = values
    panel = predict(data, dino, outline, geometry, inputs, data.train, data.val)
    anchor = open_ledger(reference.ANCHOR, data)
    outcome = anchor.copy()
    for index, spec in enumerate(signed['selected']):
        if spec['strength']:
            outcome[..., index] = common.transfer(anchor[..., index], panel['matched'][..., index],
                                                   panel[spec['variant']][..., index], spec['strength'])
    ledger = args.output / 'locked-predictions.csv'
    save_predictions(ledger, data, outcome, data.val)
    replay = open_ledger(ledger, data)
    np.testing.assert_array_equal(replay, outcome)
    atomic_json(path, {'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
                      'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, replay, data.val),
                      'paired': paired(data, anchor, replay), 'development_evaluations': 1, 'test_evaluations': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--weights', type=Path, default=siglip.WEIGHTS)
    parser.add_argument('--tokenizer', type=Path, default=TOKENIZER)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=96)
    run(parser.parse_args())
