"""Evaluate food text prompts as single-RGB nutrition supervision on seed 7."""

import argparse
from functools import lru_cache
import gzip
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_crossfit import OUTPUT as CROSSFIT
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_clip_rgb import OUTPUT as CLIP, PUBLIC_SHA, WEIGHTS
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_dino_large import OUTPUT as DINO
from .metafood3d_v2_seed7_density_gate import inputs, softmax, unit
from .metafood3d_v2_seed7_view_distill import ANCHOR
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-clip-text-v1')
VOCAB = Path('models/portionnet/pretrained/clip-bpe-simple-vocab-16e6.txt.gz')
VOCAB_SHA = '924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
CLIP_FEATURES = CLIP / 'clip-b16-features.npz'
DINO_FEATURES = DINO / 'dinov2-large-features.npz'
SEED = 7
PROMPTS = ('a photo of {}.', 'a close-up photo of {}.', 'a serving of {}.', 'a plate of {}.')
ALIASES = {'Almond(bowl)': 'a bowl of almonds', 'Blueberry(bowl)': 'a bowl of blueberries',
           'Corn(bowl)': 'a bowl of corn kernels', 'Corn_Stick': 'cornbread sticks', 'Mac': 'macaroni and cheese',
           'Frankfurter_Sandwich': 'a hot dog sandwich', 'Fried mushrooms': 'breaded fried mushrooms',
           'Green_Bean': 'green beans', 'Pasta_mixed_dishes': 'pasta with sauce',
           'Quickbread': 'a slice of quick bread', 'French_Fry': 'french fries',
           'Salmon_Grill': 'grilled salmon', 'Stew_Beef': 'beef stew', 'Melons': 'melon chunks'}
MODES = {'visual': 0., 'visual_and_text': .65, 'text': 1.}
DIFFERENCE_MODES = {'text_difference': 'text', 'visual_and_text_difference': 'visual_and_text'}
STRENGTHS = (0., .125, .25, .50, .75, 1.)


def tokenize(prompts):
    """Use the released CLIP merge vocabulary for our ASCII food prompts."""
    if sha256(VOCAB) != VOCAB_SHA or any(not label.isascii() for label in prompts):
        raise ValueError('Expected the signed CLIP merge table and ASCII labels.')
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    escaped = sorted(set(range(256)) - set(visible))
    alphabet = [chr(value) for value in visible] + [chr(256 + i) for i in range(len(escaped))]
    bytes_to_symbol = dict(zip(visible + escaped, alphabet, strict=True))
    with gzip.open(VOCAB, 'rt', encoding='utf-8') as source:
        merges = [tuple(line.split()) for line in source.read().splitlines()[1:48895]]
    ranks = {pair: i for i, pair in enumerate(merges)}
    words = alphabet + [letter + '</w>' for letter in alphabet] + [''.join(pair) for pair in merges]
    index = {word: i for i, word in enumerate(words)}

    @lru_cache
    def pieces(text):
        symbols = [bytes_to_symbol[value] for value in text.encode('utf-8')]
        symbols[-1] += '</w>'
        while len(symbols) > 1:
            pairs = zip(symbols, symbols[1:])
            pair = min(pairs, key=lambda item: ranks.get(item, len(ranks)))
            if pair not in ranks:
                break
            merged = []
            start = 0
            while start < len(symbols):
                if tuple(symbols[start:start + 2]) == pair:
                    merged.append(''.join(pair))
                    start += 2
                else:
                    merged.append(symbols[start])
                    start += 1
            symbols = merged
        return [index[symbol] for symbol in symbols]

    tokens = torch.zeros((len(prompts), 77), dtype=torch.long)
    for i, line in enumerate(prompts):
        words = re.findall(r'[a-z]+|[0-9]|[^a-z0-9\s]+', line.lower())
        encoded = [49406] + [piece for word in words for piece in pieces(word)] + [49407]
        tokens[i, :len(encoded)] = torch.tensor(encoded)
    return tokens


@torch.inference_mode()
def text_features(tokens):
    if sha256(WEIGHTS) != PUBLIC_SHA:
        raise ValueError('The CLIP text weights do not match their official SHA-256.')
    # The released TorchScript encode_text forces CUDA. Evaluate the same weights on CPU.
    model = torch.jit.load(str(WEIGHTS), map_location='cpu').eval()
    state = {k: v.float() for k, v in model.state_dict().items() if not k.startswith('visual.')}
    del model
    length = int(tokens.argmax(1).max()) + 1
    tokens = tokens[:, :length]
    features = []
    for chunk in tokens.split(64):
        x = F.embedding(chunk, state['token_embedding.weight']) + state['positional_embedding'][:length]
        for layer in range(12):
            prefix = f'transformer.resblocks.{layer}.'

            def ln(values, name):
                return F.layer_norm(values, (512,), state[prefix + name + '.weight'], state[prefix + name + '.bias'])

            attention = F.linear(ln(x, 'ln_1'), state[prefix + 'attn.in_proj_weight'],
                                 state[prefix + 'attn.in_proj_bias'])
            query, key, value = attention.reshape(len(chunk), length, 3, 8, 64).permute(2, 0, 3, 1, 4)
            values = F.scaled_dot_product_attention(query, key, value, is_causal=True)
            x = x + F.linear(values.transpose(1, 2).reshape(len(chunk), length, 512),
                             state[prefix + 'attn.out_proj.weight'], state[prefix + 'attn.out_proj.bias'])
            hidden = F.linear(ln(x, 'ln_2'), state[prefix + 'mlp.c_fc.weight'], state[prefix + 'mlp.c_fc.bias'])
            x = x + F.linear(hidden * torch.sigmoid(1.702 * hidden), state[prefix + 'mlp.c_proj.weight'],
                             state[prefix + 'mlp.c_proj.bias'])
        x = F.layer_norm(x, (512,), state['ln_final.weight'], state['ln_final.bias'])
        features.append((x[torch.arange(len(chunk)), chunk.argmax(1)] @ state['text_projection']).numpy())
    return unit(np.concatenate(features))


def checked_features(data, path, parts, width):
    marker = read_json(path.with_suffix('.json'))
    source = marker['inputs']
    ordered = np.asarray([row['first_view'] for row in data.objects])[:, None] + np.arange(VIEWS)
    if (marker['sha256'] != sha256(path) or source['dataset'] != data.fingerprint or source['test_views'] != 0
            or source['inference_images_per_row'] != 1 or source['views'] != ordered.size
            or not np.array_equal(data.view_indices, ordered)):
        raise ValueError(f'Original single-image feature identities changed in {path}.')
    with np.load(path, allow_pickle=False) as handle:
        values = [unit(handle[name].reshape(-1, VIEWS, width)) for name in parts]
    if any(value.shape[0] != len(data.objects) or not np.isfinite(value).all() for value in values):
        raise ValueError(f'Invalid feature arrays in {path}.')
    return values


def infer(data, dino, prompt_scores, fit, held):
    # Every support vector uses the 20 images of one training object; each query row is one image.
    def similarities(x):
        center = x[fit].mean((0, 1))
        support = unit(x[fit].mean(1) - center)
        return unit(x[held].reshape(len(held) * VIEWS, -1) - center) @ support.T

    similarity = sum(weight * similarities(x) for weight, x in zip((.55, .20, .25), dino, strict=True))
    training_classes = data.classes[fit]
    counts = np.bincount(training_classes, minlength=len(data.labels))
    class_indicators = np.eye(len(data.labels), dtype=np.float32)[training_classes]
    visual_scores = (softmax(12 * similarity) @ class_indicators) / counts.clip(1) ** .35
    visual_log = np.log(visual_scores.clip(1.e-8))
    log_text = prompt_scores[held].reshape(-1, len(data.labels)) * 35.
    density = data.targets[fit, 1] / data.targets[fit, 0]
    order = density.argsort()
    results = {}
    classifications = {}
    for label, text_weight in MODES.items():
        category_score = (1 - text_weight) * visual_log + text_weight * log_text
        category_score[:, counts == 0] = -1.e4
        classifications[label] = category_score.argmax(1).reshape(len(held), VIEWS)
        weights = softmax(8 * similarity + category_score[:, training_classes] - np.log(counts[training_classes]))
        cdf = weights[:, order].cumsum(1)
        index = (cdf < .5).sum(1).clip(0, len(fit) - 1)
        results[label] = density[order][index].reshape(len(held), VIEWS)
    return results, classifications


def calibrated(base, densities, mode, strength):
    source_energy = base[..., 1]
    if mode in DIFFERENCE_MODES:
        text = densities[DIFFERENCE_MODES[mode]]
        ratio = np.clip(text / densities['visual'].clip(.01), .5, 2.)
        corrected = source_energy * ratio ** strength
    else:
        target_energy = (base[..., 0] * densities[mode]).clip(.25 * source_energy, 4. * source_energy)
        corrected = (1 - strength) * source_energy + strength * target_energy
    return np.stack((base[..., 0], corrected), axis=-1)


def run(output):
    torch.set_num_threads(4)
    seed_everything(SEED)
    data = Development.load(PREPARED)
    output.mkdir(parents=True, exist_ok=True)
    labels = [ALIASES.get(label, label.replace('_', ' ')).lower() for label in data.labels]
    prompts = [template.format(label) for label in labels for template in PROMPTS]
    text = unit(text_features(tokenize(prompts)).reshape(len(labels), len(PROMPTS), 512).mean(1))
    print(f'Encoded {len(prompts)} food text prompts on CPU.', flush=True)
    clip = checked_features(data, CLIP_FEATURES, ('crop', 'full'), 512)
    prompt_scores = (.70 * clip[0] + .30 * clip[1]) @ text.T
    dino = checked_features(data, DINO_FEATURES, ('crop', 'full', 'parts'), 1024)
    _, _, base = inputs(data)
    oof = {label: np.full(base.shape[:2], np.nan) for label in MODES}
    oof_class = {label: np.full(base.shape[:2], -1) for label in MODES}
    for fold, (fit, held) in enumerate(data.folds(SEED), 1):
        densities, predicted_class = infer(data, dino, prompt_scores, fit, held)
        where = np.searchsorted(data.train, held)
        for label in MODES:
            oof[label][where], oof_class[label][where] = densities[label], predicted_class[label]
        print(f'Completed object-disjoint training fold {fold}/5.', flush=True)
    if any(not np.isfinite(values).all() for values in oof.values()):
        raise ValueError('Incomplete out-of-fold estimates.')
    scans = {label: [{'strength': s, 'metrics': metrics(data, calibrated(base, oof, label, s), data.train)}
                     for s in STRENGTHS] for label in (*MODES, *DIFFERENCE_MODES)}
    selected = {label: min(rows, key=lambda row: row['metrics']['selection_score']) for label, rows in scans.items()}
    train_class_top1 = {label: float((oof_class[label] == data.classes[data.train, None]).mean()) for label in MODES}
    lock_path = output / 'training-lock.json'
    atomic_json(lock_path, {'seed': SEED, 'dataset': data.fingerprint, 'training_objects': len(data.train),
                'train_folds': 5, 'images_per_prediction': 1, 'development_used_for_fit_or_selection': False,
                'test_evaluations': 0, 'source_sha256': sha256(Path(__file__)), 'input_sha256': {
                    str(p): sha256(p) for p in (VOCAB, WEIGHTS, CLIP_FEATURES, DINO_FEATURES, CROSSFIT / 'training-oof.npz')},
                'prompts': prompts, 'difference_clip_ratio': [.5, 2.], 'baseline_oof': metrics(data, base, data.train),
                'selected': selected, 'scans': scans, 'train_class_top1': train_class_top1})
    # Freeze all settings before loading the development anchor and applying the readout.
    anchor = open_ledger(ANCHOR, data)
    densities, classifications = infer(data, dino, prompt_scores, data.train, data.val)
    result = {'dataset': data.fingerprint, 'seed': SEED, 'one_rgb': True, 'test_evaluations': 0,
              'reference_sha256': sha256(ANCHOR), 'training_lock_sha256': sha256(lock_path),
              'baseline': metrics(data, anchor, data.val), 'candidates': {}}
    for label in (*MODES, *DIFFERENCE_MODES):
        strength = selected[label]['strength']
        candidate = calibrated(anchor, densities, label, strength)
        path = output / f'{label}.csv'
        save_predictions(path, data, candidate, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), candidate)
        score = metrics(data, candidate, data.val)
        result['candidates'][label] = {'strength': strength, 'metrics': score, 'sha256': sha256(path),
            'class_top1': float((classifications[DIFFERENCE_MODES.get(label, label)] == data.classes[data.val, None]).mean()),
            'paired_vs_incumbent': paired(data, anchor, candidate)}
        print(f'{label}: {score["selection_score"]:.6%} at training-selected blend {strength:.3f}.', flush=True)
    atomic_json(output / 'results.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
