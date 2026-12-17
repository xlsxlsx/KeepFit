"""Check local DINO patch distributions for information beyond pooled same-image RGB."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_dino_large as dino
from . import metafood3d_v2_phase3_view_kernel as reference
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_native_dino_features import CHECKPOINT, SOURCE
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase3-patch-distribution-v1'
ARMS = ('global', 'local-mean', 'local-distribution')
PATCH_DIMENSIONS = 128
WEIGHTS = (0., .125, .25, .50, .75, 1.)


@torch.inference_mode()
def extract(data, frames, batch):
    device = torch.device('cuda')
    net = dino.load_model(CHECKPOINT, SOURCE, device, torch.bfloat16)
    rng = np.random.default_rng(common.SEED)
    rotation = torch.from_numpy(rng.standard_normal((dino.DIMENSION, PATCH_DIMENSIONS)).astype(np.float32)).to(device)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    scale = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    cache = data.rgb_cache()
    first_order, distributions = [], []
    rows = frames.ravel()
    for start in range(0, len(rows), batch):
        pixels = torch.from_numpy(cache[rows[start:start + batch]]).to(device).permute(0, 3, 1, 2)
        area = F.avg_pool2d((pixels.amax(1, keepdim=True) > 2).float(), dino.PATCH, dino.PATCH).flatten(1)
        weight = area / area.sum(1, keepdim=True).clamp_min(.01)
        rgb = ((pixels.float() / 255 - mean) / scale).to(torch.bfloat16)
        tokens = net.forward_features(rgb)['x_norm_patchtokens'].float()
        projected = F.normalize(tokens, dim=-1) @ rotation
        center = (weight[..., None] * projected).sum(1)
        # Center on this image's own patch mean so the comparison isolates higher moments.
        residual = projected - center[:, None]
        spread = (weight[..., None] * residual.square()).sum(1).clamp_min(0.).sqrt()
        characteristic = (weight[..., None] * torch.cos(2. * residual)).sum(1)
        first_order.append(center.cpu().numpy())
        distributions.append(torch.cat((spread, characteristic), dim=1).cpu().numpy())
        stop = min(start + batch, len(rows))
        if stop % 512 == 0 or stop == len(rows):
            print(f'Local DINOv2 distribution: {stop}/{len(rows)} single RGBs.', flush=True)
    return {key: np.concatenate(parts).reshape(*frames.shape, -1)
            for key, parts in (('local-mean', first_order), ('local-distribution', distributions))}


def numeric_kernel(fit, held):
    width = fit.shape[-1]
    low, center, high = np.quantile(fit.reshape(-1, width), (.05, .5, .95), axis=0).astype(np.float32)
    scale = ((high - low) / 3.2897).clip(.025)
    known = np.median(((fit - center) / scale).clip(-5., 5.), axis=1)
    query = ((held.reshape(-1, width) - center) / scale).clip(-5., 5.)

    def similarity(left, right):
        dot = left @ right.T / width
        dist = (np.square(left).mean(1, keepdims=True) + np.square(right).mean(1) - 2. * dot).clip(0.)
        return .25 * dot + np.exp(-.65 * dist)

    return similarity(known, known), similarity(query, known)


def kernels(training, query):
    visual_fit, visual_held = 0., 0.
    for fit, held, weight in zip(training[:3], query[:3], (.5, .25, .25), strict=True):
        center = fit.mean((0, 1))
        a, b = common.unit(fit.mean(1) - center), common.unit(held.reshape(-1, held.shape[-1]) - center)
        fit_cosine, held_cosine = a @ a.T, b @ a.T
        visual_fit += weight * (fit_cosine + np.exp(3. * (fit_cosine - 1.)))
        visual_held += weight * (held_cosine + np.exp(3. * (held_cosine - 1.)))
    outline_fit, outline_held = numeric_kernel(training[3], query[3])
    geom_fit, geom_held = numeric_kernel(training[4], query[4])
    gram = visual_fit + .4 * outline_fit + common.GEO_WEIGHT * geom_fit
    cross = visual_held + .4 * outline_held + common.GEO_WEIGHT * geom_held
    mean_fit, mean_held = numeric_kernel(training[5], query[5])
    spread_fit, spread_held = numeric_kernel(training[6], query[6])
    return {'global': (gram, cross), 'local-mean': (gram + .3 * mean_fit, cross + .3 * mean_held),
            'local-distribution': (gram + .3 * mean_fit + .3 * spread_fit, cross + .3 * mean_held + .3 * spread_held)}


def predict(data, training_features, query_features, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Original training specimens must be held out in their entirety.')
    labels = np.log1p(data.targets[fit].astype(np.float64))
    out = {}
    for key, (gram, cross) in kernels(training_features, query_features).items():
        logged, _ = common.readout(gram, cross, labels)
        out[key] = np.expm1(logged.clip(0., 9.3)).reshape(len(held), query_features[0].shape[1], 2)
    return out


def select(data, oof, strong):
    partitions = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    y = data.targets[data.train, None]
    candidates, choices = [], []
    for index in (0, 1):
        options = []
        for control, candidate in (('global', 'local-mean'), ('local-mean', 'local-distribution'),
                                   ('global', 'local-distribution')):
            a, b = oof[control][..., index], oof[candidate][..., index]
            for weight in WEIGHTS:
                evidence = []
                for anchor in (a, strong[..., index]):
                    shifted = common.transfer(anchor, a, b, weight) if weight else anchor
                    error_delta = (np.abs(shifted - y[..., index]) - np.abs(anchor - y[..., index])).mean(1)
                    grouped = [float(error_delta[part].mean()) for part in partitions]
                    evidence.append({'mean_change': float(error_delta.mean()), 'fold_changes': grouped,
                                     'fold_wins': sum(value < 0 for value in grouped)})
                eligible = weight == 0. or all(v['fold_wins'] >= 4 and v['mean_change'] < 0. for v in evidence)
                options.append({'control': control, 'candidate': candidate, 'strength': weight, 'eligible': eligible,
                                'matched_and_strong': evidence, 'worst_change': max(v['mean_change'] for v in evidence)})
        choices.append(min((r for r in options if r['eligible']), key=lambda r: r['worst_change']))
        candidates.append(options)
    return choices, candidates


def run(args):
    data = Development.load(common.PREPARED)
    rgb, outline, rgb_sha = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    full_strong, slots, strong_energy, provenance = reference.strong_reference(data)
    frames = data.view_indices[data.train[:, None], slots]
    checkpoint_hash = sha256(CHECKPOINT)
    if checkpoint_hash != dino.HF_SHA:
        raise ValueError('DINOv2-L checkpoint differs from the original released weights.')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    feature_path = output / 'patch-features.npz'
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1,
            'checkpoint_sha256': checkpoint_hash, 'code_sha256': sha256(__file__), 'global_rgb_sha256': rgb_sha,
            'moge_sha256': stamp['features_sha256'], 'prepared_rgb_sha256': read_json(data.root / 'dataset.json')['cache_sha256']['rgb.npy'],
            'original_training_frames': frames.tolist(), 'train_descriptors': ['projected token mean', 'central second moment', 'centered cosine moment'],
            'test_evaluations': 0, 'batch': args.batch, 'reference_oof': provenance}
    plan_path = output / 'plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Experiment protocol differs from the original extraction.')
    if not plan_path.exists():
        atomic_json(plan_path, plan)
    local = {k: None for k in ARMS[1:]}
    if args.stage == 'train' and not feature_path.exists():
        local = extract(data, frames, args.batch)
        np.savez_compressed(feature_path, ids=data.train, frames=frames, **local)
    with np.load(feature_path, allow_pickle=False) as features:
        np.testing.assert_array_equal(features['ids'], data.train)
        np.testing.assert_array_equal(features['frames'], frames)
        local = {name: features[name] for name in local}

    point_features = [*rgb, outline, geometry]
    training_features = [x[data.train[:, None], slots] for x in point_features] + [local[name] for name in ARMS[1:]]

    lock_path = output / 'training-lock.json'
    if args.stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        oof = {arm: np.full((*frames.shape, 2), np.nan) for arm in ARMS}
        for fold, (fit, held) in enumerate(data.folds(common.SEED), 1):
            known = np.searchsorted(data.train, fit)
            indices = np.searchsorted(data.train, held)
            outcomes = predict(data, [x[known] for x in training_features], [x[indices] for x in training_features], fit, held)
            for name, values in outcomes.items():
                oof[name][indices] = values
            print(f'Training patch fold {fold}/5 complete.', flush=True)
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Patch OOF predictions are incomplete.')
        strong = full_strong[np.arange(len(slots))[:, None], slots].copy()
        strong[..., 1] = strong_energy
        choice, trials = select(data, oof, strong)
        oof_path = output / 'training-oof.npz'
        np.savez_compressed(oof_path, ids=data.train, frames=frames, strong=strong, **oof)
        lock = {'plan_sha256': sha256(plan_path), 'feature_sha256': sha256(feature_path), 'oof_sha256': sha256(oof_path),
                'chosen': choice, 'trials': trials, 'test_evaluations': 0, 'development_evaluations': 0,
                'mae_ml_kcal': {k: np.abs(x - data.targets[data.train, None]).mean((0, 1)).tolist() for k, x in oof.items()}}
        atomic_json(lock_path, lock)
        print(lock['mae_ml_kcal'], [(r['candidate'], r['strength']) for r in choice], flush=True)
        return

    lock = read_json(lock_path)
    if (lock['plan_sha256'] != sha256(plan_path) or lock['feature_sha256'] != sha256(feature_path)
            or lock['oof_sha256'] != sha256(output / 'training-oof.npz')):
        raise ValueError('Patch features or OOF lock changed.')
    if not any(row['strength'] > 0. for row in lock['chosen']):
        print('No transfer passed the training-only gate. Development scoring skipped.', flush=True)
        return
    if (output / 'results.json').exists():
        raise FileExistsError('The locked candidate has already been evaluated.')
    dev = extract(data, data.view_indices[data.val], args.batch)
    query_features = [x[data.val] for x in point_features] + [dev[name] for name in ARMS[1:]]
    arms = predict(data, training_features, query_features, data.train, data.val)
    anchor = open_ledger(reference.ANCHOR, data)
    result = anchor.copy()
    for i, recipe in enumerate(lock['chosen']):
        if recipe['strength']:
            result[..., i] = common.transfer(anchor[..., i], arms[recipe['control']][..., i],
                                             arms[recipe['candidate']][..., i], recipe['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    atomic_json(output / 'results.json', {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, result, data.val),
                'paired': paired(data, anchor, result), 'test_evaluations': 0, 'training_lock_sha256': sha256(lock_path),
                'prediction_sha256': sha256(ledger)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args)
