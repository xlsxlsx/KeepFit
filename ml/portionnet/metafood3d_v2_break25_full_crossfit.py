"""Produce seed-7 full-frame predictions from specimen-disjoint training folds."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .dinov2_rgb import load_encoder
from .metafood3d_v2_break25 import GATE, SingleViewRegressor, model_inputs, objective
from .metafood3d_v2_break25 import priors_from_train, training_batches, view_ids
from .metafood3d_v2_break25_dense import FullFrameDepthModel, evaluate
from .metafood3d_v2_break25_large_tune import ANCHOR
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_break25_seeds import ASSETS, DINO_CACHE, WEIGHTS, original_protocol
from .metafood3d_v2_break25 import PROFILES
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-full-crossfit-v1')
SEED = 7
HEADS = ('direct', 'factor', 'half_energy')


def train_fold(args, data, device, common, images, context, truth, labels, depth, fit, held, fold):
    seed_everything(SEED)
    output = args.output / f'fold-{fold}'
    output.mkdir(parents=True, exist_ok=True)
    config = {**common, 'fit_training_objects': fit.tolist(), 'held_training_objects': held.tolist()}
    prediction_file, checkpoint = output / 'predictions.npz', output / 'fold.pt'
    done = output / 'complete.json'
    if done.exists():
        record = read_json(done)
        if (record['protocol'] != config or record['prediction_sha256'] != sha256(prediction_file)
                or record['checkpoint_sha256'] != sha256(checkpoint)):
            raise ValueError(f'Completed fold {fold} no longer matches its training protocol.')
        with np.load(prediction_file, allow_pickle=False) as cache:
            return cache['held'], cache['development']

    train = torch.as_tensor(fit, device=device)
    fitted_frames = view_ids(train)
    shape, visual = context
    visual = model_inputs(visual, fitted_frames)
    depth_value, depth_weight = depth
    surface = depth_value[fitted_frames][depth_weight[fitted_frames] > 0]
    center, scale = surface.mean(), surface.std().clamp_min(1.e-3)
    features = {'full': 768, 'surface': 768, 'crop': 768, 'texture': visual['texture'].shape[1]}
    head = SingleViewRegressor(features, shape[fitted_frames].mean(0), shape[fitted_frames].std(0).clamp_min(.003),
                               priors_from_train(train, labels, truth, shape, len(data.labels)))
    encoder, _ = load_encoder(WEIGHTS, SEED)
    model = FullFrameDepthModel(encoder, head, images, visual['crop'], visual['texture'], shape, 4).to(device)
    trainable_encoder = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': trainable_encoder, 'lr': 2.4e-5},
                             {'params': [*model.regressor.parameters(), *model.depth.parameters()], 'lr': 7.e-4}],
                            weight_decay=.04)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=4.e-6)
    means = truth[train].mean(0)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        began = time.perf_counter()
        total = 0.
        for index in training_batches(train, 3, 16):
            obj = index // VIEWS
            category, quantity, estimated = model(index)
            base = objective(category, quantity, truth[obj], labels[obj], means, 1., 3)
            weight = depth_weight[index]
            surface = ((depth_value[index] - center) / scale).clamp(-6, 6)
            error = F.smooth_l1_loss(estimated, surface, beta=.3, reduction='none')
            loss = base + .27 * (error * weight).sum() / weight.sum().clamp_min(1.)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(index)
        scheduler.step()
        history.append({'epoch': epoch, 'training_loss': total / (len(fit) * 3), 'seconds': time.perf_counter() - began})
        print(f'Full-frame OOF fold {fold}, epoch {epoch}/{args.epochs}, loss {history[-1]["training_loss"]:.5f}', flush=True)
    atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'protocol': config})
    atomic_json(output / 'history.json', history)
    parts = []
    for split in (held, data.val):
        scores = evaluate(model, view_ids(torch.as_tensor(split, device=device)), len(split))
        parts.append(np.stack([scores[name] for name in HEADS], 2))
    stage = prediction_file.with_suffix('.tmp.npz')
    np.savez(stage, held=parts[0], development=parts[1])
    stage.replace(prediction_file)
    atomic_json(done, {'protocol': config, 'prediction_sha256': sha256(prediction_file), 'checkpoint_sha256': sha256(checkpoint)})
    return parts


def prepare(data, device):
    from .metafood3d_v2_under25 import SCRATCH
    from .metafood3d_v2_under25_depth import depth_cache

    protocol, _ = original_protocol('dense')
    rgb = torch.as_tensor(data.rgb_cache()[data.view_indices.ravel()], device=device)
    stamp = read_json(DINO_CACHE.with_suffix('.json'))
    texture_path = ASSETS / 'spatial-texture.npy'
    if (stamp['inputs']['dataset'] != data.fingerprint or sha256(DINO_CACHE) != protocol['rgb_features_sha256']
            or sha256(WEIGHTS) != protocol['weights_sha256']):
        raise ValueError('Original frozen full-frame inputs changed.')
    with np.load(DINO_CACHE, allow_pickle=False) as cache:
        crop = torch.as_tensor(cache['crop'], device=device)
    texture = torch.as_tensor(np.load(texture_path, allow_pickle=False), device=device).flatten(0, 1)
    views = np.concatenate((foreground_cache(data, OLD), np.load(PROFILES, allow_pickle=False)), 2)
    shape = torch.as_tensor(views, device=device).flatten(0, 1)
    raw_depth, raw_mask, depth_path = depth_cache(data, SCRATCH, workers=8)
    if sha256(depth_path) != protocol['train_depth_sha256']:
        raise ValueError('Original training geometry changed.')
    mask = torch.as_tensor(raw_mask, device=device, dtype=torch.float32).unsqueeze(1) / 255
    dm = torch.as_tensor(raw_depth, device=device, dtype=torch.float32).unsqueeze(1)
    weight = F.adaptive_avg_pool2d(mask, (16, 16))
    surface = (F.adaptive_avg_pool2d(dm * mask, (16, 16)) / weight.clamp_min(.001)).flatten(1)
    weight = weight.flatten(1)
    expanded = torch.zeros((len(data.objects) * VIEWS, 256), device=device)
    support = torch.zeros_like(expanded)
    original_train_rows = view_ids(torch.as_tensor(data.train, device=device))
    expanded[original_train_rows], support[original_train_rows] = surface, weight * (weight >= .55)
    hashes = {str(path): sha256(path) for path in (WEIGHTS, DINO_CACHE, texture_path, depth_path, PROFILES)}
    return rgb, (shape, {'crop': crop, 'texture': texture}), (expanded, support), hashes


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    data = Development.load(PREPARED)
    device = torch.device('cuda')
    args.output.mkdir(parents=True, exist_ok=True)
    rgb, context, depth, hashes = prepare(data, device)
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    shape = (len(data.objects), VIEWS, len(HEADS), 2)
    oof = np.full(shape, np.nan, np.float32)
    dev_folds = []
    protocol = {'seed': SEED, 'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)), 'epochs': args.epochs,
                'input_sha256': hashes, 'head_order': list(HEADS), 'images_per_prediction': 1,
                'test_evaluations': 0, 'anchor_sha256': sha256(ANCHOR)}
    for fold, (fit, held) in enumerate(data.folds(SEED), 1):
        if np.intersect1d(fit, held).size or np.intersect1d(np.r_[fit, held], data.val).size or np.isfinite(oof[held]).any():
            raise ValueError('OOF splits must isolate whole training objects and exclude all development objects.')
        a, b = train_fold(args, data, device, protocol, rgb, context, truth, labels, depth, fit, held, fold)
        oof[held] = a
        dev_folds.append(b)
    if not np.isfinite(oof[data.train]).all() or np.isfinite(oof[data.val]).any():
        raise ValueError('OOF predictions failed their coverage check.')
    held = oof[data.train]
    dev = np.mean(dev_folds, 0)
    archive = args.output / 'paired-predictions.npz'
    np.savez(archive, train_ids=data.train, dev_ids=data.val, oof=held, development=dev, development_by_fold=dev_folds)
    choices = np.abs(held - data.targets[data.train, None, None]).mean((0, 1)).argmin(0).tolist()
    chosen = np.stack([dev[..., key, q] for q, key in enumerate(choices)], -1)
    old = open_ledger(ANCHOR, data)
    outcomes = {}
    for name, forecast in [('fold-ensemble', chosen), ('quarter-current', .75 * old + .25 * chosen),
                           ('half-current', .5 * old + .5 * chosen)]:
        ledger = args.output / f'{name}.csv'
        save_predictions(ledger, data, forecast, data.val)
        score = metrics(data, forecast, data.val)
        outcomes[name] = {'metrics': score, 'ledger_sha256': sha256(ledger), 'compared_to_incumbent': paired(data, old, forecast)}
        print(f'Full-frame OOF {name}: {score["selection_score"]:.6%}', flush=True)
    atomic_json(args.output / 'results.json', {'protocol': protocol, 'archive_sha256': sha256(archive),
                'train_oof_chosen_heads': [HEADS[i] for i in choices], 'results': outcomes,
                'passed': any(row['metrics']['selection_score'] <= GATE for row in outcomes.values())})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=9)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
