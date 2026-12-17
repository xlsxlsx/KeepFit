"""Re-train the four selected DINOv2 members with locked checkpoints and new seeds."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_break25_dense as full
from . import metafood3d_v2_break25_dino_tune as crop
from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json
from .common import restore_random_state, seed_everything, sha256
from .dinov2_rgb import META_NAME, MODEL_DIR, load_encoder
from .metafood3d_v2_break25 import OUTPUT as CACHE, PROFILES, SingleViewRegressor, model_inputs, objective
from .metafood3d_v2_break25 import priors_from_train, training_batches, view_ids
from .metafood3d_v2_break25_finetune import REFERENCE, reference_predictions
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-seeds-v1')
MOGE = Path('research/portionnet/metafood3d-v2-moge-v1/moge-features.npy')
DINO_CACHE = CACHE / 'dinov2-features.npz'
WEIGHTS = MODEL_DIR / META_NAME
ARMS = ('geometry', 'geometry-moge', 'dense', 'no-depth')


def original_protocol(arm):
    is_crop = arm.startswith('geometry')
    module = crop if is_crop else full
    root = module.OUTPUT / (f'{arm}-seed7' if is_crop else arm)
    protocol = read_json(root / 'protocol.json')
    winner = read_json(root / 'best.json')
    if protocol['source_sha256'] != sha256(Path(module.__file__)) or protocol['seed'] != 7:
        raise ValueError(f'Original source or seed no longer matches {arm}.')
    if (winner['epoch'], winner['choice']) != ((11, 'direct_avg') if is_crop else (7, 'factor_average')):
        raise ValueError(f'Original selected checkpoint or recipe changed for {arm}.')
    return protocol, winner


def raw_inputs(data, is_crop, train_frames, arm, device, reference):
    outline = foreground_cache(data, OLD)
    profiles = np.load(PROFILES, allow_pickle=False)
    if arm == 'geometry-moge':
        info = read_json(MOGE.with_name('feature-summary.json'))
        digest = sha256(MOGE)
        if (info['dataset'] != data.fingerprint or info['features_sha256'] != digest
                or reference['moge_features_sha256'] != digest):
            raise ValueError('MoGe-2 geometry cache no longer matches the original run.')
        shapes = np.load(MOGE, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
        profiles = np.concatenate((profiles, shapes), 2)
    shape = torch.as_tensor(np.concatenate((outline, profiles), 2), device=device).flatten(0, 1)
    column = 'full' if is_crop else 'crop'
    info = read_json(DINO_CACHE.with_suffix('.json'))
    digest = sha256(DINO_CACHE)
    reference_digest = reference['features_sha256' if is_crop else 'rgb_features_sha256']
    if info['inputs']['dataset'] != data.fingerprint or info['sha256'] != digest or reference_digest != digest:
        raise ValueError('Cached DINOv2 features no longer match the original run.')
    with np.load(DINO_CACHE, allow_pickle=False) as cache:
        dino = torch.as_tensor(cache[column], device=device)
    texture = torch.as_tensor(np.load(ASSETS / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    visual = model_inputs({column: dino, 'texture': texture}, train_frames)
    widths = {'crop': 768, 'parts': 768, 'full': 768, 'texture': texture.shape[1]} if is_crop else {
        'full': 768, 'surface': 768, 'crop': 768, 'texture': texture.shape[1]}
    return shape, visual, widths


def setup_model(data, arm, seed, reference, train, labels, targets, device):
    is_crop = arm.startswith('geometry')
    train_frames = view_ids(train)
    shape, visual, widths = raw_inputs(data, is_crop, train_frames, arm, device, reference)
    if is_crop:
        placement, digest = crop.geometry(data, device)
        if digest != reference['geometry_sha256']:
            raise ValueError('The original training extent labels changed.')
        auxiliary = (placement,)
        original_weights = reference['encoder_weights_sha256']
    else:
        depth, support, digest = full.training_depth(data, device)
        if digest != reference['train_depth_sha256']:
            raise ValueError('The original training depth map labels changed.')
        auxiliary = depth, support
        original_weights = reference['weights_sha256']
    if sha256(WEIGHTS) != original_weights:
        raise ValueError('Original DINOv2 weights changed.')
    encoder, _ = load_encoder(WEIGHTS, seed)
    head = SingleViewRegressor(widths, shape[train_frames].mean(0), shape[train_frames].std(0).clamp_min(.003),
                               priors_from_train(train, labels, targets, shape, len(data.labels)))
    if is_crop:
        images = torch.as_tensor(np.load(ASSETS / 'native-crops.npy', mmap_mode='c', allow_pickle=False), device=device)
        model = crop.GeometryDino(encoder, head, images, visual['full'], visual['texture'], shape,
                                  reference['trainable_dino_blocks'], placement[train].mean(0)).to(device)
        params = [{'params': [p for n, p in model.named_parameters() if not n.startswith('network.') and p.requires_grad],
                   'lr': .0008}, {'params': [p for p in model.network.parameters() if p.requires_grad], 'lr': .000022}]
    else:
        images = torch.as_tensor(data.rgb_cache()[data.view_indices.ravel()], device=device)
        model = full.FullFrameDepthModel(encoder, head, images, visual['crop'], visual['texture'], shape,
                                        reference['blocks']).to(device)
        params = [{'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': .000024},
                  {'params': list(model.regressor.parameters()) + list(model.depth.parameters()), 'lr': .0007}]
    return model, params, auxiliary


def batch_loss(model, idx, arm, training, targets, classes, means, auxiliary):
    obj = idx // VIEWS
    if arm.startswith('geometry'):
        return crop.objective(*model(idx), targets[obj], classes[obj], auxiliary[0][obj], means,
                              training['geometry_weight'], training['views_per_training_group'])
    labels, values, estimated_depth = model(idx)
    numeric = objective(labels, values, targets[obj], classes[obj], means, 1., 3)
    depth, support = auxiliary
    weights = support[idx]
    errors = F.smooth_l1_loss(estimated_depth, depth[idx], beta=.3, reduction='none')
    dense = (errors * weights).sum() / weights.sum().clamp_min(1.)
    return numeric + training['depth_coefficient'] * dense


def run_arm(data, args, arm, device):
    source, winner = original_protocol(arm)
    if data.fingerprint != source['dataset']:
        raise ValueError('Original MetaFood3D v2 split changed.')
    is_crop = arm.startswith('geometry')
    folder = args.output / f'seed-{args.seed}' / arm
    folder.mkdir(parents=True, exist_ok=True)
    config = {**source, 'seed': args.seed, 'arm': arm, 'locked_epoch': winner['epoch'],
              'locked_recipe': winner['choice'], 'reference_ledger_sha256': sha256(REFERENCE),
              'training_reference_sha256': source['source_sha256'], 'source_sha256': sha256(Path(__file__)),
              'selection': 'one locked evaluation, no development-dependent checkpoint choice'}
    identity = fingerprint(config)
    final = folder / 'fixed.json'
    if final.exists():
        published = read_json(final)
        if read_json(folder / 'protocol.json') != config or published['ledger_sha256'] != sha256(folder / 'fixed-predictions.csv'):
            raise ValueError(f'Completed evidence does not match this run: {folder}.')
        print(f'Existing locked result verified for seed {args.seed} {arm}.', flush=True)
        return
    seed_everything(args.seed)
    train, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    target = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    means = target[train].mean(0)
    model, parameters, auxiliary = setup_model(data, arm, args.seed, source, train, labels, target, device)
    opt = torch.optim.AdamW(parameters, weight_decay=.04)
    # Stop at the original selected epoch, while preserving the original cosine schedule horizon.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, source['epochs'], eta_min=.000004)
    last = folder / 'last.pt'
    start, history = 1, []
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['signature'] != identity:
            raise ValueError('Saved run belongs to a different locked recipe.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['scheduler'])
        restore_random_state(state['rng'])
        history = state['history']
        start = len(history) + 1
        del state
    atomic_json(folder / 'protocol.json', config)
    n_views = source['views_per_training_group'] if is_crop else 3
    for epoch in range(start, winner['epoch'] + 1):
        began = time.perf_counter()
        model.train()
        total, images = 0., 0
        for idx in training_batches(train, n_views, 16):
            loss = batch_loss(model, idx, arm, source, target, labels, means, auxiliary)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                     3. if is_crop else 4., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(idx)
            images += len(idx)
        schedule.step()
        elapsed = time.perf_counter() - began
        history.append({'epoch': epoch, 'samples': images, 'train_loss': total / images, 'seconds': elapsed,
                        'learning_rates': schedule.get_last_lr()})
        atomic_checkpoint(last, {'signature': identity, 'epoch': epoch, 'model': model.state_dict(),
                                 'optimizer': opt.state_dict(), 'scheduler': schedule.state_dict(),
                                 'history': history, 'rng': random_state()})
        atomic_json(folder / 'training-history.json', history)
        print(f'Seed {args.seed} {arm} epoch {epoch}/{winner["epoch"]}, loss={history[-1]["train_loss"]:.5f}, {elapsed:.1f}s', flush=True)
    evaluate = crop.evaluate if is_crop else full.evaluate
    predictions = evaluate(model, view_ids(dev), len(dev))
    raw = predictions['direct' if is_crop else 'factor']
    blended = .5 * (raw + reference_predictions(data, 'previous_plus_mesh_delta'))
    checkpoint = folder / 'fixed.pt'
    ledger = folder / 'fixed-predictions.csv'
    raw_ledger = folder / 'raw-predictions.csv'
    atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'epoch': winner['epoch'], 'protocol': config})
    save_predictions(ledger, data, blended, data.val)
    save_predictions(raw_ledger, data, raw, data.val)
    result = {'epoch': winner['epoch'], 'recipe': winner['choice'], 'checkpoint_sha256': sha256(checkpoint),
              'ledger_sha256': sha256(ledger), 'raw_ledger_sha256': sha256(raw_ledger),
              'metrics': metrics(data, blended, data.val), 'raw_metrics': metrics(data, raw, data.val)}
    atomic_json(final, result)
    print(f'LOCKED seed {args.seed} {arm}: {result["metrics"]["selection_score"]:.6%}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=(7, 13, 2023))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    options = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    if not torch.cuda.is_available():
        raise RuntimeError('Seed verification requires CUDA.')
    dataset = Development.load(PREPARED)
    for member in options.arms:
        run_arm(dataset, options, member, torch.device('cuda'))
