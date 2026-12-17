"""Train a scale-aware RGB regression head on frozen visual embeddings."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, restore_random_state, seed_everything
from .common import sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import mean_and_std, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS

ARMS = {
    'scale_log': (0., 0.),
    'scale_physical': (1., 0.),
    'scale_geometry': (1., .15),
}


class ScaleHead(nn.Module):
    def __init__(self, feature_dim, shape_mean, shape_std, offsets):
        super().__init__()
        self.register_buffer('shape_mean', shape_mean)
        self.register_buffer('shape_std', shape_std)
        self.register_buffer('offsets', offsets)
        self.appearance = nn.Sequential(nn.Linear(feature_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(.25),
                                        nn.Linear(384, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.15))
        self.geometry = nn.Sequential(nn.Linear(len(shape_mean), 48), nn.LayerNorm(48), nn.GELU())
        self.category = nn.Linear(208, len(offsets))
        self.quantities = nn.Sequential(nn.Linear(208, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.15),
                                        nn.Linear(128, 2))
        self.extents = nn.Linear(208, 3)
        nn.init.zeros_(self.quantities[-1].weight)
        nn.init.zeros_(self.quantities[-1].bias)

    def forward(self, embedding, shape):
        # Scale remains in the full frame even when the appearance stream is cropped.
        projected_scale = 1.5 * shape[:, :1]
        features = torch.cat((self.appearance(embedding),
                              self.geometry((shape - self.shape_mean) / self.shape_std)), dim=-1)
        logits = self.category(features)
        prior = logits.softmax(-1) @ self.offsets
        corrections = self.quantities(features)
        return logits, (projected_scale + prior + corrections).clamp(-6, 9), self.extents(features)


def unit_chunks(features):
    return torch.cat([F.normalize(part, dim=-1) * math.sqrt(part.shape[-1])
                      for part in (features[..., :768], features[..., 768:1280],
                                   features[..., 1280:2048], features[..., 2048:])], -1)


def train_offsets(target, shape, classes, train, categories):
    limits = target[train].log() - 1.5 * shape[train, :, :1].mean(1)
    membership = F.one_hot(classes[train], categories).float()
    return (membership.T @ limits + .75 * limits.median(0).values) / (membership.sum(0)[:, None] + .75)


def training_extents(data, device):
    indices = data.view_indices[data.train, 0] // VIEWS
    with np.load(data.root / 'geometry.npz', allow_pickle=False) as geometry:
        selected = torch.as_tensor(geometry['extents'][indices], device=device).log()
    target = torch.zeros((len(data.objects), 3), device=device)
    target[data.train] = (selected - selected.mean(0)) / selected.std(0, unbiased=False).clamp_min(1e-5)
    return target


def objective(logits, logs, extent, labels, targets, scale, geometry, physical_weight, geometry_weight):
    category = F.cross_entropy(logits, labels, label_smoothing=.05)
    log_loss = F.smooth_l1_loss(logs, targets.log(), beta=.25)
    relative = (logs.exp() - targets) / scale
    physical = F.smooth_l1_loss(relative, torch.zeros_like(relative), beta=.04)
    geometry_loss = F.smooth_l1_loss(extent, geometry, beta=.25)
    return .3 * category + (.30 if physical_weight else 1.) * log_loss + physical_weight * physical + geometry_weight * geometry_loss


@torch.inference_mode()
def evaluate(net, data, rgb, shape, device):
    net.eval()
    logits, predictions, _ = net(rgb[data.val].flatten(0, 1), shape[data.val].flatten(0, 1))
    predictions = predictions.exp().reshape(len(data.val), VIEWS, 2).cpu().numpy()
    report = metrics(data, predictions, data.val)
    classes = torch.as_tensor(data.classes[data.val], device=device).repeat_interleave(VIEWS)
    report['top1'] = float(logits.argmax(-1).eq(classes).float().mean())
    return report, predictions


def fit_arm(args, data, rgb, shape, extent, device, arm, config):
    path = args.output / 'runs' / arm
    path.mkdir(parents=True, exist_ok=True)
    seed_everything(SCREEN_SEED)
    labels = torch.as_tensor(data.classes, device=device)
    target = torch.as_tensor(data.targets, device=device).clamp_min(1e-6)
    scale = target[data.train].mean(0)
    shape_mean, shape_std = mean_and_std(shape[data.train])
    offsets = train_offsets(target, shape, labels, data.train, len(data.labels))
    net = ScaleHead(rgb.shape[-1], shape_mean, shape_std, offsets).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.02)
    image_indices = torch.as_tensor(data.train, device=device).repeat_interleave(VIEWS) * VIEWS
    image_indices += torch.arange(VIEWS, device=device).repeat(len(data.train))
    iterations = math.ceil(len(image_indices) / args.batch_size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .001, args.epochs * iterations, pct_start=.12)
    config = {**config, 'arm': arm, 'weights': ARMS[arm], 'seed': SCREEN_SEED}
    stamp = fingerprint(config)
    last, best = path / 'last.pt', path / 'best.pt'
    history, best_score, start = [], float('inf'), 0
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state['config_fingerprint'] != stamp:
            raise ValueError(f'Configuration changed for {arm}. Use a new output directory.')
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        restore_random_state(state['rng'])
        history, best_score, start = state['history'], state['best_score'], state['epoch']
    atomic_json(path / 'config.json', config)
    rgb_view, features = rgb.flatten(0, 1), shape.flatten(0, 1)
    for epoch in range(start + 1, args.epochs + 1):
        net.train()
        began = time.perf_counter()
        order = image_indices[torch.randperm(len(image_indices), device=device)]
        total = torch.zeros((), device=device)
        for images in order.split(args.batch_size):
            ids = images // VIEWS
            logits, logs, geometry = net(rgb_view[images], features[images])
            loss = objective(logits, logs, geometry, labels[ids], target[ids], scale, extent[ids], *ARMS[arm])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total += loss.detach() * len(images)
        validation, _ = evaluate(net, data, rgb, shape, device)
        entry = {'epoch': epoch, 'train_loss': float(total / len(order)), 'validation': validation,
                 'updates': epoch * iterations, 'seconds': time.perf_counter() - began}
        history.append(entry)
        score = validation['selection_score']
        if score < best_score:
            best_score = score
            atomic_checkpoint(best, {'config': config, 'model': net.state_dict(), 'best': entry})
        atomic_checkpoint(last, {'config_fingerprint': stamp, 'model': net.state_dict(), 'optimizer': optimizer.state_dict(),
                                 'schedule': schedule.state_dict(), 'rng': random_state(), 'history': history,
                                 'best_score': best_score, 'epoch': epoch})
        atomic_json(path / 'history.json', history)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f'{arm} epoch {epoch}/{args.epochs} score {score:.6f}, best {best_score:.6f}.', flush=True)
    state = torch.load(best, map_location=device, weights_only=True)
    net.load_state_dict(state['model'])
    validation, prediction = evaluate(net, data, rgb, shape, device)
    if abs(state['best']['validation']['selection_score'] - validation['selection_score']) > 1e-6:
        raise ValueError(f'Best checkpoint replay differs for {arm}.')
    save_predictions(path / 'validation-rgb-predictions.csv', data, prediction, data.val)
    result = {'arm': arm, 'seed': SCREEN_SEED, 'best_epoch': state['best']['epoch'], 'validation': validation,
              'best_checkpoint_sha256': sha256(best), 'last_checkpoint_sha256': sha256(last)}
    atomic_json(path / 'summary.json', result)
    return result


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    inputs = [args.assets / f'imagenet-{view}.npy' for view in ('crop', 'full')]
    rgb = unit_chunks(torch.as_tensor(np.concatenate([np.load(path, allow_pickle=False) for path in inputs], -1),
                                      device=device))
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    geometry = training_extents(data, device)
    config = {'model': 'ScaleHead', 'dataset_fingerprint': data.fingerprint, 'epochs': args.epochs,
              'batch_size': args.batch_size, 'threshold': GATE, 'source_sha256': sha256(Path(__file__)),
              'features_sha256': {path.name: sha256(path) for path in inputs}}
    results = [fit_arm(args, data, rgb, shape, geometry, device, arm, config) for arm in ARMS]
    atomic_json(args.output / 'fit-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) <= 0:
        parser.error('epochs and batch size must be positive')
    run(args)
