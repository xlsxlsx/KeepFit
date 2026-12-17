"""Distill metric shape and render depth into a single-image RGB student."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state
from .common import seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import metrics, save_predictions
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_neighbors import invariant_shape
from .metafood3d_v2_under30_nutrient import group_pairs, training_mass
from .metafood3d_v2_under30_rgb import ASSETS

ARMS = {'box_shape': 0., 'box_and_depth': .25}


def depth_features(path, data, workers):
    cache = path / 'training-view-depth.npz'
    source = sha256(Path(__file__))
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            if stored['fingerprint'].item() == data.fingerprint and stored['source'].item() == source:
                return stored['statistics']
    index = read_json(data.root / 'dataset.json')
    frames = [PurePosixPath(view) for obj in data.train for view in data.objects[obj]['views']]
    with ZipFile(index['archive']) as archive, ThreadPoolExecutor(max_workers=workers) as pool:
        def describe(frame):
            member = frame.parent.parent / 'Depth' / f'{frame.stem}_depth0001.png'
            with Image.open(BytesIO(archive.read(member.as_posix()))) as raw:
                native = np.asarray(raw)[::2, ::2]
            foreground = native < 255
            area = native[foreground]
            if not len(area):
                raise ValueError(f'Missing foreground depth for {frame}.')
            features = np.quantile(area, [.05, .25, .5, .75, .95]) / 255
            yy, xx = np.nonzero(foreground)
            # The depth rows and columns show how perspective varies over the object.
            depth = area.astype(np.float64) / 255
            depth -= depth.mean()
            moments = [float(np.mean(depth * (coord - coord.mean()) / max(coord.std(), 1e-6))) for coord in (yy, xx)]
            return [*features, depth.std(), *moments]

        values = []
        for i, result in enumerate(pool.map(describe, frames, buffersize=workers * 8), 1):
            values.append(result)
            if i % 2000 == 0:
                print(f'Depth supervision {i}/{len(frames)} training views.', flush=True)
    statistics = np.asarray(values, np.float32).reshape(len(data.train), VIEWS, -1)
    tmp = cache.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, fingerprint=data.fingerprint, source=source, statistics=statistics)
    tmp.replace(cache)
    return statistics


def training_labels(data, device):
    indices = data.view_indices[data.train, 0] // VIEWS
    with np.load(data.root / 'geometry.npz', allow_pickle=False) as geometry:
        box = np.ones(len(data.objects), np.float32)
        box[data.train] = geometry['extents'][indices].prod(-1) * 1e6
    target = np.column_stack((data.targets, training_mass(data), box))
    return torch.as_tensor(target, device=device).clamp_min(1e-6).log()


class GeometryHead(nn.Module):
    def __init__(self, shape_dim, labels, box_offset, depth_dims):
        super().__init__()
        self.register_buffer('class_prior', labels)
        self.register_buffer('box_offset', box_offset)
        self.visual = nn.Sequential(nn.Linear(2560, 320), nn.LayerNorm(320), nn.GELU(), nn.Dropout(.28),
                                    nn.Linear(320, 144), nn.LayerNorm(144), nn.GELU(), nn.Dropout(.15))
        self.outline = nn.Sequential(nn.Linear(shape_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.category = nn.Linear(208, len(labels))
        self.box = nn.Sequential(nn.Linear(208, 64), nn.GELU(), nn.Linear(64, 1))
        self.contents = nn.Sequential(nn.Linear(208, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.18),
                                      nn.Linear(128, 3))
        self.depth = nn.Linear(208, depth_dims)
        nn.init.zeros_(self.contents[-1].weight)
        nn.init.zeros_(self.contents[-1].bias)

    def forward(self, image, shape, scale):
        z = torch.cat([self.visual(image), self.outline(shape)], -1)
        logits = self.category(z)
        box = (1.5 * scale + self.box_offset + self.box(z)).squeeze(-1)
        filling, mass_factor, kcal_per_gram = (self.contents(z) + logits.softmax(-1) @ self.class_prior).unbind(-1)
        volume = box + filling
        mass = box + mass_factor
        energy = mass + kcal_per_gram
        logs = torch.stack([volume, energy, mass, box, kcal_per_gram, filling, mass_factor], -1)
        return logits, logs.clamp(-6, 9), self.depth(z)


def train_arm(args, data, image, outline, area, expected, depth, path, device, name, depth_weight):
    path.mkdir(parents=True, exist_ok=True)
    seed_everything(SCREEN_SEED)
    labels = torch.as_tensor(data.classes, device=device)
    train_objects, val = [torch.as_tensor(index, device=device) for index in (data.train, data.val)]
    flat = (val[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    v, e, m, b = expected[train_objects].unbind(-1)
    ratios = torch.stack((v - b, m - b, e - m), -1)
    onehot = F.one_hot(labels[train_objects], len(data.labels)).float()
    priors = (onehot.T @ ratios + .5 * ratios.median(0).values) / (onehot.sum(0)[:, None] + .5)
    box_offset = (b - 1.5 * area.reshape(-1, VIEWS)[train_objects].mean(1)).median()
    model = GeometryHead(outline.shape[-1], priors, box_offset, depth.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .0008, epochs=args.epochs,
                                                   steps_per_epoch=(len(data.train) * VIEWS + 127) // 128, pct_start=.12)
    config = {'name': name, 'seed': SCREEN_SEED, 'fingerprint': data.fingerprint, 'epochs': args.epochs,
              'depth_weight': depth_weight, 'source_sha256': sha256(Path(__file__)), 'batch_size': 128}
    stamp = fingerprint(config)
    history, start, best_score = [], 0, float('inf')
    last, best = path / 'last.pt', path / 'best.pt'
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['config_fingerprint'] != stamp:
            raise ValueError('Geometry run configuration differs from its checkpoint.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        restore_random_state(state['rng'])
        history, start, best_score = state['history'], state['epoch'], state['best_score']
    atomic_json(path / 'config.json', config)

    @torch.inference_mode()
    def evaluate():
        model.eval()
        logits, logs, _ = model(image[flat], outline[flat], area[flat])
        pred = logs[:, :2].exp().reshape(len(data.val), VIEWS, 2).cpu().numpy()
        report = metrics(data, pred, data.val)
        report['top1'] = float(logits.argmax(-1).eq(labels[flat // VIEWS]).float().mean())
        return report, pred

    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        running_loss = torch.zeros((), device=device)
        images = group_pairs(train_objects)
        for batch in images.split(128):
            objs = batch // VIEWS
            logits, logs, dep = model(image[batch], outline[batch], area[batch])
            v, e, m, b = expected[objs].unbind(-1)
            labels_reg = torch.stack([v, e, m, b, e - m, v - b, m - b], -1)
            primary = F.smooth_l1_loss(logs[:, :2], labels_reg[:, :2], beta=.25)
            physical_supervision = F.smooth_l1_loss(logs[:, 2:], labels_reg[:, 2:], beta=.25)
            view_agreement = F.smooth_l1_loss(logs[::2, :2], logs[1::2, :2], beta=.25)
            loss = (.35 * F.cross_entropy(logits, labels[objs], label_smoothing=.05) + primary + .45 * physical_supervision +
                    .12 * view_agreement + depth_weight * F.smooth_l1_loss(dep, depth[batch], beta=.5))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            running_loss += loss.detach() * len(batch)
        regression, _ = evaluate()
        epoch_record = {'epoch': epoch, 'train_loss': float(running_loss / len(images)), 'validation': regression,
                        'seconds': time.perf_counter() - started, 'updates': schedule.last_epoch}
        history.append(epoch_record)
        score = regression['selection_score']
        if score < best_score:
            best_score = score
            atomic_checkpoint(best, {'config': config, 'model': model.state_dict(), 'best': epoch_record})
        atomic_checkpoint(last, {'model': model.state_dict(), 'config_fingerprint': stamp,
                                 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                 'rng': random_state(), 'history': history, 'epoch': epoch, 'best_score': best_score})
        atomic_json(path / 'history.json', history)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f'{name} epoch {epoch}/{args.epochs} score {score:.6f}, best {best_score:.6f}.', flush=True)
    weights = torch.load(best, map_location='cpu', weights_only=True)
    model.load_state_dict(weights['model'])
    validation, prediction = evaluate()
    if abs(weights['best']['validation']['selection_score'] - validation['selection_score']) > 1e-6:
        raise ValueError('Geometry checkpoint does not replay the recorded metric.')
    save_predictions(path / 'validation-rgb-predictions.csv', data, prediction, data.val)
    summary = {'arm': name, 'seed': SCREEN_SEED, 'best_epoch': weights['best']['epoch'], 'validation': validation,
               'best_checkpoint_sha256': sha256(best), 'last_checkpoint_sha256': sha256(last)}
    atomic_json(path / 'summary.json', summary)
    return summary


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths = [args.assets / f'imagenet-{name}.npy' for name in ('crop', 'full')]
    image = unit_chunks(torch.as_tensor(np.concatenate([np.load(p, allow_pickle=False) for p in paths], -1),
                                        device=device)).flatten(0, 1)
    features = torch.as_tensor(foreground_cache(data, args.output), device=device)
    area = features[..., :1]
    coordinates = (features[..., 9:11] - features.new_tensor([0., .5])) / area.mul(.5).exp().clamp_min(.015)
    outline = torch.cat((invariant_shape(features), coordinates.clamp(-5, 5)), -1)
    train_outline = outline[data.train].flatten(0, 1)
    outline = ((outline - train_outline.mean(0)) / train_outline.std(0, unbiased=False).clamp_min(1e-5)).flatten(0, 1)
    statistics = torch.as_tensor(depth_features(args.assets, data, args.workers), device=device)
    labels = training_labels(data, device)
    depth = torch.zeros((len(data.objects), VIEWS, statistics.shape[-1]), device=device)
    mean = statistics.mean((0, 1))
    spread = statistics.flatten(0, 1).std(0, unbiased=False).clamp_min(1e-5)
    depth[data.train] = (statistics - mean) / spread
    records = [train_arm(args, data, image, outline, area.flatten(0, 1), labels, depth.flatten(0, 1),
                         args.output / 'runs' / name, device, name, depth_weight) for name, depth_weight in ARMS.items()]
    atomic_json(args.output / 'geometry-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': records,
                'depth_training_views': len(data.train) * VIEWS, 'depth_validation_views': 0,
                'depth_cache_sha256': sha256(args.assets / 'training-view-depth.npz'),
                'embeddings_sha256': {p.name: sha256(p) for p in paths}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=45)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1:
        parser.error('Use positive epochs and workers.')
    run(args)
