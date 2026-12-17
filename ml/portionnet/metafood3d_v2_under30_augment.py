"""Test larger synthetic portions built from training-only RGB foregrounds."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import foreground_features, metrics, save_predictions
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import CropEncoder, training_mass
from .metafood3d_v2_under30_refine import feature_inputs
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS


def compose(rgb, count, zoom):
    # Resize the same physical specimen or arrange multiple copies on the original black canvas.
    mask = rgb.max(-1) > 2
    y, x = np.nonzero(mask)
    piece = Image.fromarray(rgb[y.min():y.max() + 1, x.min():x.max() + 1])
    columns, rows = min(2, count), (count + 1) // 2
    maximum = min(206 / (columns * piece.width + columns - 1), 206 / (rows * piece.height + rows - 1))
    zoom = min(zoom, maximum)
    width, height = max(1, round(piece.width * zoom)), max(1, round(piece.height * zoom))
    scale = ((height / piece.height) * (width / piece.width)) ** .5
    piece = piece.resize((width, height), Image.Resampling.BILINEAR)
    canvas = Image.new('RGB', (224, 224), (0, 0, 0))
    left = int(np.clip((x.min() + x.max()) / 2 - columns * (width + 1) / 2, 6, 218 - columns * (width + 1)))
    top = int(np.clip((y.min() + y.max()) / 2 - rows * (height + 1) / 2, 6, 218 - rows * (height + 1)))
    for k in range(count):
        tile = piece if k % 2 == 0 else piece.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        canvas.paste(tile, (left + k % columns * (width + 1), top + k // columns * (height + 1)))
    return np.asarray(canvas), count * scale ** 3


def synthetic_images(data, assets):
    path = assets / 'augmented-scale.npz'
    source = sha256(Path(__file__))
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            if cached['source'].item() == source and cached['dataset'].item() == data.fingerprint:
                return [cached[k] for k in ('images', 'factors', 'ids', 'counts')]
    rng = np.random.default_rng(SCREEN_SEED)
    pixel_cache = data.rgb_cache()
    images, factors, ids, counts = [], [], [], []
    for obj in data.train:
        for requested, local in zip((1, 1, 2, 3, 4), rng.choice(VIEWS, 5, replace=False), strict=True):
            zoom = float(np.exp(rng.uniform(np.log(.78), np.log(1.65)))) if requested == 1 else 1.
            frame = pixel_cache[data.view_indices[obj, local]]
            view, physical = compose(frame, requested, zoom)
            images.append(view)
            factors.append(physical)
            ids.append(obj * VIEWS + local)
            counts.append(requested)
    packed = [np.asarray(group) for group in (images, factors, ids, counts)]
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, source=source, dataset=data.fingerprint,
                        **dict(zip(('images', 'factors', 'ids', 'counts'), packed, strict=True)))
    tmp.replace(path)
    return packed


@torch.inference_mode()
def full_features(pixels, device):
    checkpoints = {name: WEIGHTS / Path(weight.url).name for name, weight in BACKBONES.items()}
    encoder = CropEncoder(checkpoints).to(device).eval()
    return torch.cat([encoder(torch.as_tensor(pixels[start:start + 64], device=device))
                      for start in range(0, len(pixels), 64)])


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    projection = args.output / 'spatial-projection.pt'
    crop, full = feature_inputs(data, args.assets, device, projection)
    features = unit_chunks(torch.cat((crop, full), -1))
    outlines = torch.as_tensor(foreground_cache(data, args.output), device=device).flatten(0, 1)
    target = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    raw, factor, ids, counts = synthetic_images(data, args.assets)
    synthetic_outline = torch.as_tensor(np.stack([foreground_features(frame) for frame in raw]), device=device)
    synthetic_rgb = unit_chunks(torch.cat((crop[ids], full_features(raw, device)), -1))
    synthetic_target = target[ids // VIEWS] * torch.as_tensor(factor[:, None], dtype=torch.float32, device=device)
    print(f'Synthetic RGB samples ready: {len(raw)} training views, scale {factor.min():.3f} to {factor.max():.3f}.', flush=True)
    original = torch.as_tensor(data.view_indices, device=device)
    sequential = torch.arange(len(original) * VIEWS, device=device).reshape(-1, VIEWS)
    train = sequential[data.train].flatten()
    view = sequential[data.val].flatten()
    parent = args.output / 'runs/spatial_and_vit_crop/best.pt'
    state = torch.load(parent, map_location='cpu', weights_only=True)['head']
    records = []
    for name, augment in (('augmentation_control', False), ('synthetic_portions', True)):
        seed_everything(SCREEN_SEED)
        net = PortionExperts(state['shape_mean'], state['shape_std'], state['prior'], 0.).to(device)
        net.load_state_dict(state)
        for branch in (net.semantic, net.category, net.density):
            branch.requires_grad_(False)
        amounts = target[data.train, :2].mean(0)
        if augment:
            rgb_pool = torch.cat((features[train], synthetic_rgb), 0)
            outline_pool = torch.cat((outlines[train], synthetic_outline), 0)
            target_pool = torch.cat((target[train // VIEWS], synthetic_target), 0)
        else:
            extra = torch.as_tensor(ids, device=device)
            all_ids = torch.cat((train, extra))
            rgb_pool, outline_pool, target_pool = features[all_ids], outlines[all_ids], target[all_ids // VIEWS]
        lr = .00025
        optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=lr, weight_decay=.02)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, epochs=args.epochs,
                                                       steps_per_epoch=(len(rgb_pool) + 127) // 128, pct_start=.15)
        path = args.output / 'runs' / name
        path.mkdir(parents=True, exist_ok=True)
        config = {'seed': SCREEN_SEED, 'epochs': args.epochs, 'source_sha256': sha256(Path(__file__)),
                  'parent_sha256': sha256(parent), 'dataset_fingerprint': data.fingerprint, 'augmentation': augment,
                  'fit_samples': len(rgb_pool), 'synthetic_samples': len(raw) if augment else 0}
        atomic_json(path / 'config.json', config)
        best, history, prediction = float('inf'), [], None
        for epoch in range(1, args.epochs + 1):
            net.train()
            net.semantic.eval()
            net.density.eval()
            for batch in torch.randperm(len(rgb_pool), device=device).split(128):
                _, logs = net(rgb_pool[batch], outline_pool[batch])
                truth = target_pool[batch]
                cost = (F.smooth_l1_loss(logs[:, :3], truth.log(), beta=.25) +
                        .12 * ((logs[:, :2].exp() - truth[:, :2]) / amounts).abs().mean())
                optimizer.zero_grad(set_to_none=True)
                cost.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
            net.eval()
            with torch.inference_mode():
                _, logs = net(features[view], outlines[view])
                values = logs[:, :2].exp().reshape(len(data.val), VIEWS, 2).cpu().numpy()
            report = metrics(data, values, data.val)
            entry = {'epoch': epoch, 'validation': report, 'updates': schedule.last_epoch}
            history.append(entry)
            score = report['selection_score']
            if score < best:
                best, best_epoch, prediction = score, epoch, values
                atomic_checkpoint(path / 'best.pt', {'head': net.state_dict(), 'config': config, 'best': entry})
            if epoch == 1 or epoch % 4 == 0:
                print(f'{name} epoch {epoch}/{args.epochs} score {score:.6f}, best {best:.6f}.', flush=True)
        save_predictions(path / 'validation-rgb-predictions.csv', data, prediction, data.val)
        atomic_json(path / 'history.json', history)
        record = {'arm': name, 'seed': SCREEN_SEED, 'best_epoch': best_epoch, 'validation': history[best_epoch - 1]['validation'],
                  'best_checkpoint_sha256': sha256(path / 'best.pt')}
        atomic_json(path / 'summary.json', record)
        records.append(record)
        if best <= GATE:
            break
    atomic_json(args.output / 'augmentation-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': records,
                'composition_counts': np.bincount(counts).tolist(), 'scale_range': [float(factor.min()), float(factor.max())]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=16)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
