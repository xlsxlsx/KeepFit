"""Train an RGB residual model with depth supervision on training views only."""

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

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_under25 import ASSETS, OUTPUT, PREPARED, SCRATCH, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30 import Development, mean_and_std


SIZE = 56
DEPTH_SIZE = 28
ARMS = {
    'rgb_control': (0., 0., False),
    'dense_depth': (.28, 0., False),
    'depth_and_consistency': (.28, .16, False),
    'depth_consistency_and_tail': (.28, .16, True),
}


def depth_cache(data, scratch, workers):
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / 'train-depth-maps.npz'
    source = sha256(Path(__file__))
    index = read_json(data.root / 'dataset.json')
    archive_path = Path(index['archive'])
    stat = archive_path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (index['archive_size'], index['archive_mtime_ns']):
        raise ValueError('The native render archive changed.')
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if (saved['fingerprint'].item() == data.fingerprint and saved['shape'].item() == DEPTH_SIZE
                    and saved['source'].item() == source):
                return saved['depth'], saved['support'], path
    frames = (PurePosixPath(view) for obj in data.train for view in data.objects[obj]['views'])
    with ZipFile(archive_path) as archive, ThreadPoolExecutor(max_workers=workers) as pool:
        def decode(frame):
            member = frame.parent.parent / 'Depth' / f'{frame.stem}_depth0001.png'
            with Image.open(BytesIO(archive.read(member.as_posix()))) as raw:
                if raw.mode != 'L' or raw.width != raw.height:
                    raise ValueError(f'Unexpected depth encoding for {member}.')
                native = np.asarray(raw)
            visible = native < 255
            dims = (DEPTH_SIZE, DEPTH_SIZE)
            support = np.asarray(Image.fromarray(255 * visible.astype('uint8')).resize(dims, Image.Resampling.BOX))
            surface = np.asarray(Image.fromarray(np.where(visible, native, 0)).resize(dims, Image.Resampling.BOX))
            depth = np.divide(surface, support, out=np.zeros(dims, dtype=np.float32), where=support > 0)
            return depth, support

        arrays = []
        for i, pair in enumerate(pool.map(decode, frames, buffersize=workers * 8), 1):
            arrays.append(pair)
            if i % 2000 == 0:
                print(f'Prepared {i}/{len(data.train) * VIEWS} train-only depth maps.', flush=True)
    depth, support = (np.stack(part) for part in zip(*arrays, strict=True))
    depth = depth.astype(np.float16)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, fingerprint=data.fingerprint, source=source, shape=DEPTH_SIZE,
                        depth=depth, support=support)
    temporary.replace(path)
    return depth, support, path


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(8, out_channels), nn.SiLU())


class DepthResidual(nn.Module):
    def __init__(self, context_dim):
        super().__init__()
        self.stem = nn.Sequential(conv(4, 24, 2), conv(24, 24))
        self.medium = nn.Sequential(conv(24, 40, 2), conv(40, 40))
        self.small = nn.Sequential(conv(40, 64, 2), conv(64, 64))
        self.depth = nn.Sequential(conv(64 + 40 + 24, 32), nn.Conv2d(32, 1, 1))
        self.context = nn.Sequential(nn.Linear(context_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.25))
        self.amount = nn.Sequential(nn.Linear(128 + 64 + 40, 96), nn.LayerNorm(96), nn.SiLU(),
                                    nn.Dropout(.18), nn.Linear(96, 3))
        nn.init.zeros_(self.amount[-1].weight)
        nn.init.zeros_(self.amount[-1].bias)

    def forward(self, x, side, base, predict_depth=False):
        small = self.stem(x)
        medium = self.medium(small)
        deep = self.small(medium)
        mask = x[:, 3:4]
        pooled = []
        for spatial in (medium, deep):
            weights = F.adaptive_avg_pool2d(mask, spatial.shape[-2:])
            pooled.append((spatial * weights).sum((2, 3)) / weights.sum((2, 3)).clamp_min(.001))
        adjustment = .55 * self.amount(torch.cat([self.context(side), *pooled], -1)).tanh()
        volume, mass, density = (base + adjustment).exp().unbind(-1)
        amounts = torch.stack((volume, mass * density, mass), -1)
        depth = None
        if predict_depth:
            maps = [F.interpolate(part, size=(DEPTH_SIZE, DEPTH_SIZE), mode='bilinear', align_corners=False)
                    for part in (medium, deep)]
            depth = self.depth(torch.cat([small, *maps], dim=1))[:, 0]
        return amounts, adjustment, depth


def image_tensor(study):
    raw = study.data.rgb_cache()
    views = study.data.view_indices.flatten()
    result = []
    for selected in np.array_split(views, (len(views) + 95) // 96):
        rgb = torch.from_numpy(raw[selected]).to(study.device).permute(0, 3, 1, 2).float() / 255.
        mask = F.avg_pool2d((rgb.amax(1, keepdim=True) > 2 / 255.).float(), 4)
        result.append(torch.cat([F.avg_pool2d(rgb, 4), mask], dim=1).half())
    frames = torch.cat(result)
    if frames.shape[-2:] != (SIZE, SIZE):
        raise ValueError('Unexpected full RGB cache size.')
    return frames


def training_plan(data, epochs, seed):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        paired = []
        for obj in range(len(data.train)):
            views = rng.permutation(VIEWS).reshape(-1, 2)
            paired.append(obj * VIEWS + views)
        pairs = np.concatenate(paired)
        yield pairs[rng.permutation(len(pairs))].ravel()


def train_arm(study, path, name, args, tensors, plan, scores):
    seed_everything(args.seed)
    frames, visual, base, train_images, val_images, depth, support = tensors
    depth_weight, view_weight, tail = ARMS[name]
    data = study.data
    mass = study.tensor(study.labels_g[data.train])
    truth = torch.cat((study.tensor(data.targets[data.train]), mass[:, None]), dim=1)
    targets = truth.repeat_interleave(VIEWS, dim=0)
    scale = truth.mean(0)
    model = DepthResidual(visual.shape[-1]).to(study.device)
    lr = .0006
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.03)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, epochs=args.epochs, pct_start=.2,
                                                     steps_per_epoch=(len(train_images) + 95) // 96)
    history = []
    start = time.perf_counter()
    for epoch, order in enumerate(plan, 1):
        model.train()
        accumulated = torch.zeros(4, device=study.device)
        for batch in torch.as_tensor(order, device=study.device).split(96):
            ix = train_images[batch]
            estimate, delta, single = model(frames[ix].float(), visual[ix], base[ix], predict_depth=bool(depth_weight))
            error = F.smooth_l1_loss((estimate - targets[batch]) / scale, torch.zeros_like(estimate),
                                     beta=.20, reduction='none')
            weights = torch.ones_like(error[:, :1])
            if tail:
                ratio = ((targets[batch, 2:3] / 187.) - 1.).clamp(0., 2.)
                weights = 1 + .5 * ratio
            primary = (weights * error * scale.new_tensor([1., 1., .30])).mean()
            consistency = F.smooth_l1_loss((estimate[::2] - estimate[1::2]) / scale,
                                          torch.zeros_like(estimate[::2]), beta=.20)
            loss_depth = estimate.new_zeros(())
            if single is not None:
                per_pixel = F.smooth_l1_loss(single, depth[batch], beta=.3, reduction='none')
                valid = support[batch]
                loss_depth = (per_pixel * valid).sum() / valid.sum().clamp_min(1.)
            loss = primary + depth_weight * loss_depth + view_weight * consistency + .035 * delta.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            accumulated += torch.stack((loss.detach(), primary.detach(), loss_depth.detach(), consistency.detach())) * len(batch)
        values = (accumulated / len(train_images)).tolist()
        entry = dict(zip(('total', 'quantity', 'depth', 'view_consistency'), values, strict=True))
        history.append({'epoch': epoch, **entry})
        if epoch == 1 or epoch % 4 == 0 or epoch == args.epochs:
            print(f'{name} epoch {epoch}/{args.epochs}, quantity loss {values[1]:.5f}, depth loss {values[2]:.5f}.', flush=True)
    model.eval()
    with torch.inference_mode():
        chunks = [model(frames[ix].float(), visual[ix], base[ix])[0] for ix in val_images.split(96)]
        result = torch.cat(chunks).reshape(len(data.val), VIEWS, 3).cpu().numpy().astype(np.float64)
    atomic_checkpoint(path / f'{name}.pt', {'model': model.state_dict(), 'normalization': scores, 'history': history,
                                           'seed': args.seed, 'seconds': time.perf_counter() - start})
    return result, history


def run(args):
    seed_everything(args.seed)
    if args.prepare_only:
        depth_cache(Development.load(args.prepared), args.scratch, args.workers)
        return
    study = Study.load(args.prepared, args.output)
    data, device = study.data, study.device
    arrays, mask, depth_path = depth_cache(data, args.scratch, args.workers)
    depth, support = study.tensor(arrays), study.tensor(mask >= 140)
    depth_mean = (depth * support).sum() / support.sum()
    depth_std = ((depth - depth_mean).square() * support).sum().div(support.sum()).sqrt()
    depth = (depth - depth_mean) / depth_std
    frames = image_tensor(study)
    training_shape = (data.train[:, None] * VIEWS + np.arange(VIEWS)).flatten()
    from_rgb = F.avg_pool2d(frames[training_shape, 3:4].float(), 2)[:, 0] >= .55
    overlap = ((from_rgb & support.bool()).sum() / (from_rgb | support.bool()).sum()).item()
    print(f'Aligned {len(depth)} training depth maps with RGB mask IoU {overlap:.3f}.', flush=True)
    raw = np.concatenate([np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False)[..., :768],
                          study.outline, np.log(study.anchors), np.log(study.mass)[..., None]], axis=-1)
    visual = study.tensor(raw)
    center, spread = mean_and_std(visual[data.train])
    spread = spread.clamp_min(.015)
    visual = ((visual - center) / spread).clamp(-6., 6.).flatten(0, 1)
    grains = np.stack([study.anchors[..., 0], study.mass, study.anchors[..., 1] / study.mass], -1)
    base = study.tensor(grains).log().flatten(0, 1)
    indices = [torch.as_tensor((obj[:, None] * VIEWS + np.arange(VIEWS)).ravel(), device=device)
               for obj in (data.train, data.val)]
    tensors = frames, visual, base, *indices, depth, support
    normalization = {'features_mean': center.cpu(), 'features_std': spread.cpu(),
                     'depth_mean': depth_mean.cpu(), 'depth_std': depth_std.cpu()}
    plan = list(training_plan(data, args.epochs, args.seed))
    folder = args.output / 'depth'
    folder.mkdir(parents=True, exist_ok=True)
    candidates, traces = {}, {}
    reference = np.concatenate((study.baseline, study.mass[data.val, :, None]), -1)
    for name in args.arms:
        result, history = train_arm(study, folder, name, args, tensors, plan, normalization)
        for fraction, amount in ((1., result), (.5, (.5 * result + .5 * reference))):
            key = name if fraction == 1. else f'{name}_half_blend'
            candidates[key] = amount[..., :2], amount[..., 2]
        traces[name] = history
        atomic_json(folder / 'training-history.json', traces)
    study.write_stage('depth', candidates, {'source_sha256': sha256(Path(__file__)), 'arms': {k: ARMS[k] for k in args.arms},
                      'epochs': args.epochs, 'depth_sha256': sha256(depth_path),
                      'train_depth_maps': len(depth), 'development_depth_maps': 0, 'rgb_depth_mask_iou': overlap,
                      'mean_and_scale_of_training_depth': [float(depth_mean), float(depth_std)],
                      'clipped_log_correction': .55, 'batch_views': 96, 'inference': 'one RGB frame'}, seed=args.seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--scratch', type=Path, default=SCRATCH)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--seed', type=int, default=SCREEN_SEED)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument('--prepare-only', action='store_true')
    run(parser.parse_args())
