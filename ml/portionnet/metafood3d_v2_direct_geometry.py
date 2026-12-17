"""Directly couple predicted single-RGB geometry to volume and weight."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state
from .common import seed_everything, sha256
from .metafood3d_v2_deep_portion_pairs import references, write_evaluation
from .metafood3d_v2_direct_geometry_labels import DEPTH_WEIGHT, EXTENT_WEIGHT, OUTPUT, depth_features, load_geometry
from .metafood3d_v2_portion_difference import OUTPUT as EARLIER_PAIRS
from .metafood3d_v2_regions import encode
from .metafood3d_v2_under25 import ASSETS, CALIBRATION, GATE, OUTPUT as PREVIOUS, PREPARED, SCRATCH, SCREEN_SEED, VIEWS
from .metafood3d_v2_under25 import Study
from .metafood3d_v2_under25_depth import conv
from .metafood3d_v2_under30 import mean_and_std
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_validation import bootstrap
from .nutrition5k_sam2_foreground import ASSETS as SAM_ASSETS, dependencies


ARMS = {
    'rgb_control': (False, False, False),
    'geometry_auxiliary': (True, False, False),
    'box_direct': (True, True, False),
    'box_depth_direct': (True, True, True),
}
EPOCHS = 18
BATCH = 96
MAP_SIZE = 28
MAP_CHANNELS = 55
BLENDS = (1., .5)


def indices(objects, device):
    return torch.as_tensor((objects[:, None] * VIEWS + np.arange(VIEWS)).ravel(), device=device)


@torch.no_grad()
def spatial_maps(study):
    pixels = study.data.rgb_cache()
    ids = study.data.view_indices.flatten()
    device = study.device
    path = SAM_ASSETS / 'sam2.1_hiera_tiny.pt'
    digest = sha256(path)
    if digest != read_json(SAM_ASSETS / 'sources.json')['checkpoint_sha256']:
        raise ValueError('SAM2 image weights changed.')
    generator = torch.Generator().manual_seed(SCREEN_SEED)
    projection = torch.stack([torch.linalg.qr(torch.randn((256, 16), generator=generator))[0] for _ in range(3)]).to(device)
    _, handle = dependencies()
    encoder = handle.model.image_encoder.eval()
    maps = torch.empty((len(ids), MAP_CHANNELS, MAP_SIZE, MAP_SIZE), dtype=torch.float16, device=device)
    eligible = set(int(i) for i in study.data.train)
    total = torch.zeros(MAP_CHANNELS - 1, device=device, dtype=torch.float64)
    square = torch.zeros_like(total)
    count = 0
    for start in range(0, len(ids), 48):
        selected = ids[start:start + 48]
        hidden, support = encode(encoder, pixels[selected], device)
        transformed = [hidden[..., i * 256:(i + 1) * 256] @ projection[i] for i in range(3)]
        dense = torch.cat([*transformed, hidden[..., 768:], support[..., None]], dim=-1).permute(0, 3, 1, 2)
        dense = F.interpolate(dense, size=(MAP_SIZE, MAP_SIZE), mode='bilinear', align_corners=False)
        fitted = [i for i in range(len(selected)) if (start + i) // VIEWS in eligible]
        if fitted:
            samples = dense[fitted, :-1]
            total += samples.sum((0, 2, 3), dtype=torch.float64)
            square += samples.square().sum((0, 2, 3), dtype=torch.float64)
            count += len(fitted) * MAP_SIZE * MAP_SIZE
        maps[start:start + len(selected)] = dense
        if start % 1536 == 0 or start + len(selected) == len(ids):
            print(f'Cached RGB spatial maps {start + len(selected)}/{len(ids)}.', flush=True)
    mean = (total / count).float()
    spread = ((square / count - (total / count).square()).clamp_min(1e-6).sqrt()).float().clamp_min(.015)
    for group in maps.split(96):
        group[:, :-1] = ((group[:, :-1].float() - mean[None, :, None, None]) /
                         spread[None, :, None, None]).clamp(-7., 7.)
    state = {'image_weights_sha256': digest, 'projection': projection.cpu(),
             'spatial_mean': mean.cpu(), 'spatial_spread': spread.cpu(), 'cache_images': len(ids)}
    return maps, state


def context(study):
    cache = EARLIER_PAIRS / 'frozen-amount-inputs.npz'
    stamp = read_json(cache.with_suffix('.json'))
    verified = read_json(CALIBRATION / 'incumbent.json')
    if (stamp['dataset_fingerprint'] != study.data.fingerprint or stamp['parent_sha256'] != verified['energy_checkpoint_sha256']
            or stamp['cache_sha256'] != sha256(cache)):
        raise ValueError('Cached RGB semantic and amount features changed.')
    data = study.data
    with np.load(cache, allow_pickle=False) as source:
        visible = source['features'].reshape(len(data.objects), VIEWS, -1)
    amount = np.stack((study.anchors[..., 0], study.mass), axis=-1)
    packed = study.tensor(np.concatenate((visible, study.outline, np.log(amount)), axis=-1))
    mean, spread = mean_and_std(packed[data.train])
    spread = spread.clamp_min(.015)
    features = ((packed - mean) / spread).clamp(-6., 6.).flatten(0, 1)
    saved = {'context_mean': mean.cpu(), 'context_std': spread.cpu(), 'amount_cache_sha256': sha256(cache)}
    return features, study.tensor(amount), saved


def zero_linear(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class GeometricQuantity(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.near = nn.Sequential(conv(MAP_CHANNELS, 32), conv(32, 32))
        self.middle = nn.Sequential(conv(32, 48, stride=2), conv(48, 48))
        self.deep = nn.Sequential(conv(48, 64, stride=2), conv(64, 64))
        self.join = nn.Sequential(nn.Linear(width + 112, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(.23),
                                  nn.Linear(192, 112), nn.LayerNorm(112), nn.GELU())
        self.extent = zero_linear(nn.Linear(112, 3))
        self.rgb_latent = zero_linear(nn.Linear(112, 7))
        self.depth = nn.Sequential(conv(32 + 48 + 64, 32), zero_linear(nn.Conv2d(32, 1, 1)))
        self.fill = nn.Sequential(nn.Linear(119, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.18),
                                  zero_linear(nn.Linear(96, 2)))

    @staticmethod
    def pool(spatial, mask):
        weights = F.adaptive_avg_pool2d(mask, spatial.shape[-2:])
        return (spatial * weights).sum((2, 3)) / weights.sum((2, 3)).clamp_min(.01)

    def forward(self, sketch, appearance, arm, erase=None):
        supervision, direct_box, direct_depth = ARMS[arm]
        silhouette = sketch[:, -1:]
        shallow = self.near(sketch)
        middle = self.middle(shallow)
        deep = self.deep(middle)
        trunk = self.join(torch.cat([appearance, self.pool(middle, silhouette), self.pool(deep, silhouette)], dim=1))
        latent = 1.1 * self.rgb_latent(trunk).tanh()
        extent = 1.1 * self.extent(trunk).tanh()
        depth = None
        if (self.training and supervision) or direct_depth:
            levels = [F.interpolate(x, size=(MAP_SIZE, MAP_SIZE), mode='bilinear', align_corners=False)
                      for x in (middle, deep)]
            depth = self.depth(torch.cat([shallow, *levels], dim=1))[:, 0]
        dimensions = extent if direct_box else latent[:, :3]
        surface = depth_features(depth, silhouette[:, 0]) if direct_depth else latent[:, 3:]
        if erase == 'box':
            dimensions = torch.zeros_like(dimensions)
        if erase == 'depth':
            surface = torch.zeros_like(surface)
        fill, density = self.fill(torch.cat((trunk, dimensions, surface), dim=-1)).unbind(-1)
        # The dimensions sum to log box volume. The first head accounts for filling.
        log_volume = .65 * (dimensions.sum(-1) / .65 + fill).tanh()
        # The second head updates the implied bulk density, so the volume update also reaches grams.
        delta = torch.stack((log_volume, log_volume + .45 * density.tanh()), dim=-1)
        return delta, extent, depth


def training_targets(study, amount, dimensions, raster, support, maps):
    data = study.data
    fitted = study.tensor(np.column_stack((data.targets[data.train, 0], study.labels_g[data.train])))
    # Use the source coordinate scale and fit a volume intercept solely from original training labels.
    intercept = (fitted[:, 0].log() - dimensions.sum(-1)).median()
    axis_prior = (dimensions - dimensions.mean(-1, keepdim=True)).median(0).values
    axis_prior -= axis_prior.mean()
    relative = dimensions[:, None] - ((amount[data.train, :, :1].log() - intercept) / 3 + axis_prior)
    depth_mean = (raster * support).sum() / support.sum()
    depth_std = ((raster - depth_mean).square() * support).sum().div(support.sum()).sqrt().clamp_min(.01)
    scaled = (raster - depth_mean) / depth_std
    cover = maps[indices(data.train, study.device), -1] >= .55
    matches = float((cover & support.bool()).sum() / (cover | support.bool()).sum())
    state = {'log_box_volume_intercept': float(intercept), 'axis_log_shape_prior': axis_prior.cpu(),
             'depth_mean': float(depth_mean), 'depth_std': float(depth_std), 'mask_overlap_iou': matches}
    return fitted, relative.flatten(0, 1), scaled, support, state


def train_plan(n, epochs):
    rng = np.random.default_rng(SCREEN_SEED)
    rows = [rng.permutation(n) for _ in range(epochs)]
    digest = hashlib.sha256(np.stack(rows).tobytes()).hexdigest()
    return rows, digest


def fit(study, args, arm, maps, vision, base, targets, rows, settings, normalization):
    device = study.device
    n = len(study.data.train)
    fold = indices(study.data.train, device)
    fitted, extent, depth, support = targets
    scales = fitted.mean(0)
    cutoff = fitted[:, 1].quantile(.75)
    seed_everything(SCREEN_SEED)
    net = GeometricQuantity(vision.shape[-1]).to(device)
    optimize = torch.optim.AdamW(net.parameters(), lr=.00055, weight_decay=.035)
    steps = (n * VIEWS + BATCH - 1) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimize, .00055, epochs=len(rows), steps_per_epoch=steps, pct_start=.18)
    folder = args.output / arm
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / 'last.pt'
    config = {**settings, 'arm': arm}
    stamp = fingerprint(config)
    completed, history = 0, []
    if checkpoint.exists():
        previous = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if previous['configuration_sha256'] != stamp:
            raise ValueError(f'Geometry experiment recipe changed at {folder}.')
        net.load_state_dict(previous['model'])
        optimize.load_state_dict(previous['optimizer'])
        schedule.load_state_dict(previous['schedule'])
        restore_random_state(previous['random'])
        completed, history = previous['epoch'], previous['history']
    supervision = ARMS[arm][0]
    for epoch, sequence in enumerate(rows, 1):
        if epoch <= completed:
            continue
        net.train()
        start = time.perf_counter()
        running = torch.zeros(4, device=device)
        for local in torch.as_tensor(sequence, device=device).split(BATCH):
            frame = fold[local]
            truth = fitted[local // VIEWS]
            delta, sides, map_prediction = net(maps[frame].float(), vision[frame], arm)
            pred = base[frame] * delta.exp()
            emphasis = 1 + .35 * ((truth[:, 1:2] / cutoff) - 1).clamp(0., 2.)
            absolute = F.smooth_l1_loss(pred / scales, truth / scales, beta=.20, reduction='none')
            scaled = F.smooth_l1_loss(pred.log(), truth.log(), beta=.25, reduction='none')
            portion = ((absolute + .30 * scaled) * emphasis).mean()
            geometric = portion.new_zeros(())
            visible = portion.new_zeros(())
            if supervision:
                geometric = F.smooth_l1_loss(sides, extent[local], beta=.23)
                support_here = support[local]
                error_depth = F.smooth_l1_loss(map_prediction, depth[local], beta=.32, reduction='none')
                visible = (error_depth * support_here).sum() / support_here.sum().clamp_min(1.)
            loss = portion + EXTENT_WEIGHT * geometric + DEPTH_WEIGHT * visible + .062 * delta.square().mean()
            optimize.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
            optimize.step()
            schedule.step()
            running += torch.stack((loss.detach(), portion.detach(), geometric.detach(), visible.detach())) * len(frame)
        total, portion, geometric, visible = (running / len(fold)).tolist()
        history.append({'epoch': epoch, 'total_loss': total, 'quantity_loss': portion, 'extent_loss': geometric,
                        'depth_loss': visible, 'seconds': time.perf_counter() - start})
        atomic_checkpoint(checkpoint, {'model': net.state_dict(), 'optimizer': optimize.state_dict(),
                                       'schedule': schedule.state_dict(), 'random': random_state(),
                                       'epoch': epoch, 'history': history, 'configuration_sha256': stamp})
        if epoch == 1 or epoch % 3 == 0 or epoch == len(rows):
            print(f'{arm} {epoch}/{len(rows)}: portion {portion:.5f}, box {geometric:.5f}, depth {visible:.5f}, '
                  f"{history[-1]['seconds']:.1f}s.", flush=True)
    final = folder / 'final.pt'
    atomic_checkpoint(final, {'model': net.state_dict(), 'config': config, 'history': history,
                              'normalization': normalization})
    atomic_json(folder / 'history.json', history)
    return final


@torch.no_grad()
def predict(study, arm, maps, vision, source, *, erase=None):
    model = GeometricQuantity(vision.shape[-1]).to(study.device)
    saved = torch.load(source, weights_only=True, map_location='cpu')
    model.load_state_dict(saved['model'])
    model.eval()
    parts = []
    for ids in indices(study.data.val, study.device).split(BATCH):
        parts.append(model(maps[ids].float(), vision[ids], arm, erase=erase)[0].cpu().numpy())
    return np.concatenate(parts).reshape(len(study.data.val), VIEWS, 2).astype(np.float64)


def run(args):
    study = Study.load(args.prepared, args.output)
    data = study.data
    seed_everything(SCREEN_SEED)
    geom = load_geometry(study, args.scratch)
    reference, ref_hash = references(study, args.assets, args.preceding)
    rows, rng_hash = train_plan(len(data.train) * VIEWS, args.epochs)
    maps, standard = spatial_maps(study)
    vision, anchor, stats = context(study)
    mass, extent, raster, support, physical = training_targets(study, anchor, *geom[:3], maps)
    protocol = {'seed': SCREEN_SEED, 'threshold': GATE, 'dataset_fingerprint': data.fingerprint,
                'source_sha256': sha256(Path(__file__)), 'train_objects': len(data.train),
                'development_objects': len(data.val), 'epochs': args.epochs,
                'mono_rgb_views': len(data.val) * VIEWS, 'geometric_label_objects': len(extent) // VIEWS,
                'depth_label_frames': len(raster), 'development_geometry_rows_read': 0, 'historical_test_inference_runs': 0,
                'training_order_sha256': rng_hash, 'batches_per_epoch': (len(extent) + BATCH - 1) // BATCH,
                'arm_switches': {arm: ARMS[arm] for arm in args.arms}, 'extent_loss': EXTENT_WEIGHT,
                'depth_loss': DEPTH_WEIGHT, 'reference': ref_hash, 'geometry_provenance': geom[3],
                'sam2_sha256': standard['image_weights_sha256'], 'rgb_context_sha256': stats['amount_cache_sha256'],
                'selection': 'Predetermined final epoch and strengths 1 and .5',
                'supervision': 'Sorted log dimensions and foreground-only normalized render depth',
                'depth_mask_iou': physical['mask_overlap_iou'], 'volume_intercept': physical['log_box_volume_intercept']}
    atomic_json(args.output / 'protocol.json', protocol)
    print(f"Training {len(args.arms)} matched single-RGB models with {len(extent)} labelled geometry views. "
          f"Depth alignment IoU {physical['mask_overlap_iou']:.3f}.", flush=True)
    fitted = mass, extent, raster, support
    normalized = {**standard, **stats, **physical}
    base = anchor.flatten(0, 1)
    checkpoints = {arm: fit(study, args, arm, maps, vision, base, fitted, rows, protocol, normalized) for arm in args.arms}
    grams = study.labels_g.copy()
    grams[data.val] = training_mass(replace(data, train=data.val))[data.val]
    cutoff = float(np.quantile(study.labels_g[data.train], .75))
    validation, errors, measurements = {}, {}, {}
    zero = np.zeros((len(data.val), VIEWS, 2))
    validation['same_image_reference'], errors['same_image_reference'] = write_evaluation(
        study, args.output / 'same_image_reference', zero, reference, grams, cutoff)
    for arm, path in checkpoints.items():
        correction = predict(study, arm, maps, vision, path)
        for rate in BLENDS:
            name = arm if rate == 1. else f'{arm}_half'
            validation[name], errors[name] = write_evaluation(study, args.output / name, rate * correction,
                                                               reference, grams, cutoff)
            validation[name]['checkpoint_sha256'] = sha256(path)
        for what, enabled in (('box', ARMS[arm][1]), ('depth', ARMS[arm][2])):
            if not enabled:
                continue
            intervened = predict(study, arm, maps, vision, path, erase=what)
            name = f'{arm}_zero_{what}'
            comparison, _ = write_evaluation(study, args.output / 'feature-interventions' / name,
                                             intervened, reference, grams, cutoff)
            comparison['mean_absolute_volume_log_change'] = float(abs(intervened[..., 0] - correction[..., 0]).mean())
            measurements[name] = comparison
    comparisons = {arm: bootstrap(data, errors[ref], errors[arm])
                   for arm, ref in (('geometry_auxiliary', 'rgb_control'), ('box_direct', 'geometry_auxiliary'),
                                    ('box_depth_direct', 'box_direct')) if arm in errors and ref in errors}
    archived = read_json(args.preceding / 'verified-gate.json')['best']['selection_score']
    best = min(validation, key=lambda arm: validation[arm]['selection_score'])
    score = min(archived, validation[best]['selection_score'])
    atomic_json(args.output / 'results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'previous_same_image_score': archived,
                'validation': validation, 'diagnostic_feature_interventions': measurements, 'matched_comparisons': comparisons,
                'best_this_study': best, 'best_observed_single_image_score': score,
                'gate_passed': score <= GATE, 'other_seeds_started': [], 'historical_test_inference_runs': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--scratch', type=Path, default=SCRATCH)
    parser.add_argument('--preceding', type=Path, default=PREVIOUS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.arms)) != len(args.arms):
        parser.error('Use a positive epoch count and distinct training arms.')
    run(args)
