"""Predict a cell-wise thickness map and volume from one RGB render."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_moge3_mesh_pairs as mesh_source
from . import metafood3d_v2_seed7_paired_rgb_features as visual_source
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


ROOT = Path('research/portionnet')
TARGETS = ROOT / 'portionnet-camera-thickness-map-v1/targets.npz'
OUTPUT = ROOT / 'portionnet-local-thickness-rgb-cnn-v1'
SEED = 7
BATCH = 96
ARMS = ('flat', 'outline-profile', 'local-rgb-profile')


def cell_features(images, grid):
    frames = images.reshape(-1, *images.shape[-3:])
    width = frames.shape[-2]
    if width % grid or frames.shape[-3] != width:
        raise ValueError('RGB canvas must tile into square thickness cells.')
    step = width // grid
    raw = frames.reshape(len(frames), grid, step, grid, step, 3)
    foreground = raw.max(-1) > 2
    votes = foreground.sum((2, 4))
    observed = votes / float(step ** 2)
    color = (raw * foreground[..., None]).sum((2, 4)) / votes[..., None].clip(1) / 255.
    y, x = np.indices((grid, grid), dtype=np.float32)
    all_features = []
    for coverage, rgb in zip(observed, color, strict=True):
        yy, xx = np.nonzero(coverage >= .1)
        if not len(yy):
            raise ValueError('No visible food pixels on the coarse RGB grid.')
        dx, dy = max(float(np.ptp(xx)), 1.), max(float(np.ptp(yy)), 1.)
        cx, cy = (xx.min() + xx.max()) / 2., (yy.min() + yy.max()) / 2.
        border = distance_transform_edt(coverage >= .1) / np.sqrt(dx * dy)
        values = np.stack((coverage, (x - cx) / dx, (y - cy) / dy, (x + .5) / grid - .5,
                           (y + .5) / grid - .5, border, *np.moveaxis(rgb, -1, 0)))
        all_features.append(values.astype(np.float32))
    return np.stack(all_features).reshape(*images.shape[:-3], 9, grid, grid)


def read_inputs(data, targets):
    items, manifest, _ = mesh_source.checked_items(data)
    mapping = {i: path for i, path, _ in items}
    with np.load(targets, allow_pickle=False) as archive:
        ids, scales, angles = (archive[k] for k in ('ids', 'scales', 'angles'))
        span, span_native, coverage = (archive[k].astype(np.float32) for k in ('span', 'span_native', 'coverage'))
    np.testing.assert_allclose(scales, manifest['linear_scales'])
    np.testing.assert_array_equal(angles, manifest['angles'])
    if len(np.unique(ids)) != len(ids) or not np.isin(ids, data.train).all():
        raise ValueError('Invalid camera-aligned shape identities.')
    expected = (len(ids), len(scales), len(angles))
    if any(a.shape[:3] != expected or a.ndim != 5 or a.shape[-1] != a.shape[-2]
           or not np.isfinite(a).all() or a.min() < 0 for a in (span, span_native, coverage)):
        raise ValueError('Invalid cell-wise camera supervision.')
    if not (span.shape == span_native.shape == coverage.shape) or coverage.max() > 1.:
        raise ValueError('Thickness targets must match the coverage grid.')
    target_grids = (coverage.sum((-2, -1)) > 0) & ((span * coverage).sum((-2, -1)) > 0)
    if not target_grids.all():
        raise ValueError('Some rendered camera views lack a positive thickness target.')

    images = []
    for owner in ids:
        with np.load(mapping[owner], allow_pickle=False) as archive:
            images.append(cell_features(archive['rgb'], coverage.shape[-1]))
    local = np.stack(images)

    dino_file = visual_source.OUTPUT / 'paired-rgb.npz'
    dino_summary = read_json(visual_source.OUTPUT / 'summary.json')
    if dino_summary['sha256'] != sha256(dino_file):
        raise ValueError('The matched single-RGB embeddings changed.')
    with np.load(dino_file, allow_pickle=False) as archive:
        cached_ids = archive['ids']
        np.testing.assert_allclose(archive['scales'], scales)
        np.testing.assert_array_equal(archive['angles'], angles)
        order = {owner: j for j, owner in enumerate(cached_ids)}
        rgb = archive['full'][[order[owner] for owner in ids]].astype(np.float32)
    if rgb.shape[:3] != expected:
        raise ValueError('The matched image embeddings and camera targets disagree.')

    volume = data.targets[ids, 0, None, None].astype(np.float32) * scales[None, :, None] ** 3
    volume = np.broadcast_to(volume, expected).copy()
    if (volume <= 0.).any():
        raise ValueError('Reported source volumes must be positive.')
    silhouette = local[..., 0, :, :]
    similarity = np.minimum(silhouette, coverage).sum((-2, -1)) / np.maximum(silhouette, coverage).sum((-2, -1))
    return {'local': local, 'rgb': rgb, 'span': span, 'span_native': span_native, 'coverage': coverage,
            'ids': ids, 'scales': scales, 'angles': angles, 'volume': volume, 'silhouette_alignment': similarity,
            'dino_sha256': dino_summary['sha256']}


class ThicknessNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(width, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(.15),
                                     nn.Linear(48, 24), nn.SiLU())
        self.spatial = nn.Sequential(nn.Conv2d(9, 20, 3, padding=1), nn.GroupNorm(4, 20), nn.SiLU(),
                                     nn.Conv2d(20, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
                                     nn.Conv2d(24, 24, 3, dilation=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU())
        self.scalars = nn.Sequential(nn.Linear(49, 32), nn.SiLU(), nn.Linear(32, 3))
        self.profile = nn.Sequential(nn.Conv2d(48, 24, 1), nn.SiLU(), nn.Conv2d(24, 1, 1))

    def forward(self, local, dino, mode):
        mask = local[:, :1]
        local = local.clone()
        if mode != 'local-rgb-profile':
            local[:, 6:] = 0.
        context = self.context(dino)
        field = self.spatial(local)
        population = mask.sum((-2, -1)).clamp_min(.1)
        pooled = (mask * field).sum((-2, -1)) / population
        scalar = self.scalars(torch.cat((context, pooled, population.log()), -1))
        if mode == 'flat':
            mapping = torch.ones_like(mask[:, 0])
        else:
            broadcast = context[:, :, None, None].expand(-1, -1, *field.shape[-2:])
            positive = F.softplus(self.profile(torch.cat((field, broadcast), 1))) + .001
            mean = (positive * mask).sum((-2, -1)) / population
            mapping = (positive / mean[..., None, None])[:, 0]
        return scalar, mapping * (mask[:, 0] > 0.)


def flat(values, slots, device):
    arr = values[slots]
    return torch.as_tensor(arr.reshape(-1, *arr.shape[3:]), dtype=torch.float32, device=device)


def prepare(fields, slots, device):
    buffers = [flat(fields[key], slots, device) for key in ('local', 'rgb', 'span', 'span_native', 'coverage', 'volume')]
    local, dino, span, native, coverage, volume = buffers
    population = coverage.sum((1, 2))
    native_sum = (native * coverage).sum((1, 2))
    mean = native_sum / population
    shape = span / ((span * coverage).sum((1, 2)) / population)[:, None, None]
    # Learn the effective mL conversion on training images from their measured volume labels.
    return local, dino, shape, coverage, torch.column_stack((mean, volume, volume / native_sum)).clamp_min(1.e-6).log()


def train_predict(fields, train, held, fold_no, mode, epochs, device):
    torch.manual_seed(SEED + fold_no)
    x, dino, shape, cover, outcomes = prepare(fields, train, device)
    center, width = dino.mean(0), dino.std(0).clamp_min(.05)
    dino = ((dino - center) / width).clamp(-5., 5.)
    mean, deviation = outcomes.mean(0), outcomes.std(0).clamp_min(.1)
    expected = (outcomes - mean) / deviation
    test_x = flat(fields['local'], held, device)
    z = ((flat(fields['rgb'], held, device) - center) / width).clamp(-5., 5.)
    model = ThicknessNet(dino.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.00025)
    total = len(x)
    for _ in range(epochs):
        for ids in torch.randperm(total, device=device).split(BATCH):
            scalar, profile = model(x[ids], dino[ids], mode)
            loss = F.smooth_l1_loss(scalar, expected[ids], beta=.4)
            if mode != 'flat':
                residual = F.smooth_l1_loss(profile, shape[ids], reduction='none', beta=.20)
                loss = loss + .65 * ((residual * cover[ids]).sum((1, 2)) / cover[ids].sum((1, 2))).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        schedule.step()
    model.eval()
    with torch.inference_mode():
        predictions = [model(a, b, mode) for a, b in zip(test_x.split(BATCH), z.split(BATCH), strict=True)]
        values = (torch.cat([u for u, _ in predictions]) * deviation + mean).exp().cpu().numpy()
        profiles = torch.cat([p for _, p in predictions]).cpu().numpy()
    return values, profiles


def metrics(fields, values, profiles):
    coverage, span, native = (fields[k] for k in ('coverage', 'span', 'span_native'))
    predicted_native = values[..., 0, None, None] * profiles
    total = coverage.sum((-2, -1))
    actual_mean = (native * coverage).sum((-2, -1)) / total
    shape_truth = span / ((span * coverage).sum((-2, -1)) / total)[..., None, None]
    error_map = (np.abs(predicted_native - native) * coverage).sum((-2, -1)) / (native * coverage).sum((-2, -1))
    error_mean = np.abs(values[..., 0] / actual_mean - 1.)
    error_shape = (np.abs(profiles - shape_truth) * coverage).sum((-2, -1)) / total
    error_volume = np.abs(values[..., 1] - fields['volume'])
    silhouette = fields['local'][..., 0, :, :]
    volume_from_map = values[..., 2] * (predicted_native * silhouette).sum((-2, -1))
    map_error = np.abs(volume_from_map - fields['volume'])
    return {
        'profile_mae_pct': float(100. * error_shape.mean()),
        'native_map_relative_mae_pct': float(100. * error_map.mean()),
        'mean_thickness_relative_mae_pct': float(100. * error_mean.mean()),
        'mean_thickness_relative_median_pct': float(100. * np.median(error_mean)),
        'volume_mae_ml': float(error_volume.mean()),
        'volume_mape_pct': float(100. * (error_volume / fields['volume']).mean()),
        'integrated_volume_mae_ml': float(map_error.mean()),
        'integrated_volume_mape_pct': float(100. * (map_error / fields['volume']).mean()),
    }, {'profile_mae_pct': error_shape * 100., 'native_map_relative_mae_pct': error_map * 100.,
        'volume_mae_ml': error_volume, 'integrated_volume_mae_ml': map_error}, volume_from_map


def paired(a, b):
    result = {}
    for key, error in a.items():
        by_food = (b[key] - error).mean((1, 2))
        draws = np.random.default_rng(SEED).integers(len(by_food), size=(6000, len(by_food)))
        delta = by_food[draws].mean(axis=1)
        result[key] = {'mean': float(by_food.mean()), 'ci95': np.quantile(delta, [.025, .975]).tolist()}
    return result


def run(args):
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.08)
    data = Development.load(PREPARED)
    fields = read_inputs(data, args.targets)
    ids, coverage = fields['ids'], fields['coverage']
    folds = [(np.flatnonzero(np.isin(ids, fit)), np.flatnonzero(np.isin(ids, held))) for fit, held in data.folds(SEED)]
    prefix = coverage.shape[:3]
    forecasts = {name: (np.full((*prefix, 3), np.nan, dtype=np.float32), np.full_like(coverage, np.nan)) for name in ARMS}
    identity = np.full(len(ids), -1, dtype=np.int16)
    for i, (fit, held) in enumerate(folds):
        if np.intersect1d(ids[fit], ids[held]).size or not len(held) or np.any(identity[held] >= 0):
            raise ValueError('Missing or duplicate held geometry fold.')
        identity[held] = i
        for name, (values, map_values) in forecasts.items():
            a, b = train_predict(fields, fit, held, i, name, args.epochs, device)
            values[held] = a.reshape(*values[held].shape)
            map_values[held] = b.reshape(*map_values[held].shape)
        print(f'Completed fold {i + 1}/5 ({len(held)} unseen food objects).', flush=True)
    if np.any(identity < 0) or not all(np.isfinite(x).all() for pair in forecasts.values() for x in pair):
        raise ValueError('Incomplete out-of-sample map predictions.')
    visible = fields['local'][..., 0, :, :]
    distance = np.sqrt(fields['local'][..., 5, :, :].clip(.01))
    distance_mean = (visible * distance).sum((-2, -1)) / visible.sum((-2, -1))
    forecasts['distance-rule'] = (forecasts['flat'][0], distance / distance_mean[..., None, None] * (visible > 0.))
    scores, errors, integrals = {}, {}, {}
    for name, (values, map_values) in forecasts.items():
        scores[name], errors[name], integrals[name] = metrics(fields, values, map_values)
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / 'held-grid-predictions.npz'
    np.savez_compressed(archive, ids=ids, folds=identity, scales=fields['scales'], angles=fields['angles'],
                        **{f'{name}_scalars': u for name, (u, _) in forecasts.items()},
                        **{f'{name}_profile': p for name, (_, p) in forecasts.items()})
    ledger = args.output / 'held-single-photo-volumes.csv'
    with ledger.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('arm', 'object_id', 'fold', 'synthetic_scale', 'azimuth_deg', 'elevation_deg', 'volume_truth_ml',
                         'volume_estimate_ml', 'integrated_volume_estimate_ml'))
        for name, (matrix, _) in forecasts.items():
            for i, k, a in np.ndindex(prefix):
                writer.writerow((name, data.objects[ids[i]]['object_id'], identity[i], fields['scales'][k],
                                 *fields['angles'][a], fields['volume'][i, k, a], matrix[i, k, a, 1], integrals[name][i, k, a]))
    atomic_json(args.output / 'results.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                'targets_sha256': sha256(args.targets), 'rgb_dino_sha256': fields['dino_sha256'],
                'archive_sha256': sha256(archive), 'ledger_sha256': sha256(ledger),
                'images_per_prediction': 1, 'seed': SEED, 'epochs': args.epochs, 'objects': len(ids),
                'rendered_views': int(np.prod(prefix)), 'model_scores': scores,
                'silhouette_alignment_mean': float(fields['silhouette_alignment'].mean()),
                'silhouette_alignment_p05': float(np.quantile(fields['silhouette_alignment'], .05)),
                'direct_pairing_local_vs_outline': paired(errors['outline-profile'], errors['local-rgb-profile']),
                'direct_pairing_outline_vs_flat': paired(errors['flat'], errors['outline-profile']),
                'direct_pairing_outline_vs_distance_rule': paired(errors['distance-rule'], errors['outline-profile']),
                'original_development_evaluations': 0, 'historical_test_evaluations': 0})
    print(scores, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', type=Path, default=TARGETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())
