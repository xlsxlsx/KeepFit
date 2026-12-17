"""Test whether registered scan supervision improves local geometry from single RGBs."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_cell_food_features as cells
from . import metafood3d_v2_registered_ray_maps as rays
from . import metafood3d_v2_seed7_moge_capacity as rgb_source
from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-local-geometry-distill-v1')
SEEDS = (7, 53, 139)
ARMS = ('rgb', 'global_profile', 'aligned', 'shuffled', 'wrong_view', 'wrong_specimen', 'aligned_silhouette')
EPOCHS = 32
GRID = 8
BANDS = 4
CONDITIONS = ('normal', 'permute_residual', 'remove_residual')


def pool_cells(values):
    return values.reshape(*values.shape[:-2], GRID, 2, GRID, 2).mean((-3, -1))


def photo_features(data, ids, slots):
    raw = data.rgb_cache()
    frames = data.view_indices[ids, slots]
    pixels = np.concatenate([rays.images(np.asarray(raw[frames[i:i + 32]]))
                             for i in range(0, len(frames), 32)])
    return pixels.astype('f2').astype('f4')


def group_pixels(photos):
    area = pool_cells(photos[:, 0])
    full = photos[:, 0] >= .50
    distance = np.stack([distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] for mask in full])
    distance = pool_cells(distance).astype('f')
    distance /= distance.max(axis=(1, 2), keepdims=True).clip(1.e-5)
    group = (distance * BANDS).astype(int).clip(max=BANDS - 1)
    support = area >= .35
    membership = np.eye(BANDS, dtype='f')[group.reshape(-1, GRID * GRID)]
    membership *= support.reshape(-1, GRID * GRID, 1)
    center = (np.arange(GRID, dtype='f') + .5) * (2 / GRID) - 1
    xx, yy = np.meshgrid(center, center)
    pos = np.broadcast_to(np.stack((xx, yy), axis=0), (len(photos), 2, GRID, GRID))
    raster = np.concatenate((area[:, None], distance[:, None], pos, pool_cells(photos[:, 1:])), axis=1)
    if not support.any((1, 2)).all():
        raise ValueError('An original photo has no valid foreground grid.')
    return raster, membership


def load_rgb(data, stage):
    ids, slots, signed = cells.land.signed_rows(data)
    category = data.objects
    path = cells.OUTPUT / 'cell-descriptors.npz'
    stamp = read_json(cells.OUTPUT / 'features.json')
    if (sha256(path) != stamp['sha256'] or stamp['dataset'] != data.fingerprint
            or stamp['signed_slots'] != signed or stamp['historical_test_images'] != 0):
        raise ValueError('The RGB patch archive does not describe the original one-view rows.')
    n = int(np.isin(ids, data.train).sum())
    stop = n if stage == 'train' else len(ids)
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        np.testing.assert_array_equal(archive['slots'], slots)
        raw_tokens = archive['tokens'][:stop].reshape(stop, 16, 16, -1)
    tokens = pool_cells(raw_tokens.transpose(0, 3, 1, 2).astype('f')).transpose(0, 2, 3, 1)
    tokens = rgb_source.unit(tokens).transpose(0, 3, 1, 2) * float(np.sqrt(tokens.shape[-1]))
    ids, slots = ids[:stop], slots[:stop]
    photos = photo_features(data, ids, slots)
    raster, membership = group_pixels(photos)
    visual, outline, digest = rgb_source.rgb_inputs(data)
    global_rgb = np.column_stack((visual[0][ids, slots], outline[ids, slots, :16])).astype('f')
    mean = global_rgb[:n].mean(0)
    spread = global_rgb[:n].std(0).clip(.004)
    appearance = ((global_rgb - mean) / spread).clip(-6., 6.)
    proof = {'dataset': data.fingerprint, 'patches': stamp['sha256'], 'rgb': digest, 'signed_slots': signed,
             'rgb_cache': read_json(data.root / 'dataset.json')['cache_sha256']['rgb.npy'],
             'object_and_views': {str(i): [category[i]['views'][s] for s in slots[ids == i]]
                                  for i in data.train}}
    return ids, slots, n, tokens, raster, membership, appearance, proof


def load_scan(data, split, ids, slots):
    path = rays.OUTPUT / f'{split}-maps.npz'
    receipt = read_json(rays.OUTPUT / 'maps.json')
    pose = read_json(rays.pose.POSE)
    train_names = {data.objects[i]['object_id'] for i in data.train}
    if (receipt['dataset'] != data.fingerprint or sha256(path) != receipt['files'][split]
            or sha256(rays.pose.POSE) != receipt['pose_sha256']
            or not set(pose['fit_ids']).issubset(train_names)):
        raise ValueError('The scan maps or camera calibration have different source specimens.')
    with np.load(path, allow_pickle=False) as archive:
        split_ids = data.train if split == 'train' else data.val
        np.testing.assert_array_equal(archive['ids'], split_ids)
        maps = pool_cells(archive['targets'][:, :, 0].astype('f'))
    flattened = maps.reshape(len(split_ids), VIEWS, GRID * GRID)
    return flattened, flattened[np.searchsorted(split_ids, ids), slots], receipt['files'][split]


def profile_and_residual(thickness, bands):
    counts = bands.sum(1)
    profile = (thickness[..., None] * bands).sum(1) / counts.clip(1.)
    residual = (thickness - (bands * profile[:, None]).sum(-1)) * bands.sum(-1)
    return profile, residual


def permutation(bands, seed):
    rng = np.random.default_rng(seed)
    order = np.broadcast_to(np.arange(GRID * GRID), bands.shape[:2]).copy()
    for row, groups in enumerate(bands):
        for plane in groups.T:
            inside = np.flatnonzero(plane)
            order[row, inside] = rng.permutation(inside)
    return order


def transfer_order(value, template, bands):
    """Keep the exact per-band thickness values but impose another scan's spatial ranks."""
    answer = value.copy()
    for row, groups in enumerate(bands):
        for plane in groups.T:
            inside = np.flatnonzero(plane)
            order = inside[np.argsort(template[row, inside], kind='stable')]
            answer[row, order] = np.sort(value[row, inside])
    return answer


def teaching(data, ids, slots, bands, maps, true):
    rng = np.random.default_rng(814)
    donors = np.full(len(data.train), -1)
    for label in np.unique(data.classes[data.train]):
        positions = np.flatnonzero(data.classes[data.train] == label)
        order = positions[np.argsort(data.targets[data.train[positions], 0])]
        donors[order] = np.roll(order, len(order) // 2)
    if (donors == np.arange(len(donors))).any() or (donors < 0).any():
        raise ValueError('The same-class control requires an alternative for each training specimen.')
    row = np.searchsorted(data.train, ids)
    profile, residual = profile_and_residual(true, bands)
    wrong_view = maps[row, (slots + rng.choice((5, 7, 9, 11, 13, 15), len(row))) % VIEWS]
    wrong_food = maps[donors[row], slots]
    controls = dict(aligned=residual, shuffled=np.take_along_axis(residual, permutation(bands, 837), axis=1),
                    wrong_view=transfer_order(residual, wrong_view, bands),
                    wrong_specimen=transfer_order(residual, wrong_food, bands), aligned_silhouette=residual)
    for reference in controls.values():
        for k in range(BANDS):
            mask = bands[..., k] > 0.
            np.testing.assert_array_equal(np.sort(reference * mask, axis=1),
                                          np.sort(residual * mask, axis=1))
    return profile, controls, donors


class Student(nn.Module):
    def __init__(self, patch_dim, global_dim):
        super().__init__()
        self.global_encoder = nn.Sequential(nn.Linear(global_dim, 96), nn.LayerNorm(96), nn.GELU())
        self.patch_encoder = nn.Sequential(nn.Conv2d(patch_dim + 7, 64, 1), nn.GroupNorm(8, 64), nn.GELU())
        self.context = nn.Linear(96, 64)
        self.local = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                                   nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.profile = nn.Linear(160, BANDS)
        self.residual = nn.Conv2d(64, 1, 1)
        self.portion = nn.Sequential(nn.Linear(96 + 64 * 2 + 16 + BANDS, 128), nn.LayerNorm(128),
                                     nn.GELU(), nn.Linear(128, 2))

    def encode(self, tokens, raster, bands, appearance):
        overall = self.global_encoder(appearance)
        patch = self.patch_encoder(torch.cat((tokens, raster), dim=1)) + self.context(overall)[..., None, None]
        patch = patch + self.local(patch)
        support = bands.sum(2)
        flat = patch.flatten(2)
        visible = (flat * support[:, None]).sum(-1) / support.sum(1, keepdim=True)
        profile = self.profile(torch.cat((overall, visible), 1)).sigmoid()
        residual = self.residual(patch).flatten(1).tanh() * .55
        band_mean = (residual[..., None] * bands).sum(1) / bands.sum(1).clamp_min(1.)
        residual = (residual - (bands * band_mean[:, None]).sum(2)) * support
        return overall, flat, visible, profile, residual

    def regress(self, overall, flat, visible, profile, residual, bands):
        support = bands.sum(2)
        thickness = ((bands * profile[:, None]).sum(2) + residual).clamp(0., 1.)
        weight = (.30 + thickness) * support
        pooled = (flat * weight[:, None]).sum(-1) / weight.sum(1, keepdim=True)
        layout = F.avg_pool2d((thickness * support).reshape(-1, 1, GRID, GRID), 2).flatten(1)
        return self.portion(torch.cat((overall, visible, pooled, layout, profile), dim=1))


def tensors(values):
    return tuple(torch.as_tensor(v, device='cuda') for v in values)


def select_features(batch, arm):
    tokens, raster, bands, appearance = batch
    if arm == 'aligned_silhouette':
        raster = torch.cat((raster[:, :4], torch.zeros_like(raster[:, 4:])), 1)
        tokens = torch.zeros_like(tokens)
    return tokens, raster, bands, appearance


def train(data, inputs):
    ids, slots, n, tokens, raster, bands, appearance, proof = inputs
    maps, truth, scan_hash = load_scan(data, 'train', ids, slots)
    profiles, locals_, donors = teaching(data, ids, slots, bands, maps, truth)
    rgba = tensors((tokens, raster, bands, appearance))
    task = np.log1p(data.targets[ids])
    mean, spread = task.mean(0), task.std(0)
    task, profiles = tensors(((task - mean) / spread, profiles))
    local_targets = {name: tensors((value,))[0] for name, value in locals_.items()}
    key = {'source_sha256': sha256(__file__), 'rgb_inputs': proof, 'training_scan_sha256': scan_hash,
           'train_images': n, 'training_objects': len(data.train), 'grid': GRID, 'epochs': EPOCHS,
           'seeds': list(SEEDS), 'arms': list(ARMS), 'label_center': mean.tolist(), 'label_sd': spread.tolist(),
           'same_class_donors': dict(zip(data.train.tolist(), data.train[donors].tolist(), strict=True)),
           'development_labels_used': 0, 'historical_test_evaluations': 0, 'checkpoints': {}}
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        generator = torch.Generator().manual_seed(seed + 2100)
        batches = [torch.randperm(n, generator=generator).to('cuda').split(96) for _ in range(EPOCHS)]
        for arm in ARMS:
            seed_everything(seed)
            model = Student(tokens.shape[1], appearance.shape[1]).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00012)
            for epoch_batches in batches:
                for ix in epoch_batches:
                    batch = select_features(tuple(v[ix] for v in rgba), arm)
                    encoded = model.encode(*batch)
                    amount = model.regress(*encoded, batch[2])
                    loss = F.smooth_l1_loss(amount, task[ix], beta=.5)
                    profile, residual = encoded[-2:]
                    if arm != 'rgb':
                        has_band = batch[2].sum(1) > 0.
                        loss = loss + 2.4 * ((profile - profiles[ix]).square() * has_band).sum() / has_band.sum()
                    if arm in local_targets:
                        mask = batch[2].sum(-1)
                        loss = loss + 7.2 * ((residual - local_targets[arm][ix]).square() * mask).sum() / mask.sum()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                scheduler.step()
            if not torch.isfinite(loss):
                raise ValueError(f'Non-finite loss for {arm} seed {seed}.')
            name = f'{arm}-{seed}.pt'
            atomic_checkpoint(OUTPUT / name, model.state_dict())
            key['checkpoints'][name] = sha256(OUTPUT / name)
            print(f'Trained {arm}, seed {seed}, final minibatch loss {loss.item():.4f}', flush=True)
    atomic_json(OUTPUT / 'training-lock.json', key)


@torch.inference_mode()
def inference(model, batch, arm, order):
    out = {key: [] for key in ('profile', 'residual', 'latent', *CONDITIONS)}
    for indices in torch.arange(len(order), device='cuda').split(128):
        inputs = select_features(tuple(value[indices] for value in batch), arm)
        overall, patch, visible, profile, residual = model.encode(*inputs)
        out['profile'].append(profile.cpu().numpy())
        out['residual'].append(residual.cpu().numpy())
        out['latent'].append(patch.transpose(1, 2).cpu().numpy())
        maps = (residual, residual.gather(1, order[indices]), torch.zeros_like(residual))
        for condition, local in zip(CONDITIONS, maps, strict=True):
            out[condition].append(model.regress(overall, patch, visible, profile, local, inputs[2]).cpu().numpy())
    return {key: np.concatenate(value) for key, value in out.items()}


def probe(latent, bands, train_target, n):
    """Use the same train-only linear probe for all arms, including RGB-only."""
    # Remove band means from each latent channel to isolate variation beyond contour distance.
    means = bands.transpose(0, 2, 1) @ latent / bands.sum(1)[..., None].clip(1.)
    features = (latent - bands @ means) * bands.sum(2, keepdims=True)
    x = features[:n].reshape(-1, latent.shape[-1]).astype(float)
    beta = np.linalg.solve(x.T @ x + 15. * np.eye(x.shape[1]), x.T @ train_target.ravel())
    return features[n:] @ beta


def intervals(before, after, draw):
    diff = (after - before).reshape(-1, VIEWS).mean(1)
    return {'delta': float(diff.mean()), 'ci95': np.quantile(diff[draw].mean(1), [.025, .975]).tolist(),
            'without_largest_win': float(np.delete(diff, diff.argmin()).mean()),
            'wins': int((diff < 0).sum()), 'specimens': len(diff)}


def evaluate(data, inputs):
    ids, slots, n, tokens, raster, bands, appearance, proof = inputs
    lock = read_json(OUTPUT / 'training-lock.json')
    if sha256(__file__) != lock['source_sha256'] or proof != lock['rgb_inputs']:
        raise ValueError('The trained students use a different RGB input or script.')
    _, target_train, train_hash = load_scan(data, 'train', ids[:n], slots[:n])
    if train_hash != lock['training_scan_sha256']:
        raise ValueError('The probe training scans changed.')
    _, residual_train = profile_and_residual(target_train, bands[:n])
    rgba = tensors((tokens, raster, bands, appearance))
    order, = tensors((permutation(bands, 4731),))
    outputs = {}
    for arm in ARMS:
        outputs[arm] = []
        for seed in SEEDS:
            path = OUTPUT / f'{arm}-{seed}.pt'
            if sha256(path) != lock['checkpoints'][path.name]:
                raise ValueError(f'Checkpoint hash mismatch for {path.name}.')
            model = Student(tokens.shape[1], appearance.shape[1]).cuda().eval()
            model.load_state_dict(torch.load(path, weights_only=True))
            predicted = inference(model, rgba, arm, order)
            local = probe(predicted.pop('latent'), bands, residual_train, n)
            outputs[arm].append({**{k: v[n:] for k, v in predicted.items()}, 'probe': local})
        print('Replayed RGB-only predictions for', arm, flush=True)

    # Development point clouds are opened only after the RGB predictions and probes are fixed.
    _, target, dev_hash = load_scan(data, 'dev', ids[n:], slots[n:])
    profile, residual = profile_and_residual(target, bands[n:])
    support = bands[n:].sum(-1)
    a = (target > .03)
    b = support > 0.
    photo_iou = (a & b).sum(1) / (a | b).sum(1)
    exterior = target > .03
    volume = data.targets[ids[n:], 0]
    large = volume >= np.quantile(data.targets[data.train, 0], .75)
    classes = data.classes[ids[n:]]
    bounds = {label: data.targets[data.train[data.classes[data.train] == label], 0].max()
              for label in np.unique(data.classes[data.train])}
    above = volume > np.array([bounds.get(label, np.inf) for label in classes])
    labels = data.targets[ids[n:]]
    mean, scale = (np.array(lock[key]) for key in ('label_center', 'label_sd'))
    report, ledger, errors, archive = {}, [], {}, {}
    for arm, seeds in outputs.items():
        rows = []
        for seed, pred in zip(SEEDS, seeds, strict=True):
            local = pred['residual']
            est = (bands[n:] * pred['profile'][:, None]).sum(-1) + local
            est = est.clip(0., 1.) * support
            aligned = (abs(local - residual) * support).sum(1) / support.sum(1) * 100
            probed = (abs(pred['probe'] - residual) * support).sum(1) / support.sum(1) * 100
            relative = (abs(est - target) * support).sum(1) / support.sum(1) * 100
            answer_share = target * support
            answer_share /= answer_share.sum(1, keepdims=True).clip(1.e-8)
            mass_share = est / est.sum(1, keepdims=True).clip(1.e-8)
            region_error = 50 * abs(mass_share - answer_share).sum(1)
            amount = {key: np.expm1((pred[key] * scale + mean).clip(0., 10.)) for key in CONDITIONS}
            abs_error = abs(amount['normal'] - labels)
            rows.append({'seed': seed, 'residual_mae_pp': float(aligned.mean()),
                         'linear_probe_residual_mae_pp': float(probed.mean()),
                         'thickness_mae_pp': float(relative.mean()),
                         'regional_volume_disagreement_pp': float(region_error.mean()),
                         'mae_ml_kcal': abs_error.mean(0).tolist(),
                         'volume_above_class_max_mae_ml': float(abs_error[above, 0].mean()),
                         'volume_upper_quartile_mae_ml': float(abs_error[large, 0].mean()),
                         'volume_mape_pct': float((abs_error[:, 0] / volume).mean() * 100),
                         'interventions_volume_mae_ml': {k: float(abs(v[:, 0] - volume).mean())
                                                         for k, v in amount.items()}})
            errors[arm, seed] = np.stack((aligned, probed, relative, region_error, abs_error[:, 0], abs_error[:, 1],
                                           abs(amount['permute_residual'][:, 0] - volume),
                                           abs(amount['remove_residual'][:, 0] - volume)))
            archive[f'{arm}_{seed}_relative_thickness'] = est.astype('f4')
            archive[f'{arm}_{seed}_per_band_residual'] = local.astype('f4')
            for i in range(len(est)):
                ledger.append({'arm': arm, 'seed': seed, 'object_id': data.objects[ids[n + i]]['object_id'],
                               'rgb_member': data.objects[ids[n + i]]['views'][slots[n + i]],
                               'true_volume_ml': float(volume[i]), 'true_energy_kcal': float(labels[i, 1]),
                               'volume_ml': float(amount['normal'][i, 0]),
                               'energy_kcal': float(amount['normal'][i, 1]),
                               'local_residual_mae_pp': float(aligned[i]), 'linear_probe_mae_pp': float(probed[i]),
                               'thickness_mae_pp': float(relative[i]),
                               'regional_volume_disagreement_pp': float(region_error[i]),
                               'permuted_volume_ml': float(amount['permute_residual'][i, 0]),
                               'removed_volume_ml': float(amount['remove_residual'][i, 0])})
        report[arm] = rows
    fields = ('local_residual_pp', 'probe_residual_pp', 'relative_thickness_pp', 'local_volume_share_pp',
              'volume_ml', 'energy_kcal', 'permuted_volume_ml', 'removed_volume_ml')
    average = {arm: np.stack([errors[arm, s] for s in SEEDS]).mean(0) for arm in ARMS}
    draw = np.random.default_rng(4185).integers(len(data.val), size=(12000, len(data.val)))
    comparisons = {}
    scores = {}
    for arm in ARMS:
        scores[arm] = dict(zip(fields, average[arm].mean(1).tolist(), strict=True))
        if arm != 'aligned':
            comparisons['aligned_vs_' + arm] = {k: intervals(average[arm][j], average['aligned'][j], draw)
                                                for j, k in enumerate(fields[:6])}
    for j, intervention in enumerate(CONDITIONS[1:], start=6):
        comparisons['aligned_' + intervention] = intervals(average['aligned'][4], average['aligned'][j], draw)
    comparisons['aligned_vs_zero_residual'] = intervals(
        (abs(residual) * support).sum(1) / support.sum(1) * 100, average['aligned'][0], draw)
    path = OUTPUT / 'development-predictions.csv'
    save_csv(path, ledger)
    map_path = OUTPUT / 'development-maps.npz'
    np.savez_compressed(map_path, ids=ids[n:], slots=slots[n:], target=target, support=support,
                        target_local_residual=residual, iou=photo_iou, **archive)
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(OUTPUT / 'training-lock.json'),
                'dev_scan_sha256': dev_hash, 'prediction_sha256': sha256(path), 'map_sha256': sha256(map_path),
                'arms': report, 'mean_over_seeds': scores, 'paired': comparisons,
                'geometry_reference': 'relative ray thickness through scan convex hull on image foreground',
                'dev_specimens': len(data.val), 'dev_views': len(ids) - n, 'historical_test_evaluations': 0,
                'upper_quartile_objects': int(large.sum() // VIEWS), 'above_class_max_objects': int(above.sum() // VIEWS),
                'projected_scan_visibility_iou_median': float(np.median(photo_iou)),
                'scan_cells_included_fraction': float((exterior & b).sum() / exterior.sum())})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    data = Development.load(PREPARED)
    inputs = load_rgb(data, args.stage)
    (train if args.stage == 'train' else evaluate)(data, inputs)
