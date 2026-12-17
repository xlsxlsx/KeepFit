"""Match summary-only and spatial MoGe-3 heads on a locked single-view grid cache."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from . import metafood3d_v2_seed7_area_shape_slopes as shape_anchor
from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_grid import CHANNELS, OUTPUT as GRID, SIDE, TRAIN_VIEWS, frame_indices
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-moge3-spatial-v1'
REFERENCE = shape_anchor.OUTPUT / 'shape-conditioned.csv'
EPOCHS = 22
BATCH = 96
ARMS = ('summary-only', 'spatial-layout')
STRENGTHS = np.asarray([0., .125, .25, .5, .75, 1.])


def read_grid(data, path):
    manifest = path / 'protocol.json'
    package = path / 'maps.npz'
    spec = read_json(manifest)
    summary = read_json(path / 'summary.json')
    expected = frame_indices(data)
    cache_rgb = read_json(data.root / 'dataset.json')['cache_sha256']['rgb.npy']
    extractor = Path(__file__).with_name('metafood3d_v2_moge3_grid.py')
    if spec != {k: summary[k] for k in spec} or (spec['dataset'] != data.fingerprint
            or spec['seed'] != common.SEED or spec['test_evaluations'] != 0 or spec['images_per_prediction'] != 1
            or spec['train_views_per_object'] != TRAIN_VIEWS or spec['dev_views_per_object'] != VIEWS
            or spec['channels'] != list(CHANNELS) or spec['image_cache_sha256'] != cache_rgb
            or spec['source_sha256'] != sha256(extractor) or spec['model_sha256'] != comparison.WEIGHT_SHA256
            or spec['num_tokens'] != 1225 or spec['refine_steps'] != 0
            or summary['protocol_sha256'] != sha256(manifest) or summary['archive_sha256'] != sha256(package)):
        raise ValueError('Grid cache signature, feature implementation or original dataset scope differs.')
    with np.load(package, allow_pickle=False) as source:
        ids = source['row_ids']
        maps = source['maps']
    if (not np.array_equal(ids, expected) or tuple(maps.shape) != (len(ids), len(CHANNELS), SIDE, SIDE)
            or maps.dtype != np.float16 or not np.isfinite(maps).all()
            or np.min(maps[:, 6]) < 0. or np.max(maps[:, 6]) > 1. or np.any(maps[:, 6].sum((1, 2)) <= 0.)):
        raise ValueError('Unexpected single-image grid rows or map values.')
    return ids, torch.from_numpy(maps.astype(np.float32)), summary


def prepare(data, grid):
    ids, point_map, spec = read_grid(data, grid)
    frozen, outline, dino_hash = common.rgb_inputs(data)
    dense, dense_spec = common.checked_moge(comparison.DENSE, data, comparison.WEIGHT_SHA256)
    if dense_spec['tokens'] != spec['num_tokens']:
        raise ValueError('Summary geometry token setting differs from the grid.')
    arrays = [torch.from_numpy(x.reshape(len(data.objects) * VIEWS, -1)[ids]) for x in frozen]
    coverage = point_map[:, 6:7]
    visible = point_map[:, :6] * coverage
    weight = coverage.sum((2, 3)).clamp_min(.001)
    average = visible.sum((2, 3)) / weight
    moment2 = (point_map[:, :6].square() * coverage).sum((2, 3)) / weight
    global_map = torch.cat((average, (moment2 - average.square()).clamp_min(0.).sqrt(), coverage.mean((2, 3))), 1)
    outline_rows = outline.reshape(len(data.objects) * VIEWS, -1)[ids]
    dense_rows = dense.reshape(len(data.objects) * VIEWS, -1)[ids]
    summary = torch.cat((torch.from_numpy(outline_rows), torch.from_numpy(dense_rows), global_map), dim=1)
    spatial = F.avg_pool2d(torch.cat((visible, coverage), 1), kernel_size=2)
    pooled = spatial.mean((2, 3), keepdim=True).expand_as(spatial).contiguous()
    return ids, (*arrays, summary), {ARMS[0]: pooled, ARMS[1]: spatial}, spec, dense_spec, dino_hash


class Reader(nn.Module):
    def __init__(self, sizes, summary_center, summary_scale, log_center, classes):
        super().__init__()
        self.visual = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU())
                                    for width in sizes)
        self.summary = nn.Sequential(nn.Linear(len(summary_center), 64), nn.LayerNorm(64), nn.GELU())
        self.map = nn.Sequential(nn.Conv2d(len(CHANNELS), 16, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GELU(),
                                 nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        self.shared = nn.Sequential(nn.Linear(48 * len(sizes) + 64 + 96, 128), nn.LayerNorm(128),
                                    nn.GELU(), nn.Dropout(.16))
        self.amount = nn.Linear(128, 3)
        self.category = nn.Linear(128, classes)
        self.register_buffer('summary_center', summary_center)
        self.register_buffer('summary_scale', summary_scale)
        self.register_buffer('log_center', log_center)

    def forward(self, amounts, grid):
        visual = [tower(x) for tower, x in zip(self.visual, amounts[:-1], strict=True)]
        summary = ((amounts[-1] - self.summary_center) / self.summary_scale).clamp(-6., 6.)
        latent = self.shared(torch.cat((*visual, self.summary(summary), self.map(grid)), 1))
        return (self.amount(latent) + self.log_center).clamp(0., 9.4), self.category(latent)


def train_arm(data, arrays, maps, ids, train, held, truth, log_truth):
    seed_everything(common.SEED)
    rng = torch.Generator().manual_seed(common.SEED)
    train_rows = torch.as_tensor(np.flatnonzero(np.isin(ids // VIEWS, train)))
    held_rows = torch.as_tensor(np.flatnonzero(np.isin(ids // VIEWS, held)))
    object_ids = torch.from_numpy(ids // VIEWS)
    classes = torch.from_numpy(data.classes)
    tabular = arrays[-1][train_rows]
    model = Reader([value.shape[1] for value in arrays[:-1]], tabular.mean(0), tabular.std(0).clamp_min(.035),
                   log_truth[train].mean(0), len(data.labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.035)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00008)
    means = truth[train].mean(0).clamp_min(.01)
    history = []
    for _ in range(EPOCHS):
        model.train()
        loss_sum = 0.
        for k in train_rows[torch.randperm(len(train_rows), generator=rng)].split(BATCH):
            labels = object_ids[k]
            logs, classification = model(tuple(x[k] for x in arrays), maps[k])
            amount = torch.expm1(logs)
            log_loss = F.smooth_l1_loss(logs, log_truth[labels], beta=.25)
            raw_loss = F.smooth_l1_loss(amount / means, truth[labels] / means, beta=.09)
            density = F.smooth_l1_loss(logs[:, 1] - logs[:, 2], log_truth[labels, 1] - log_truth[labels, 2], beta=.24)
            loss = log_loss + 1.1 * raw_loss + .23 * F.cross_entropy(classification, classes[labels], label_smoothing=.04) + .18 * density
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(k)
        scheduler.step()
        history.append(loss_sum / len(train_rows))
    model.eval()
    with torch.inference_mode():
        inferred = torch.cat([torch.expm1(model(tuple(v[k] for v in arrays), maps[k])[0]) for k in held_rows.split(192)])
        k = held_rows[:1]
        single = torch.expm1(model(tuple(v[k] for v in arrays), maps[k])[0])
        if not torch.allclose(single, inferred[:1], atol=.003, rtol=2.e-6):
            raise ValueError('A single-row replay does not match batched inference.')
    return held_rows.numpy(), inferred.numpy(), model.state_dict(), history


def main(args):
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    ids, arrays, maps, spec, dense_spec, dino_hash = prepare(data, args.grid)
    proof = read_json(shape_anchor.OUTPUT / 'results.json')
    if proof['ledger_sha256'] != sha256(REFERENCE) or proof['training_lock_sha256'] != sha256(
            shape_anchor.OUTPUT / 'training-lock.json'):
        raise ValueError('The frozen 27.073% anchor differs from its signed run.')
    truth = torch.zeros((len(data.objects), 3))
    truth[data.train] = torch.from_numpy(np.column_stack((data.targets[data.train], training_mass(data)[data.train])))
    log_truth = torch.log1p(truth)
    training_images = np.isin(ids // VIEWS, data.train)
    evaluation_images = ~training_images
    positions = np.full(len(ids), -1)
    positions[training_images] = np.arange(training_images.sum())
    oof = {key: np.full((int(training_images.sum()), 3), np.nan) for key in ARMS}
    folds = []
    for train, held in data.folds(common.SEED):
        for key in ARMS:
            rows, values, _, _ = train_arm(data, arrays, maps[key], ids, train, held, truth, log_truth)
            oof[key][positions[rows]] = values
        folds.append({'fit_ids': train.tolist(), 'held_ids': held.tolist()})
        print(f'Single-image grid fold {len(folds)}/5 completed.', flush=True)
    target_oof = truth[ids[training_images] // VIEWS].numpy()
    if any(not np.isfinite(x).all() for x in oof.values()):
        raise ValueError('Missing in-fold predictions from one or more held training subjects.')
    weak, scores = oof[ARMS[0]][:, :2], oof[ARMS[1]][:, :2]
    errors = np.stack([np.abs(common.transfer(weak, weak, scores, w) - target_oof[:, :2]).mean(0) for w in STRENGTHS])
    weights = STRENGTHS[errors.argmin(0)]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'training-oof.npz', row_ids=ids[training_images], summary=oof[ARMS[0]], spatial=oof[ARMS[1]])
    evidence = {'seed': common.SEED, 'dataset': data.fingerprint, 'test_evaluations': 0, 'images_per_prediction': 1,
                'grid': spec, 'dense_geometry_summary': dense_spec, 'dino_sha256': dino_hash, 'epochs': EPOCHS,
                'source_sha256': sha256(Path(__file__)), 'grid_source_sha256': spec['source_sha256'], 'folds': folds,
                'reference_sha256': sha256(REFERENCE), 'strengths': weights.tolist(),
                'oof_mae_ml_kcal_g': {k: np.abs(x - target_oof).mean(0).tolist() for k, x in oof.items()},
                'oof_mae_by_strength': errors.tolist(), 'strength_grid': STRENGTHS.tolist(),
                'oof_sha256': sha256(out / 'training-oof.npz'), 'training_images': int(training_images.sum()),
                'development_images': int(evaluation_images.sum()), 'summary_only_map': 'same-image global channel mean',
                'spatial_map': 'same-image foreground-weighted XYZ and normals plus coverage in 14x14 grid'}
    atomic_json(out / 'training-lock.json', evidence)

    reference = open_ledger(REFERENCE, data)
    direct = {}
    details = {}
    expected = np.flatnonzero(evaluation_images)
    for key in ARMS:
        rows, value, state, loss = train_arm(data, arrays, maps[key], ids, data.train, data.val, truth, log_truth)
        if not np.array_equal(rows, expected):
            raise ValueError('Development prediction identity order is incomplete.')
        direct[key] = value[:, :2].reshape(len(data.val), VIEWS, 2)
        checkpoint = out / f'{key}.pt'
        atomic_checkpoint(checkpoint, {'model': state, 'loss': loss, 'grid_protocol': spec})
        details[key] = {'checkpoint_sha256': sha256(checkpoint), 'train_loss': loss}
    combined = common.transfer(reference, direct[ARMS[0]], direct[ARMS[1]], weights) if np.any(weights) else reference
    outcomes = {'reference': reference, **direct, 'oof-locked-transfer': combined}
    records = {}
    for key, result in outcomes.items():
        path = out / f'{key}.csv'
        save_predictions(path, data, result, data.val)
        records[key] = {'score': metrics(data, result, data.val), 'ledger_sha256': sha256(path)}
        print(f'{key}: {records[key]["score"]["selection_score"]:.6%}', flush=True)
    atomic_json(out / 'results.json', {'training_lock_sha256': sha256(out / 'training-lock.json'), 'seed': common.SEED,
                'dataset': data.fingerprint, 'test_evaluations': 0, 'images_per_prediction': 1, 'candidates': records,
                'paired_spatial_vs_summary': paired(data, direct[ARMS[0]], direct[ARMS[1]]),
                'paired_transfer_vs_reference': paired(data, reference, combined), 'matched_models': details})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--grid', type=Path, default=GRID)
    cli.add_argument('--output', type=Path, default=OUTPUT)
    main(cli.parse_args())
