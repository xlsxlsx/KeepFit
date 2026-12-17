"""Fit matched single-RGB quantity heads with original, 1x, 2D, and 3D inputs."""

import argparse
import hashlib
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_mesh_raster import SIZE
from .metafood3d_v2_mesh_scale_data import ANGLES, OUTPUT, PREPARED, RENDERED, SCALES
from .metafood3d_v2_mesh_scale_data import archive_weights, verify_archive
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30 import Development, OUTPUT as RGB_STUDY, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import foreground_features
from .metafood3d_v2_under30_nutrient import CropEncoder
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS, native_crop


ARMS = ('original_rgb', 'mesh_1x', 'image_resize', 'mesh_3d_scale')
BASE_BATCH, EXTRA_PAIRS = 96, 16
EPOCHS = 24
PAIR_WEIGHT = .20
AUG_WEIGHT = .45
APPEARANCE, GEOMETRY = 1280, 15


def model_weights():
    return {key: WEIGHTS / Path(spec.url).name for key, spec in BACKBONES.items()}


def appearance_encoder(device):
    return CropEncoder(model_weights()).eval().requires_grad_(False).to(device)


def normalize_feats(appearance, shape, standard, device):
    appearance = torch.as_tensor(appearance, dtype=torch.float32, device=device)
    appearance = torch.cat([F.normalize(block, dim=-1) * math.sqrt(block.shape[-1])
                            for block in appearance.split((768, 512), dim=-1)], dim=-1)
    shape = torch.as_tensor(shape, dtype=torch.float32, device=device)
    mean, spread = (value.to(device) for value in standard)
    geometry = ((shape[..., :GEOMETRY] - mean) / spread).clamp(-8., 8.)
    return torch.cat((appearance, geometry), dim=-1)


@torch.inference_mode()
def encode_rgb(images, encoder, device, crops=None):
    feats, outlines = [], []
    for start in range(0, len(images), 64):
        batch = images[start:start + 64]
        inputs = (np.stack([native_crop(Image.fromarray(image)) for image in batch])
                  if crops is None else crops[start:start + 64])
        feats.append(encoder(torch.from_numpy(inputs).to(device)).cpu().numpy())
        outlines.extend(foreground_features(image) for image in batch)
    return np.concatenate(feats), np.stack(outlines)


def zoom_on_canvas(frame, factor):
    inv = 1. / factor
    offset = .5 * SIZE * (1. - inv)
    return np.asarray(Image.fromarray(frame).transform((SIZE, SIZE), Image.Transform.AFFINE,
                                                      (inv, 0, offset, 0, inv, offset),
                                                      Image.Resampling.BICUBIC, fillcolor=(0, 0, 0)))


def render_features(output, folder, sources, encoder, device):
    path = output / 'fitted-render-features.npz'
    stamp = path.with_suffix('.json')
    recipe = {'render_manifest': sha256(output / 'render-manifest.json'),
              'fit_source_sha256': sha256(Path(__file__)), 'source_ids': [row['index'] for row in sources],
              'weights': {key: sha256(value) for key, value in model_weights().items()}}
    if path.exists() and stamp.exists():
        previous = read_json(stamp)
        if previous['recipe'] == recipe and previous['sha256'] == sha256(path):
            with np.load(path, allow_pickle=False) as cached:
                return {name: (cached[f'{name}_appearance'], cached[f'{name}_outline'])
                        for name in ARMS[1:]}
    views = len(ANGLES)
    batches = {name: ([], []) for name in ARMS[1:]}
    for start in range(0, len(sources), 10):
        pack = sources[start:start + 10]
        buffers = []
        for source in pack:
            file = folder / source['file']
            if sha256(file) != source['render_sha256']:
                raise ValueError(f'Render cache checksum mismatch for {file}')
            with np.load(file, allow_pickle=False) as loaded:
                rgb = loaded['rgb']
            if rgb.shape != (len(SCALES), views, SIZE, SIZE, 3):
                raise ValueError(f'Unexpected scale or pose data for {file}')
            buffers.append(rgb)
        variants = np.stack(buffers)
        base = variants[:, 1]
        resized = np.stack([np.stack([[zoom_on_canvas(image, factor) for image in frames]
                                      for factor in (SCALES[0], SCALES[2])]) for frames in base])
        for name, values in (('mesh_1x', base[:, None]), ('image_resize', resized),
                             ('mesh_3d_scale', variants[:, (0, 2)])):
            visual, shapes = encode_rgb(values.reshape(-1, SIZE, SIZE, 3), encoder, device)
            prefix = values.shape[:3]
            batches[name][0].append(visual.reshape(*prefix, -1))
            batches[name][1].append(shapes.reshape(*prefix, -1))
        print(f'Prepared single-RGB augment features for {start + len(pack)}/{len(sources)} meshes.', flush=True)
    arrays = {name: (np.concatenate(parts), np.concatenate(outlines)) for name, (parts, outlines) in batches.items()}
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **{f'{name}_{kind}': result for name, pair in arrays.items()
                                     for kind, result in zip(('appearance', 'outline'), pair, strict=True)})
    temporary.replace(path)
    atomic_json(stamp, {'recipe': recipe, 'sha256': sha256(path)})
    return arrays


class Quantity(nn.Module):
    def __init__(self, center):
        super().__init__()
        self.register_buffer('center', center)
        self.appearance = nn.Sequential(nn.Linear(APPEARANCE, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.25))
        self.outline = nn.Sequential(nn.Linear(GEOMETRY, 48), nn.LayerNorm(48), nn.GELU())
        self.join = nn.Sequential(nn.Linear(208, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.18), nn.Linear(96, 2))
        nn.init.zeros_(self.join[-1].weight)
        nn.init.zeros_(self.join[-1].bias)

    def forward(self, x):
        appearance, shape = x.split((APPEARANCE, GEOMETRY), dim=-1)
        return self.center + self.join(torch.cat((self.appearance(appearance), self.outline(shape)), dim=-1))


class Density(nn.Module):
    def __init__(self, center):
        super().__init__()
        self.register_buffer('center', center)
        self.readout = nn.Sequential(nn.Linear(APPEARANCE, 192), nn.LayerNorm(192), nn.GELU(),
                                     nn.Dropout(.24), nn.Linear(192, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, x):
        return self.center + self.readout(x[..., :APPEARANCE]).squeeze(-1)


def schedule(count, sources, epochs, device):
    rng = np.random.default_rng(SCREEN_SEED)
    steps = math.ceil(count / BASE_BATCH)
    digest = hashlib.sha256()
    plan = []
    for _ in range(epochs):
        main = rng.permutation(count)
        source = rng.integers(sources, size=(steps, EXTRA_PAIRS))
        view = rng.integers(len(ANGLES), size=(steps, EXTRA_PAIRS))
        for part in (main, source, view):
            digest.update(part.astype('<i8', copy=False).tobytes())
        plan.append(tuple(torch.as_tensor(x, device=device) for x in (main, source, view)))
    return plan, steps, digest.hexdigest()


def quantity_cost(predicted, expected, normalizer):
    error_units = (predicted.exp() - expected.exp()) / normalizer
    return .62 * F.smooth_l1_loss(predicted, expected, beta=.22) + .38 * F.smooth_l1_loss(
        error_units, torch.zeros_like(error_units), beta=.12)


def optimizer_for(model, plan, steps):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.025, fused=model.center.is_cuda)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.0006, epochs=len(plan),
                                                   steps_per_epoch=steps, pct_start=.17)
    return optimizer, schedule


def finish_step(model, cost, optimizer, scheduler):
    optimizer.zero_grad(set_to_none=True)
    cost.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()


def fit_density(features, target, plan, steps, output):
    seed_everything(SCREEN_SEED)
    energy = target[:, 2].repeat_interleave(VIEWS)
    mass = target[:, 1].repeat_interleave(VIEWS)
    log_density = (energy / mass).clamp_min(.005).log()
    net = Density(log_density.mean()).to(features.device)
    optimizer, scheduler = optimizer_for(net, plan, steps)
    history = []
    average = energy.mean()
    for order, _, _ in plan:
        total = torch.zeros((), device=features.device)
        for sample in order.split(BASE_BATCH):
            log_value = net(features[sample]).clamp(-5.3, math.log(9.5))
            weighted_units = (log_value.exp() * mass[sample] - energy[sample]) / average
            cost = .65 * F.smooth_l1_loss(log_value, log_density[sample], beta=.24) + .35 * F.smooth_l1_loss(
                weighted_units, torch.zeros_like(weighted_units), beta=.10)
            finish_step(net, cost, optimizer, scheduler)
            total += cost.detach()
        history.append({'epoch': len(history) + 1, 'fit_loss': float(total / steps)})
    atomic_checkpoint(output, {'state': net.state_dict(), 'history': history, 'seed': SCREEN_SEED,
                               'training_scope': 'Original training RGB only'})
    print(f"Locked shared kcal/g predictor after {len(history)} epochs, loss {history[-1]['fit_loss']:.5f}.", flush=True)


def fit_quantity(name, features, extras, truth, parents, plan, steps, output):
    seed_everything(SCREEN_SEED)
    normalizer = truth[:, :2].mean(0)
    original_labels = truth[:, :2].log()
    log_scales = truth.new_tensor([3 * math.log(SCALES[0]), 3 * math.log(SCALES[2])])
    net = Quantity(original_labels.mean(0)).to(features.device)
    optimizer, scheduler = optimizer_for(net, plan, steps)
    history = []
    for order, source_ids, camera_ids in plan:
        sums = torch.zeros(3, device=features.device)
        for step, batch in enumerate(order.split(BASE_BATCH)):
            source, angle = source_ids[step], camera_ids[step]
            labels = original_labels[parents[source]][:, None].expand(-1, 2, -1)
            if name == 'original_rgb':
                frames = parents[source] * VIEWS + (angle * VIEWS // len(ANGLES))
                additional = features[frames, None].expand(-1, 2, -1)
            elif name == 'mesh_1x':
                additional = extras[source, 0, angle, None].expand(-1, 2, -1)
            else:
                additional = extras[source, :, angle]
                labels = labels + log_scales[None, :, None]
            both = torch.cat((features[batch], additional.flatten(0, 1)), dim=0)
            real, extra = net(both).clamp(-4., 8.5).split((len(batch), 2 * EXTRA_PAIRS))
            extra = extra.reshape(EXTRA_PAIRS, 2, 2)
            primary = quantity_cost(real, original_labels[batch // VIEWS], normalizer)
            aug = quantity_cost(extra, labels, normalizer)
            gap = F.smooth_l1_loss(extra[:, 1] - extra[:, 0], labels[:, 1] - labels[:, 0], beta=.18)
            cost = primary + AUG_WEIGHT * aug + PAIR_WEIGHT * gap
            finish_step(net, cost, optimizer, scheduler)
            sums += torch.stack((primary.detach(), aug.detach(), gap.detach()))
        actual = (sums / steps).tolist()
        history.append(dict(zip(('original_loss', 'additional_loss', 'log_gap_loss'), actual, strict=True)) |
                       {'epoch': len(history) + 1})
        if len(history) % 6 == 0 or len(history) == len(plan):
            print(f'{name} epoch {len(history):02}: original {actual[0]:.4f}, extra {actual[1]:.4f}, '
                  f'log gap {actual[2]:.4f}.', flush=True)
    atomic_checkpoint(output, {'state': net.state_dict(), 'history': history, 'seed': SCREEN_SEED,
                               'arm': name, 'steps_per_epoch': steps, 'epochs': len(history)})


def run(args):
    torch.set_num_threads(5)
    if args.epochs < 2:
        raise ValueError('The matched training schedule requires at least two epochs')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run_dir = args.output
    if (run_dir / 'locked-models.json').exists():
        raise FileExistsError('Training already locked in this experiment directory')
    index = read_json(args.prepared / 'dataset.json')
    data = Development.load(args.prepared)
    split_path = run_dir / 'locked-split.json'
    split = read_json(split_path)
    manifest_path = run_dir / 'render-manifest.json'
    manifest = read_json(manifest_path)
    review_path = run_dir / 'mesh-review.json'
    review = read_json(review_path)
    if (split['dataset_fingerprint'] != data.fingerprint or manifest['split_sha256'] != sha256(split_path)
            or review['render_manifest_sha256'] != sha256(manifest_path)):
        raise ValueError('The pre-training split, rendered cache, or inspection changed')
    rejected = set(review['exclusions'])
    sources = [row for row in manifest['accepted'] if row['object_id'] not in rejected]
    if len(manifest['accepted']) - len(sources) != len(rejected):
        raise ValueError('Mesh inspection references an unknown source')
    train = np.array(split['train'])
    emitted = [row['index'] for row in sources]
    if not emitted or not set(emitted) <= set(train) or set(emitted).intersection(split['large_holdout']):
        raise ValueError('Synthetic renders must be derived from original training specimens only')
    with ZipFile(verify_archive(index)) as archive:
        weight = archive_weights(archive, index)[train]
    volume, kcal = np.asarray([index['objects'][i]['targets'] for i in train]).T
    truth = torch.as_tensor(np.column_stack((volume, weight, kcal)), dtype=torch.float32, device=device)
    teacher = np.load(args.assets / 'imagenet-crop.npy', mmap_mode='r', allow_pickle=False)
    stamp = read_json(args.assets / 'imagenet-crop.json')
    backbone_hashes = {key: sha256(path) for key, path in model_weights().items()}
    if stamp['dataset_fingerprint'] != data.fingerprint or stamp['checkpoints'] != backbone_hashes:
        raise ValueError('Existing frozen RGB encoder does not match this split or checkpoint')
    if teacher.shape != (len(data.objects), VIEWS, APPEARANCE):
        raise ValueError('Original RGB appearance feature shape changed')
    shapes = foreground_cache(data, RGB_STUDY)[data.train].reshape(-1, 28)
    appearance = teacher[data.train].reshape(-1, APPEARANCE)
    shape_tensor = torch.from_numpy(shapes[:, :GEOMETRY])
    standard = (shape_tensor.mean(0), shape_tensor.std(0, unbiased=False).clamp_min(.025))
    features = normalize_feats(appearance, shapes, standard, device)
    if [data.objects[i]['object_id'] for i in data.train] != [index['objects'][i]['object_id'] for i in train]:
        raise ValueError('The original ImageNet features do not align with the training identity order')
    parent_lookup = {key: i for i, key in enumerate(train)}
    parent = torch.tensor([parent_lookup[i] for i in emitted], device=device)
    encoder = appearance_encoder(device)
    encoded = render_features(run_dir, args.renders, sources, encoder, device)
    del encoder
    augmented = {name: normalize_feats(*parts, standard, device) for name, parts in encoded.items()}
    del encoded
    plan, steps, plan_hash = schedule(len(features), len(sources), args.epochs, device)
    state_dir = run_dir / 'checkpoints'
    state_dir.mkdir(exist_ok=True)
    atomic_checkpoint(state_dir / 'rgb-normalization.pt', {'mean': standard[0], 'std': standard[1]})
    fit_density(features, truth, plan, steps, state_dir / 'shared-kcal-per-gram.pt')
    for arm in ARMS:
        fit_quantity(arm, features, augmented.get(arm), truth, parent, plan, steps, state_dir / f'{arm}.pt')
    checkpoints = {p.name: sha256(p) for p in sorted(state_dir.glob('*.pt'))}
    atomic_json(run_dir / 'locked-models.json',
                {'seed': SCREEN_SEED, 'other_training_seeds': [], 'dataset_fingerprint': data.fingerprint,
                 'split_sha256': sha256(split_path), 'render_manifest_sha256': sha256(manifest_path),
                 'review_sha256': sha256(review_path), 'fit_source_sha256': sha256(Path(__file__)),
                 'evaluation_source_sha256': sha256(Path(__file__).with_name('metafood3d_v2_mesh_scale_evaluate.py')),
                 'backbones': backbone_hashes, 'fitted_mesh_indices': emitted, 'fitted_train_indices': train.tolist(),
                 'threshold_development_score': split['gate_development_score'], 'holdout_images_used_to_fit': 0,
                 'epochs': args.epochs, 'steps_per_epoch': steps, 'training_plan_sha256': plan_hash,
                 'main_batch': BASE_BATCH, 'extra_pairs_per_batch': EXTRA_PAIRS,
                 'render_loss_weight': AUG_WEIGHT, 'pair_loss_weight': PAIR_WEIGHT,
                 'predicted_log_bounds': [-4., 8.5], 'checkpoints': checkpoints})
    print('All four quantity checkpoints locked before large-portion inference.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--renders', type=Path, default=RENDERED)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    run(parser.parse_args())
