"""Train new single-RGB regressors on MetaFood3D v2, with a matched DINOv2 control."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json
from .common import restore_random_state, seed_everything, sha256
from .dinov2_rgb import MODEL_DIR, META_NAME, load_encoder
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-neural-v1')
PROFILES = Path('.cache/metafood3d-v2-profile-volume-v1/profiles.npy')
EXPERT_CACHE = Path('.cache/metafood3d-v2-volume-fusion-v1/original-experts.npz')
GATE = .25
WIDTHS = {'crop': 768, 'full': 768, 'parts': 768}


@torch.inference_mode()
def dino_features(data, weights, output, device):
    stamp_path = output / 'dinov2-features.json'
    result_path = output / 'dinov2-features.npz'
    inputs = {'source': sha256(Path(__file__).with_name('dinov2_rgb.py')), 'weights': sha256(weights),
              'dataset': data.fingerprint, 'crops': sha256(ASSETS / 'native-crops.npy'),
              'recipe': 'B14 crop and full CLS with crop foreground final patch mean, v1'}
    if stamp_path.exists() and result_path.exists():
        stamp = read_json(stamp_path)
        if stamp['inputs'] == inputs and stamp['sha256'] == sha256(result_path):
            with np.load(result_path, allow_pickle=False) as archive:
                return {name: archive[name] for name in WIDTHS}
    encoder, origin = load_encoder(weights, 7)
    encoder.to(device).eval()
    crops = np.load(ASSETS / 'native-crops.npy', mmap_mode='r', allow_pickle=False)
    fulls = data.rgb_cache()
    indices = data.view_indices.ravel()
    values = {name: np.empty((len(indices), n), dtype=np.float32) for name, n in WIDTHS.items()}
    for kind, images in (('crop', crops), ('full', fulls)):
        for start in range(0, len(indices), 64):
            stop = min(start + 64, len(indices))
            frame = images[start:stop] if kind == 'crop' else images[indices[start:stop]]
            pixel = torch.as_tensor(np.array(frame, copy=True), device=device).permute(0, 3, 1, 2)
            rgb = (pixel.float() / 255 - encoder.rgb_mean) / encoder.rgb_std
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                patch = encoder.patch_embed(rgb).flatten(2).transpose(1, 2)
                token = torch.cat((encoder.cls_token.expand(len(rgb), -1, -1), patch), 1)
                token = encoder.norm(encoder.blocks(token + encoder.position_224)).float()
            values[kind][start:stop] = token[:, 0].cpu().numpy()
            if kind == 'crop':
                mask = F.avg_pool2d((pixel.amax(1, keepdim=True) > 2).float(), 14, 14).flatten(1)
                pooled = (token[:, 1:] * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(.01)
                values['parts'][start:stop] = pooled.cpu().numpy()
            if stop % 2048 == 0 or stop == len(indices):
                print(f'DINOv2 {kind}: {stop}/{len(indices)} RGB views', flush=True)
    temporary = result_path.with_suffix('.tmp.npz')
    np.savez(temporary, **values)
    temporary.replace(result_path)
    atomic_json(stamp_path, {'inputs': inputs, 'sha256': sha256(result_path), 'format': origin})
    return values


def view_ids(objects):
    return (objects[:, None] * VIEWS + torch.arange(VIEWS, device=objects.device)).flatten()


def training_batches(objects, sample_views, batch_objects):
    for batch in objects[torch.randperm(len(objects), device=objects.device)].split(batch_objects):
        choices = torch.rand((len(batch), VIEWS), device=batch.device).argsort(1)[:, :sample_views]
        yield (batch[:, None] * VIEWS + choices).flatten()


def load_inputs(data, dino, device):
    with np.load(EXPERT_CACHE, allow_pickle=False) as archive:
        texture = archive['texture'].reshape(len(data.objects) * VIEWS, -1)
        scale = archive['scale'].reshape(len(data.objects) * VIEWS, -1)
        reference = np.stack((archive['volume'][data.val].mean(-1), archive['energy'][data.val]), -1)
    outline = foreground_cache(data, OLD).reshape(len(texture), -1)
    profiles = np.load(PROFILES, allow_pickle=False).reshape(len(texture), -1)
    visual = {'texture': texture[:, :1280], 'scale': scale[:, :1280], 'image': texture[:, 1280:]}
    visual.update({f'dino_{name}': value for name, value in dino.items()})
    return ({k: torch.as_tensor(v, device=device) for k, v in visual.items()},
            torch.as_tensor(np.concatenate((outline, profiles), 1), device=device), reference)


class SingleViewRegressor(nn.Module):
    def __init__(self, widths, shape_mean, shape_std, priors):
        super().__init__()
        self.register_buffer('shape_mean', shape_mean)
        self.register_buffer('shape_std', shape_std)
        self.register_buffer('priors', priors)
        self.towers = nn.ModuleDict({name: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 112),
                                                         nn.LayerNorm(112), nn.GELU(), nn.Dropout(.18))
                                     for name, width in widths.items()})
        self.shape = nn.Sequential(nn.Linear(len(shape_mean), 80), nn.LayerNorm(80), nn.GELU())
        self.semantic = nn.Sequential(nn.Linear(112 * len(widths), 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.22))
        self.category = nn.Linear(256, len(priors))
        self.density = nn.Linear(256, 1)
        self.quantity = nn.Sequential(nn.Linear(336, 208), nn.LayerNorm(208), nn.GELU(), nn.Dropout(.15), nn.Linear(208, 3))
        nn.init.zeros_(self.density.weight)
        nn.init.zeros_(self.density.bias)
        nn.init.zeros_(self.quantity[-1].weight)
        nn.init.zeros_(self.quantity[-1].bias)

    def forward(self, features, shape):
        visual = self.semantic(torch.cat([tower(features[name]) for name, tower in self.towers.items()], 1))
        logits = self.category(visual)
        volume, energy, mass, density = (logits.softmax(-1) @ self.priors).unbind(1)
        geometry = self.shape(((shape - self.shape_mean) / self.shape_std).clamp(-8, 8))
        offset = self.quantity(torch.cat((visual, geometry), 1))
        area = 1.5 * shape[:, 0]
        density = density + self.density(visual).squeeze(1)
        volume = volume + offset[:, 0] + area
        energy = energy + offset[:, 1] + area
        mass = mass + offset[:, 2] + area
        return logits, torch.stack((volume, energy, mass, density, mass + density), 1).clamp(-7, 9.5)


def model_inputs(visual, train_frames):
    return {name: ((x - x[train_frames].mean(0)) / x[train_frames].std(0).clamp_min(1e-5)).clamp(-10, 10)
            for name, x in visual.items()}


def priors_from_train(train, labels, target, shape, num_classes):
    log = target[train].clamp_min(1e-5).log()
    scale = 1.5 * shape[view_ids(train), 0].reshape(len(train), VIEWS).mean(1, keepdim=True)
    components = torch.cat((log - scale, log[:, 1:2] - log[:, 2:3]), 1)
    membership = F.one_hot(labels[train], num_classes).float()
    return (membership.T @ components + components.median(0).values) / (membership.sum(0, keepdim=True).T + 1)


def objective(logits, log, target, labels, means, physical, sample_views):
    log_target = target.clamp_min(1e-5).log()
    expected = torch.cat((log_target, log_target[:, 1:2] - log_target[:, 2:3], log_target[:, 1:2]), 1)
    log_loss = F.smooth_l1_loss(log, expected, beta=.30, reduction='none').mean(0)
    quantities = log[:, (0, 1, 4)].exp()
    error = (quantities - target[:, (0, 1, 1)]) / means[(0, 1, 1),]
    metric_loss = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.07)
    paired = log[:, :3].reshape(-1, sample_views, 3)
    consistency = (paired - paired.mean(1, keepdim=True)).square().mean()
    weight = log.new_tensor([1., 1., .55, .85, .8])
    category = F.cross_entropy(logits, labels, label_smoothing=.04)
    return (log_loss * weight).mean() + physical * metric_loss + .23 * category + .08 * consistency


@torch.inference_mode()
def predict(model, visual, shape, frames, num_objects):
    model.eval()
    logits = []
    for ids in frames.split(256):
        _, parts = model({k: x[ids] for k, x in visual.items()}, shape[ids])
        logits.append(parts.exp().cpu().numpy())
    quantity = np.concatenate(logits).reshape(num_objects, VIEWS, 5)
    return {'direct': quantity[..., :2], 'factor': quantity[..., (0, 4)],
            'energy_mean': np.stack((quantity[..., 0], .5 * (quantity[..., 1] + quantity[..., 4])), -1)}


def benchmark(data, predictions, reference):
    entries = dict(predictions)
    for name, values in predictions.items():
        entries[f'{name}_energy_with_reference_volume'] = np.stack((reference[..., 0], values[..., 1]), -1)
    entries['new_volume_with_reference_energy'] = np.stack((predictions['direct'][..., 0], reference[..., 1]), -1)
    return {name: metrics(data, value, data.val) for name, value in entries.items()}, entries


def run(args):
    torch.set_num_threads(4)
    seed_everything(args.seed)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(args.prepared)
    folder = args.output / f'{args.arm}-seed{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    extras = {} if args.arm == 'imagenet' else dino_features(data, args.weights, args.output, device)
    visual, shape, reference = load_inputs(data, extras, device)
    train = torch.as_tensor(data.train, device=device)
    frames = view_ids(torch.as_tensor(data.val, device=device))
    active_train = view_ids(train)
    visual = model_inputs(visual, active_train)
    labels = torch.as_tensor(data.classes, device=device)
    target = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    means = target[train].mean(0)
    model = SingleViewRegressor({k: x.shape[1] for k, x in visual.items()}, shape[active_train].mean(0),
                                shape[active_train].std(0).clamp_min(.001),
                                priors_from_train(train, labels, target, shape, len(data.labels))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.000045)
    config = {'dataset': data.fingerprint, 'seed': args.seed, 'arm': args.arm, 'epochs': args.epochs,
              'physical_loss': args.physical, 'sample_views': args.sample_views, 'views_per_prediction': 1,
              'training_objects': len(data.train), 'development_objects': len(data.val), 'test_evaluations': 0,
              'source_sha256': sha256(Path(__file__)), 'expert_cache_sha256': sha256(EXPERT_CACHE),
              'profiles_sha256': sha256(PROFILES), 'dino_weights_sha256': sha256(args.weights) if extras else None,
              'target_train_mean': means.cpu().tolist(), 'reference': metrics(data, reference, data.val), 'gate': GATE}
    signature = fingerprint(config)
    last = folder / 'last.pt'
    best = folder / 'best.pt'
    start, best_score, history = 1, float('inf'), []
    if last.exists():
        state = torch.load(last, weights_only=True, map_location='cpu')
        if state['signature'] != signature:
            raise ValueError('Use a new output folder when changing a run configuration.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        restore_random_state(state['rng'])
        start, best_score, history = state['epoch'] + 1, state['best_score'], state['history']
    atomic_json(folder / 'protocol.json', config)
    for epoch in range(start, args.epochs + 1):
        began = time.perf_counter()
        torch.manual_seed(args.seed * 100_003 + epoch)
        model.train()
        total, count = 0., 0
        for ids in training_batches(train, args.sample_views, 24):
            object_ids = ids // VIEWS
            logits, prediction = model({k: x[ids] for k, x in visual.items()}, shape[ids])
            loss = objective(logits, prediction, target[object_ids], labels[object_ids], means,
                             args.physical, args.sample_views)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
            count += len(ids)
        schedule.step()
        result, predicted = benchmark(data, predict(model, visual, shape, frames, len(data.val)), reference)
        chosen = min(result, key=lambda key: result[key]['selection_score'])
        score = result[chosen]['selection_score']
        history.append({'epoch': epoch, 'train_loss': total / count, 'metrics': result, 'recipe': chosen,
                        'seconds': time.perf_counter() - began})
        if score < best_score:
            best_score = score
            atomic_checkpoint(best, {'model': model.state_dict(), 'record': history[-1], 'protocol': config})
            for name in ('direct', 'energy_mean', 'factor', chosen):
                save_predictions(folder / f'predictions-{name}.csv', data, predicted[name], data.val)
            atomic_json(folder / 'best.json', {**history[-1], 'gate_passed': best_score <= GATE,
                                               'checkpoint_sha256': sha256(best)})
        atomic_checkpoint(last, {'signature': signature, 'epoch': epoch, 'model': model.state_dict(),
                                 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                 'rng': random_state(), 'history': history, 'best_score': best_score})
        atomic_json(folder / 'history.json', history)
        selected = result[chosen]
        print(f'{args.arm} seed {args.seed} epoch {epoch}/{args.epochs}: {score:.3%} '
              f'V={selected["volume_mae_ml"]:.2f} E={selected["energy_mae_kcal"]:.2f} '
              f'best={best_score:.3%} {chosen}', flush=True)
        if best_score <= GATE:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--weights', type=Path, default=MODEL_DIR / META_NAME)
    parser.add_argument('--arm', choices=('imagenet', 'dinov2'), required=True)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--physical', type=float, default=.75)
    parser.add_argument('--sample-views', type=int, default=8, choices=range(2, VIEWS + 1))
    run(parser.parse_args())


if __name__ == '__main__':
    main()
