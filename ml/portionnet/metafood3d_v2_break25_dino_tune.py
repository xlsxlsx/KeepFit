"""Adapt DINOv2 to food quantity with measured training-only geometry supervision."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json
from .common import restore_random_state, seed_everything, sha256
from .dinov2_rgb import MODEL_DIR, META_NAME, load_encoder
from .metafood3d_v2_break25 import GATE, OUTPUT as DINO_CACHE, PROFILES, SingleViewRegressor
from .metafood3d_v2_break25 import model_inputs, priors_from_train, training_batches, view_ids
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-dino-tune-v1')


class GeometryDino(nn.Module):
    def __init__(self, encoder, regressor, images, full, texture, shape, trainable, extent_mean):
        super().__init__()
        self.network, self.regressor = encoder, regressor
        for key, value in (('images', images), ('full', full), ('texture', texture), ('shape', shape)):
            self.register_buffer(key, value, persistent=False)
        self.register_buffer('mean_extent', extent_mean)
        self.extent = nn.Sequential(nn.Linear(1536 + shape.shape[-1], 192), nn.LayerNorm(192), nn.GELU(),
                                    nn.Dropout(.18), nn.Linear(192, 5))
        self.blend = nn.Sequential(nn.Linear(768 + shape.shape[-1], 80), nn.GELU(), nn.Linear(80, 2))
        nn.init.zeros_(self.blend[-1].weight)
        nn.init.zeros_(self.blend[-1].bias)
        self.network.blocks[-trainable:].requires_grad_(True)
        self.network.norm.requires_grad_(True)

    def forward(self, idx):
        pixel = self.images[idx].permute(0, 3, 1, 2).float() / 255
        if self.training:
            random = torch.rand((len(idx), 2, 1, 1), device=idx.device)
            pixel = torch.where(random[:, :1] > .5, pixel.flip(-1), pixel)
            pixel = (pixel * (.88 + .24 * random[:, 1:])).clamp(0, 1)
        network = self.network
        rgb = (pixel - network.rgb_mean) / network.rgb_std
        with torch.autocast(device_type=rgb.device.type, dtype=torch.bfloat16):
            tok = network.patch_embed(rgb).flatten(2).transpose(1, 2)
            tok = torch.cat((network.cls_token.expand(len(rgb), -1, -1), tok), 1)
            features = network.norm(network.blocks(tok + network.position_224)).float()
        cls = features[:, 0]
        mask = F.avg_pool2d((pixel.amax(1, keepdim=True) > 2 / 255).float(), 14, 14).flatten(1)
        parts = (features[:, 1:] * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(.01)
        shape = self.shape[idx]
        classes, amount = self.regressor({'crop': cls, 'parts': parts, 'full': self.full[idx],
                                          'texture': self.texture[idx]}, shape)
        shape_norm = ((shape - self.regressor.shape_mean) / self.regressor.shape_std).clamp(-8, 8)
        physical = self.extent(torch.cat((cls, parts, shape_norm), -1))
        sizelogs = physical[:, :3] + self.mean_extent
        box = sizelogs.sum(1) + np.log(1e6)
        fill = F.logsigmoid(physical[:, 3] - .8)
        volume = box + fill
        mass = volume + .8 * physical[:, 4].tanh()
        blend = (self.blend(torch.cat((cls, shape_norm), -1)) - 1.5).sigmoid()
        # Use metric geometry through a separate prediction, without forcing every image through the same path.
        fused_v = torch.lerp(amount[:, 0], volume, blend[:, 0])
        fused_e = torch.lerp(amount[:, 4], mass + amount[:, 3], blend[:, 1])
        return classes, torch.cat((amount, torch.stack((fused_v, fused_e), 1)), 1).clamp(-7, 9.5), sizelogs, volume, mass


def geometry(data, device):
    file = data.root / 'geometry.npz'
    digest = sha256(file)
    if digest != read_json(data.root / 'dataset.json')['cache_sha256'][file.name]:
        raise ValueError('The original training geometry cache changed.')
    with np.load(file, allow_pickle=False) as arrays:
        extent = np.sort(arrays['extents'][data.view_indices[data.train, 0] // VIEWS], 1)
    target = np.zeros((len(data.objects), 3), dtype=np.float32)
    target[data.train] = np.log(extent)
    return torch.as_tensor(target, device=device), digest


@torch.inference_mode()
def evaluate(model, view, n):
    model.eval()
    value = torch.cat([model(ix)[1].exp().cpu() for ix in view.split(64)]).numpy().reshape(n, VIEWS, 7)
    return {'direct': value[..., :2], 'factor': value[..., (0, 4)], 'size_fusion': value[..., 5:7],
            'mean': .5 * (value[..., :2] + value[..., 5:7])}


def objective(classes, amounts, extent, geom_v, geom_w, y, labels, size, means, geometry_weight, sample_views):
    log = y.clamp_min(.0001).log()
    quantity_targets = log[:, (0, 1, 2, 1, 1, 0, 1)].clone()
    quantity_targets[:, 3] -= log[:, 2]
    relative = F.smooth_l1_loss(amounts, quantity_targets, beta=.25, reduction='none')
    relative = (relative * amounts.new_tensor([1, 1, .55, .6, .8, .8, .8])).mean()
    codes = (0, 1, 0, 1)
    raw = F.smooth_l1_loss(amounts[:, (0, 1, 5, 6)].exp() / means[codes,], y[:, codes] / means[codes,], beta=.08)
    measured = F.smooth_l1_loss(extent, size, beta=.16)
    measured += .35 * F.smooth_l1_loss(torch.stack((geom_v, geom_w), 1), log[:, (0, 2)], beta=.30)
    joined = amounts[:, (0, 1, 5, 6)].reshape(-1, sample_views, 4)
    view = (joined - joined.mean(1, keepdim=True)).square().mean()
    return relative + .9 * raw + geometry_weight * measured + .22 * F.cross_entropy(classes, labels) + .12 * view


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('DINOv2 fine-tuning requires CUDA.')
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train = torch.as_tensor(data.train, device=device)
    dev = torch.as_tensor(data.val, device=device)
    train_frame, dev_frame = view_ids(train), view_ids(dev)
    out = args.output / f'{args.arm}-seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    averages = targets[train].mean(0)
    labels = torch.as_tensor(data.classes, device=device)
    placement, geometry_hash = geometry(data, device)
    outline = foreground_cache(data, OLD)
    profiles = np.load(PROFILES, allow_pickle=False)
    moge_digest = None
    if args.moge:
        values = np.load(args.moge, allow_pickle=False)
        stamp = read_json(args.moge.with_name('feature-summary.json'))
        moge_digest = sha256(args.moge)
        if (stamp['dataset'] != data.fingerprint or stamp['features_sha256'] != moge_digest
                or len(values) != len(data.objects) * VIEWS or not np.isfinite(values).all()):
            raise ValueError('MoGe measurement cache is incomplete or uses another split.')
        profiles = np.concatenate((profiles, values.reshape(len(data.objects), VIEWS, -1)), 2)
    shape = torch.as_tensor(np.concatenate((outline, profiles), 2), device=device).flatten(0, 1)
    info = read_json(args.features.with_suffix('.json'))
    if info['inputs']['dataset'] != data.fingerprint or info['sha256'] != sha256(args.features):
        raise ValueError('DINO features use another dataset or checksum.')
    with np.load(args.features, allow_pickle=False) as values:
        full = torch.as_tensor(values['full'], device=device)
    texture = torch.as_tensor(np.load(ASSETS / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    normalized = model_inputs({'full': full, 'texture': texture}, train_frame)
    encoder, origin = load_encoder(args.weights, args.seed)
    regressor = SingleViewRegressor({'crop': 768, 'parts': 768, 'full': 768, 'texture': texture.shape[1]},
                                    shape[train_frame].mean(0), shape[train_frame].std(0).clamp_min(.003),
                                    priors_from_train(train, labels, targets, shape, len(data.labels)))
    crops = torch.as_tensor(np.load(ASSETS / 'native-crops.npy', mmap_mode='c', allow_pickle=False), device=device)
    model = GeometryDino(encoder, regressor, crops, normalized['full'], normalized['texture'], shape,
                         args.blocks, placement[train].mean(0)).to(device)
    params = [{'params': [p for n, p in model.named_parameters() if not n.startswith('network.') and p.requires_grad], 'lr': .0008},
              {'params': [p for p in model.network.parameters() if p.requires_grad], 'lr': .000022}]
    old = reference_predictions(data, 'previous_reference')
    incumbent = reference_predictions(data, 'previous_plus_mesh_delta')
    config = {'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)), 'seed': args.seed,
              'encoder_weights_sha256': sha256(args.weights), 'encoder_origin': origin, 'features_sha256': info['sha256'],
              'geometry_sha256': geometry_hash, 'moge_features_sha256': moge_digest, 'train_objects': len(train),
              'development_objects': len(dev), 'test_evaluations': 0, 'inference_images': 1, 'threshold': GATE,
              'geometry_weight': args.geometry_weight, 'epochs': args.epochs, 'trainable_dino_blocks': args.blocks,
              'views_per_training_group': args.views, 'incumbent': metrics(data, incumbent, data.val)}
    signature = fingerprint(config)
    opt = torch.optim.AdamW(params, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.000004)
    last = out / 'last.pt'
    start, best, history = 1, float('inf'), []
    if last.exists():
        saved = torch.load(last, weights_only=True, map_location='cpu')
        if signature != saved['signature']:
            raise ValueError('Resume needs the same configuration.')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        restore_random_state(saved['rng'])
        start, best, history = saved['epoch'] + 1, saved['best'], saved['history']
        del saved
    atomic_json(out / 'protocol.json', config)
    for epoch in range(start, args.epochs + 1):
        began = time.perf_counter()
        model.train()
        count, total = 0, 0.
        for ix in training_batches(train, args.views, 16):
            obj = ix // VIEWS
            loss = objective(*model(ix), targets[obj], labels[obj], placement[obj], averages, args.geometry_weight, args.views)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 3., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(ix)
            count += len(ix)
        schedule.step()
        candidate = evaluate(model, dev_frame, len(dev))
        for name, values in tuple(candidate.items()):
            candidate[f'{name}_with_old_energy'] = np.stack((values[..., 0], old[..., 1]), -1)
            candidate[f'{name}_with_old_volume'] = np.stack((old[..., 0], values[..., 1]), -1)
            candidate[f'{name}_avg'] = .5 * (values + incumbent)
        scores = {name: metrics(data, value, data.val) for name, value in candidate.items()}
        choice = min(scores, key=lambda k: scores[k]['selection_score'])
        m = scores[choice]
        score = m['selection_score']
        history.append({'epoch': epoch, 'seconds': time.perf_counter() - began, 'train_loss': total / count,
                        'choice': choice, 'metrics': scores})
        weights = {'model': model.state_dict(), 'signature': signature, 'epoch': epoch}
        if score < best:
            best = score
            atomic_checkpoint(out / 'best.pt', {**weights, 'protocol': config, 'record': history[-1]})
            save_predictions(out / 'best-predictions.csv', data, candidate[choice], data.val)
            atomic_json(out / 'best.json', {**history[-1], 'gate_passed': best <= GATE,
                                            'sha256': sha256(out / 'best.pt')})
        atomic_checkpoint(last, {**weights, 'optimizer': opt.state_dict(), 'schedule': schedule.state_dict(),
                                 'history': history, 'rng': random_state(), 'best': best})
        atomic_json(out / 'history.json', history)
        print(f'DINOv2 {args.arm} e{epoch}/{args.epochs} {score:.3%} best={best:.3%} '
              f'V={m["volume_mae_ml"]:.2f} E={m["energy_mae_kcal"]:.2f} {choice}', flush=True)
        if best <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--weights', type=Path, default=MODEL_DIR / META_NAME)
    parser.add_argument('--features', type=Path, default=DINO_CACHE / 'dinov2-features.npz')
    parser.add_argument('--moge', type=Path)
    parser.add_argument('--arm', default='geometry')
    parser.add_argument('--epochs', type=int, default=36)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--blocks', type=int, choices=range(1, 13), default=4)
    parser.add_argument('--views', type=int, choices=range(2, 5), default=3)
    parser.add_argument('--geometry-weight', type=float, default=.35)
    run(parser.parse_args())
