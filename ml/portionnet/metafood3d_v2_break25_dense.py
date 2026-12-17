"""Learn full-frame DINOv2 depth supervision on train renders, with RGB-only evaluation."""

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
from .metafood3d_v2_break25 import model_inputs, objective, priors_from_train, training_batches, view_ids
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under25 import SCRATCH
from .metafood3d_v2_under25_depth import depth_cache
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-dense-v1')


class FullFrameDepthModel(nn.Module):
    def __init__(self, encoder, regressor, rgb, crop, texture, outline, trainable):
        super().__init__()
        self.encoder, self.regressor = encoder, regressor
        for name, value in (('rgb', rgb), ('crop', crop), ('texture', texture), ('outline', outline)):
            self.register_buffer(name, value, persistent=False)
        self.encoder.blocks[-trainable:].requires_grad_(True)
        self.encoder.norm.requires_grad_(True)
        self.depth = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, index):
        image = self.rgb[index].permute(0, 3, 1, 2).float() / 255
        px_mask = image.amax(1, keepdim=True) > 2 / 255
        if self.training:
            light = .92 + .16 * torch.rand((len(index), 1, 1, 1), device=index.device)
            image = (image * light).clamp(0, 1)
        net = self.encoder
        pixels = (image - net.rgb_mean) / net.rgb_std
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            x = net.patch_embed(pixels).flatten(2).transpose(1, 2)
            x = torch.cat((net.cls_token.expand(len(x), -1, -1), x), 1)
            x = net.norm(net.blocks(x + net.position_224)).float()
        tokens = x[:, 1:]
        mask = F.avg_pool2d(px_mask.float(), 14, 14).flatten(1)
        surface = (tokens * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True).clamp_min(.01)
        geometry = self.depth(tokens).squeeze(-1)
        features = {'full': x[:, 0], 'surface': surface, 'crop': self.crop[index], 'texture': self.texture[index]}
        labels, quantity = self.regressor(features, self.outline[index])
        return labels, quantity, geometry


def training_depth(data, device):
    depth, support, path = depth_cache(data, SCRATCH, workers=8)
    mask = torch.as_tensor(support, device=device, dtype=torch.float32).unsqueeze(1) / 255
    normalized = torch.as_tensor(depth, device=device, dtype=torch.float32).unsqueeze(1)
    weight = F.adaptive_avg_pool2d(mask, (16, 16))
    depth = F.adaptive_avg_pool2d(normalized * mask, (16, 16)) / weight.clamp_min(.001)
    # Keep the original depth convention for coarse range and the within-image relief information.
    labels = depth.flatten(1)
    weight = weight.flatten(1)
    valid = weight >= .55
    scale = labels[valid].std().clamp_min(.001)
    center = labels[valid].mean()
    expanded = torch.zeros((len(data.objects) * VIEWS, 256), device=device)
    support = torch.zeros_like(expanded)
    frames = view_ids(torch.as_tensor(data.train, device=device))
    expanded[frames] = ((labels - center) / scale).clamp(-6, 6)
    support[frames] = valid.float() * weight
    return expanded, support, sha256(path)


@torch.inference_mode()
def evaluate(model, frames, n):
    model.eval()
    quantities = torch.cat([model(ix)[1].exp().cpu() for ix in frames.split(64)]).numpy().reshape(n, VIEWS, 5)
    return {'direct': quantities[..., :2], 'factor': quantities[..., (0, 4)],
            'half_energy': np.stack((quantities[..., 0], .5 * (quantities[..., 1] + quantities[..., 4])), -1)}


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('This trial uses CUDA.')
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(split, device=device) for split in (data.train, data.val))
    train_frames = view_ids(train)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    means = targets[train].mean(0)
    labels = torch.as_tensor(data.classes, device=device)
    old = reference_predictions(data, 'previous_reference')
    best_reference = reference_predictions(data, 'previous_plus_mesh_delta')
    dino_cache = DINO_CACHE / 'dinov2-features.npz'
    stamp = read_json(dino_cache.with_suffix('.json'))
    if stamp['inputs']['dataset'] != data.fingerprint or stamp['sha256'] != sha256(dino_cache):
        raise ValueError('The frozen DINOv2 input cache changed.')
    with np.load(dino_cache, allow_pickle=False) as f:
        crop = torch.as_tensor(f['crop'], device=device)
    texture = torch.as_tensor(np.load(ASSETS / 'spatial-texture.npy', allow_pickle=False), device=device).flatten(0, 1)
    visual = model_inputs({'crop': crop, 'texture': texture}, train_frames)
    shape = torch.as_tensor(np.concatenate((foreground_cache(data, OLD), np.load(PROFILES, allow_pickle=False)), -1),
                            device=device).flatten(0, 1)
    rgb = torch.as_tensor(data.rgb_cache()[data.view_indices.ravel()], device=device)
    depth, support, depth_digest = training_depth(data, device)
    encoder, _ = load_encoder(args.weights, args.seed)
    regress = SingleViewRegressor({'full': 768, 'surface': 768, 'crop': 768, 'texture': texture.shape[1]},
                                   shape[train_frames].mean(0), shape[train_frames].std(0).clamp_min(.003),
                                   priors_from_train(train, labels, targets, shape, len(data.labels)))
    model = FullFrameDepthModel(encoder, regress, rgb, visual['crop'], visual['texture'], shape, args.blocks).to(device)
    out = args.output / args.arm
    out.mkdir(parents=True, exist_ok=True)
    config = {'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)), 'train_depth_sha256': depth_digest,
              'weights_sha256': sha256(args.weights), 'rgb_features_sha256': stamp['sha256'], 'seed': args.seed,
              'epochs': args.epochs, 'blocks': args.blocks, 'depth_coefficient': args.depth, 'train_objects': len(train),
              'dev_objects': len(dev), 'test_evaluations': 0, 'per_prediction': {'RGB': 1, 'depth': 0}, 'target': GATE}
    signature = fingerprint(config)
    params = [{'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': .000024},
              {'params': list(model.regressor.parameters()) + list(model.depth.parameters()), 'lr': .0007}]
    opt = torch.optim.AdamW(params, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.000004)
    history = []
    best = float('inf')
    start = 1
    last = out / 'last.pt'
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise ValueError('Requested run no longer matches the last checkpoint.')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        schedule.load_state_dict(state['scheduler'])
        restore_random_state(state['rng'])
        start, best, history = state['epoch'] + 1, state['best'], state['history']
        del state
    atomic_json(out / 'protocol.json', config)
    print(f'{args.arm}: full-frame RGB plus train-only dense loss {args.depth}.', flush=True)
    for epoch in range(start, args.epochs + 1):
        began = time.perf_counter()
        model.train()
        accum = np.zeros(2)
        for ix in training_batches(train, 3, 16):
            obj = ix // VIEWS
            classes, values, shape_prediction = model(ix)
            numeric = objective(classes, values, targets[obj], labels[obj], means, 1., 3)
            weight = support[ix]
            depth_loss = F.smooth_l1_loss(shape_prediction, depth[ix], beta=.3, reduction='none')
            dense = (depth_loss * weight).sum() / weight.sum().clamp_min(1.)
            loss = numeric + args.depth * dense
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 4., error_if_nonfinite=True)
            opt.step()
            accum += np.array([numeric.item(), dense.item()]) * len(ix)
        schedule.step()
        cand = evaluate(model, view_ids(dev), len(dev))
        for name, value in tuple(cand.items()):
            cand[f'{name}_average'] = .5 * (value + best_reference)
            cand[f'{name}_with_old_energy'] = np.stack((value[..., 0], old[..., 1]), -1)
            cand[f'{name}_with_old_volume'] = np.stack((old[..., 0], value[..., 1]), -1)
        scores = {name: metrics(data, value, data.val) for name, value in cand.items()}
        key = min(scores, key=lambda name: scores[name]['selection_score'])
        score = scores[key]['selection_score']
        row = {'epoch': epoch, 'choice': key, 'metrics': scores, 'train_loss': (accum / (len(train) * 3)).tolist(),
               'seconds': time.perf_counter() - began}
        history.append(row)
        checkpoint = {'epoch': epoch, 'signature': signature, 'model': model.state_dict()}
        if score < best:
            best = score
            atomic_checkpoint(out / 'best.pt', {**checkpoint, 'record': row, 'protocol': config})
            save_predictions(out / 'best-predictions.csv', data, cand[key], data.val)
            atomic_json(out / 'best.json', {**row, 'gate_passed': score <= GATE, 'sha256': sha256(out / 'best.pt')})
        atomic_checkpoint(last, {**checkpoint, 'best': best, 'history': history, 'opt': opt.state_dict(),
                                 'scheduler': schedule.state_dict(), 'rng': random_state()})
        atomic_json(out / 'history.json', history)
        print(f'{args.arm} e{epoch}/{args.epochs} {score:.3%} best={best:.3%}, '
              f'V={scores[key]["volume_mae_ml"]:.2f} E={scores[key]["energy_mae_kcal"]:.2f}', flush=True)
        if best <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--weights', type=Path, default=MODEL_DIR / META_NAME)
    parser.add_argument('--arm', default='dense')
    parser.add_argument('--depth', type=float, default=.30)
    parser.add_argument('--blocks', type=int, choices=range(1, 13), default=4)
    parser.add_argument('--epochs', type=int, default=28)
    parser.add_argument('--seed', type=int, default=7)
    run(parser.parse_args())
