"""Read local RGB patches for volumetric extent, fill and energetic density."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_break25_dense as dense
from . import metafood3d_v2_break25_dino_tune as crop
from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state, seed_everything, sha256
from .dinov2_rgb import load_encoder
from .metafood3d_v2_break25 import GATE, SingleViewRegressor, objective, priors_from_train, training_batches, view_ids
from .metafood3d_v2_break25_depth_readout import INCUMBENT, candidates
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_break25_seeds import WEIGHTS, original_protocol, raw_inputs
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-patch-extent-v1')


class PatchGeometry(nn.Module):
    def __init__(self, encoder, base, rgb, views, shape, quantity_prior):
        super().__init__()
        self.encoder, self.base = encoder, base
        self.register_buffer('rgb', rgb, persistent=False)
        self.register_buffer('crop', views['crop'], persistent=False)
        self.register_buffer('texture', views['texture'], persistent=False)
        self.register_buffer('shape', shape, persistent=False)
        self.register_buffer('metric_prior', quantity_prior)
        axis = torch.linspace(-1, 1, 16)
        x, y = torch.meshgrid(axis, axis, indexing='xy')
        self.register_buffer('xy', torch.stack((x.flatten(), y.flatten()), 1))
        self.encoder.blocks[-4:].requires_grad_(True)
        self.encoder.norm.requires_grad_(True)
        self.measure = nn.Sequential(nn.Linear(768, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 1))
        self.token = nn.Sequential(nn.Linear(772, 112), nn.LayerNorm(112), nn.GELU())
        self.attention = nn.Linear(112, 6)
        self.context = nn.Sequential(nn.Linear(len(base.shape_mean), 48), nn.LayerNorm(48), nn.GELU())
        self.box = nn.Sequential(nn.Linear(6 * 112 + 48, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(.2), nn.Linear(192, 6))
        nn.init.zeros_(self.box[-1].weight)
        nn.init.zeros_(self.box[-1].bias)


    def forward(self, idx):
        pixels = self.rgb[idx].permute(0, 3, 1, 2).float().div(255)
        if self.training:
            exposure = .91 + .18 * torch.rand((len(idx), 1, 1, 1), device=idx.device)
            pixels = (pixels * exposure).clamp(0, 1)
        mask = F.avg_pool2d((pixels.amax(1, keepdim=True) > 2 / 255).float(), 14, 14).flatten(1)
        net = self.encoder
        rgb = (pixels - net.rgb_mean) / net.rgb_std
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            patches = net.patch_embed(rgb).flatten(2).transpose(1, 2)
            tokens = torch.cat((net.cls_token.expand(len(rgb), -1, -1), patches), 1)
            tokens = net.norm(net.blocks(tokens + net.position_224)).float()
        patches = tokens[:, 1:]
        surface = (patches * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(.01)
        inputs = {'full': tokens[:, 0], 'surface': surface, 'crop': self.crop[idx], 'texture': self.texture[idx]}
        cls, primary = self.base(inputs, self.shape[idx])
        depth = self.measure(patches)
        location = self.xy.unsqueeze(0).expand(len(patches), -1, -1)
        local = self.token(torch.cat((patches, location, depth, mask.unsqueeze(-1)), -1))
        attention = (self.attention(local) + mask.unsqueeze(-1).clamp_min(.001).log()).softmax(1)
        pooled = (attention.transpose(1, 2) @ local).flatten(1)
        outline = ((self.shape[idx] - self.base.shape_mean) / self.base.shape_std).clamp(-8, 8)
        output = self.box(torch.cat((pooled, self.context(outline)), 1)) + self.metric_prior
        sides = output[:, :3].sort().values
        fill, density, kcal_per_g = output[:, 3:].unbind(1)
        volume = sides.sum(1) + np.log(1.e6) + fill.clamp(-5., .4)
        weight = volume + density.clamp(-5., 1.2)
        energy = weight + kcal_per_g.clamp(-7., 3.0)
        return cls, primary, depth.squeeze(-1), sides, torch.stack((volume, energy, weight), 1).clamp(-7, 9.5)


@torch.inference_mode()
def evaluate(model, indices, count):
    model.eval()
    outputs = []
    for batch in indices.split(64):
        _, primary, _, _, geometry = model(batch)
        outputs.append(torch.cat((primary, geometry), -1).exp().cpu().numpy())
    raw = np.concatenate(outputs).reshape(count, VIEWS, 8)
    direct, factor, spatial = raw[..., (0, 1)], raw[..., (0, 4)], raw[..., 5:7]
    return {'direct': direct, 'factor': factor, 'local_geometry': spatial,
            'direct_local_mean': .5 * (direct + spatial), 'factor_local_mean': .5 * (factor + spatial)}


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(i, device=device) for i in (data.train, data.val))
    means_cache = np.column_stack((data.targets, training_mass(data)))
    targets = torch.as_tensor(means_cache, device=device)
    labels = torch.as_tensor(data.classes, device=device)
    mean = targets[train].mean(0)
    extent, extent_hash = crop.geometry(data, device)
    protocol, _ = original_protocol('dense')
    train_views = view_ids(train)
    shape, vis, widths = raw_inputs(data, False, train_views, 'dense', device, protocol)
    depth, support, depth_hash = dense.training_depth(data, device)
    log_truth = targets[train].clamp_min(.0001).log()
    fill = log_truth[:, 0] - (extent[train].sum(1) + np.log(1.e6))
    density = log_truth[:, 2] - log_truth[:, 0]
    kcal_per_g = log_truth[:, 1] - log_truth[:, 2]
    prior = torch.column_stack((extent[train], fill, density, kcal_per_g)).median(0).values
    encoder, _ = load_encoder(WEIGHTS, 7)
    base = SingleViewRegressor(widths, shape[train_views].mean(0), shape[train_views].std(0).clamp_min(.003),
                               priors_from_train(train, labels, targets, shape, len(data.labels)))
    rgb = torch.as_tensor(data.rgb_cache()[data.view_indices.ravel()], device=device)
    model = PatchGeometry(encoder, base, rgb, vis, shape, prior).to(device)
    params = [{'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': .000022},
              {'params': [p for name, p in model.named_parameters() if not name.startswith('encoder.')], 'lr': .00065}]
    optimizer = torch.optim.AdamW(params, weight_decay=.045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.000004)
    old = reference_predictions(data, 'previous_plus_mesh_delta')
    incumbent = open_ledger(INCUMBENT, data)
    frames = view_ids(dev)
    strength = .42 if args.arm == 'extent' else 0.
    out = args.output / args.arm
    out.mkdir(parents=True, exist_ok=True)
    conf = {'dataset': data.fingerprint, 'seed': 7, 'arm': args.arm, 'source_sha256': sha256(Path(__file__)),
            'train_objects': len(train), 'dev_objects': len(dev), 'test_evaluations': 0, 'images_per_prediction': 1,
            'weights_sha256': sha256(WEIGHTS), 'train_depth_sha256': depth_hash, 'train_extent_sha256': extent_hash,
            'patch_attention_heads': 6, 'extent_loss': strength, 'epochs': args.epochs,
            'reference_sha256': sha256(INCUMBENT), 'measured_geometry_inference': 0}
    signature = fingerprint(conf)
    last = out / 'last.pt'
    begin, best, history = 1, float('inf'), []
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['signature'] != signature:
            raise ValueError('Checkpoint belongs to another patch experiment.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        restore_random_state(state['rng'])
        begin, best, history = state['epoch'] + 1, state['best'], state['history']
        del state
    atomic_json(out / 'protocol.json', conf)
    for epoch in range(begin, args.epochs + 1):
        start = time.perf_counter()
        total = np.zeros(3)
        model.train()
        for ix in training_batches(train, 3, 16):
            i = ix // VIEWS
            cls, jointly, measures, width, by_geometry = model(ix)
            wanted = targets[i]
            amount = objective(cls, jointly, wanted, labels[i], mean, 1., 3)
            raw_geometry = F.smooth_l1_loss(by_geometry.exp() / mean, wanted / mean, beta=.07)
            geometry = F.smooth_l1_loss(by_geometry, wanted.clamp_min(1e-4).log(), beta=.24) + .35 * raw_geometry
            extent_fit = F.smooth_l1_loss(width, extent[i], beta=.18)
            visible = support[ix]
            pixels = F.smooth_l1_loss(measures, depth[ix], beta=.30, reduction='none')
            depth_fit = (visible * pixels).sum() / visible.sum().clamp_min(1.)
            loss = amount + .56 * geometry + .25 * depth_fit + strength * extent_fit
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 4., error_if_nonfinite=True)
            optimizer.step()
            total += np.array([amount.item(), geometry.item(), extent_fit.item()]) * len(ix)
        schedule.step()
        values = candidates(evaluate(model, frames, len(dev)), old, incumbent)
        scores = {k: metrics(data, value, data.val) for k, value in values.items()}
        recipe = min(scores, key=lambda key: scores[key]['selection_score'])
        score = scores[recipe]['selection_score']
        row = {'epoch': epoch, 'train_losses': (total / (len(train) * 3)).tolist(), 'best_recipe': recipe,
               'metrics': scores, 'seconds': time.perf_counter() - start}
        history.append(row)
        if score < best:
            best = score
            checkpoint, ledger = out / 'best.pt', out / 'best-predictions.csv'
            atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'record': row, 'protocol': conf})
            save_predictions(ledger, data, values[recipe], data.val)
            atomic_json(out / 'best.json', {**row, 'checkpoint_sha256': sha256(checkpoint), 'ledger_sha256': sha256(ledger)})
        atomic_checkpoint(last, {'signature': signature, 'model': model.state_dict(), 'epoch': epoch, 'best': best,
                                 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                 'history': history, 'rng': random_state()})
        atomic_json(out / 'history.json', history)
        print(f'{args.arm} patches e{epoch}/{args.epochs} {score:.3%}, best={best:.3%}, {recipe}', flush=True)
        if best <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=('extent', 'no-extent'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=24)
    run(parser.parse_args())
