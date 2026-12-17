"""Match single-view quantity readouts for different frozen RGB backbones."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, model_inputs, training_batches, view_ids
from .metafood3d_v2_break25_depth_readout import INCUMBENT, candidates
from .metafood3d_v2_break25_dino_tune import geometry
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_resolution import OUTPUT as ANCHOR
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_break25_seeds import DINO_CACHE
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-encoder-compare-v1')


def checked_backbone(path, data, device):
    stamp = read_json(path.with_suffix('.json'))
    digest = sha256(path)
    if stamp['sha256'] != digest or stamp['inputs']['dataset'] != data.fingerprint or stamp['inputs'].get('test_views', 0) != 0:
        raise ValueError('Backbone cache does not match the original development scope.')
    names = ('full', 'crop', 'parts')
    with np.load(path, allow_pickle=False) as store:
        values = {k: torch.as_tensor(store[k], device=device, dtype=torch.float32) for k in names}
    if any(x.ndim != 2 or len(x) != len(data.objects) * VIEWS or not x.isfinite().all() for x in values.values()):
        raise ValueError('Invalid single-image feature array.')
    return values, digest


class Correction(nn.Module):
    def __init__(self, width, geometry_width, classes):
        super().__init__()
        self.towers = nn.ModuleDict({label: nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 96), nn.GELU(), nn.Dropout(.3))
                                     for label, w in width.items()})
        self.shape = nn.Sequential(nn.Linear(geometry_width, 80), nn.LayerNorm(80), nn.GELU())
        self.amount = nn.Sequential(nn.Linear(96 * len(width) + 80, 176), nn.LayerNorm(176), nn.GELU(), nn.Dropout(.20))
        self.cls = nn.Linear(176, classes)
        self.extent = nn.Linear(176, 3)
        self.delta = nn.Linear(176, 4)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, image, outline, raw):
        primary = [tower(image[name]) for name, tower in self.towers.items()]
        hidden = self.amount(torch.cat((*primary, self.shape(outline)), 1))
        change = .58 * self.delta(hidden).tanh()
        volume, energy, mass, density = (raw[:, :4] + change).unbind(1)
        output = torch.stack((volume, energy, mass, density, mass + density), 1).clamp(-7, 9.5)
        return output, change, self.cls(hidden), self.extent(hidden)


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(x, device=device) for x in (data.train, data.val))
    train_frames, dev_frames = view_ids(train), view_ids(dev)
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    label = torch.as_tensor(data.classes, device=device)
    scales = truth[train].mean(0)
    extent, geometry_digest = geometry(data, device)
    center = extent[train].mean(0)
    views, features_sha = checked_backbone(args.features, data, device)
    source = ANCHOR / 'anchor.npz'
    marker = read_json(source.with_suffix('.json'))
    anchor_sha = sha256(source)
    if marker['sha256'] != anchor_sha or marker['config']['dataset'] != data.fingerprint:
        raise ValueError('Training anchor feature cache changed.')
    with np.load(source, allow_pickle=False) as store:
        parents = torch.as_tensor(store['quantity'], device=device)
        shape = torch.as_tensor(np.concatenate((store['shape'], store['depth'], store['quantity']), 1), device=device)
    arrays = model_inputs({**views, 'geometry': shape}, train_frames)
    shape = arrays.pop('geometry')
    model = Correction({name: x.shape[1] for name, x in arrays.items()}, shape.shape[1], len(data.labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.06)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00005)
    old = reference_predictions(data, 'previous_plus_mesh_delta')
    incumbent = open_ledger(INCUMBENT, data)
    root = args.output / args.arm
    root.mkdir(parents=True, exist_ok=True)
    info = {'source_sha256': sha256(Path(__file__)), 'dataset': data.fingerprint, 'seed': 7, 'epochs': args.epochs,
            'features_sha256': features_sha, 'train_extent_sha256': geometry_digest, 'anchor_sha256': anchor_sha,
            'train_objects': len(train), 'dev_objects': len(dev), 'test_evaluations': 0, 'images_per_prediction': 1,
            'feature_widths': {k: x.shape[1] for k, x in arrays.items()}, 'reference_sha256': sha256(INCUMBENT)}
    atomic_json(root / 'protocol.json', info)
    top, history = float('inf'), []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, count = 0., 0
        for ix in training_batches(train, 8, 20):
            target = truth[ix // VIEWS].clamp_min(.0001)
            est, shift, categories, side = model({k: x[ix] for k, x in arrays.items()}, shape[ix], parents[ix])
            expected_logs = target.log()
            log_loss = F.smooth_l1_loss(est[:, :3], expected_logs, beta=.26)
            e_per_m = F.smooth_l1_loss(est[:, 3], expected_logs[:, 1] - expected_logs[:, 2], beta=.22)
            e_per_vol = F.smooth_l1_loss(est[:, 1] - est[:, 0], expected_logs[:, 1] - expected_logs[:, 0], beta=.25)
            codes = (0, 1, 2, 1)
            raw_target = scales[codes,]
            raw = F.smooth_l1_loss(est[:, (0, 1, 2, 4)].exp() / raw_target, target[:, codes] / raw_target, beta=.07)
            auxiliary = F.cross_entropy(categories, label[ix // VIEWS], label_smoothing=.04)
            widths = F.smooth_l1_loss(side, extent[ix // VIEWS] - center, beta=.18)
            loss = log_loss + .30 * e_per_m + .30 * e_per_vol + 1.15 * raw + .23 * auxiliary + .20 * widths + .18 * shift.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            losses += loss.item() * len(ix)
            count += len(ix)
        schedule.step()
        model.eval()
        with torch.inference_mode():
            result, _, _, _ = model({k: x[dev_frames] for k, x in arrays.items()}, shape[dev_frames], parents[dev_frames])
            p = result.exp().cpu().numpy().reshape(len(dev), VIEWS, 5)
        evaluations = candidates({'direct': p[..., :2], 'factor': p[..., (0, 4)]}, old, incumbent)
        metrics_by_recipe = {name: metrics(data, y, data.val) for name, y in evaluations.items()}
        key = min(metrics_by_recipe, key=lambda name: metrics_by_recipe[name]['selection_score'])
        score = metrics_by_recipe[key]['selection_score']
        row = {'epoch': epoch, 'train_loss': losses / count, 'best_recipe': key, 'metrics': metrics_by_recipe}
        history.append(row)
        if score < top:
            top = score
            ckpt, ledger = root / 'best.pt', root / 'best-predictions.csv'
            atomic_checkpoint(ckpt, {'model': model.state_dict(), 'record': row, 'protocol': info})
            save_predictions(ledger, data, evaluations[key], data.val)
            atomic_json(root / 'best.json', {**row, 'ledger_sha256': sha256(ledger), 'checkpoint_sha256': sha256(ckpt)})
        atomic_json(root / 'history.json', history)
        if epoch == 1 or epoch % 5 == 0 or score <= GATE:
            print(f'{args.arm} e{epoch}/{args.epochs} {score:.3%} best={top:.3%} {key}', flush=True)
        if top <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=DINO_CACHE)
    parser.add_argument('--arm', required=True, choices=('dino-base', 'dino-large', 'clip'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=55)
    run(parser.parse_args())
