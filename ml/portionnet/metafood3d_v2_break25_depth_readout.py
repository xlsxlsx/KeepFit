"""Continue seed 7 with a quantity readout that can use predicted patch depth."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_break25_dense as dense
from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, objective, training_batches, view_ids
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_break25_seeds import original_protocol, setup_model
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-depth-readout-v1')
PARENT = dense.OUTPUT / 'dense/best.pt'
INCUMBENT = Path('research/portionnet/metafood3d-v2-break25-review-v1/crop_and_full_average_equal.csv')
CLIP = .55


def patch_summary(predicted, valid):
    """Measure relief and axial spread only where the RGB silhouette is visible."""
    coord = torch.linspace(-1, 1, 16, device=predicted.device, dtype=predicted.dtype)
    feature = predicted.reshape(-1, 16, 16)
    count = valid.sum((1, 2)).clamp_min(.01)
    depth = (feature * valid).sum((1, 2)) / count
    centered = feature - depth[:, None, None]
    var = (centered.square() * valid).sum((1, 2)) / count
    positive = (centered.relu() * valid).sum((1, 2)) / count
    neg = ((-centered).relu() * valid).sum((1, 2)) / count
    x_slope = (centered * valid * coord).sum((1, 2)) / count
    y_slope = (centered * valid * coord[:, None]).sum((1, 2)) / count
    front = (torch.exp(-centered.clamp(-4, 4)) * valid).sum((1, 2)) / count
    return torch.stack((depth, var.clamp_min(1e-8).sqrt(), positive, neg, x_slope, y_slope, front.log()), 1)


class Readout(nn.Module):
    def __init__(self, parent, use_depth):
        super().__init__()
        self.parent = parent
        self.use_depth = use_depth
        self.context = nn.Sequential(nn.Linear(768 + 1280, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(.28))
        self.shape = nn.Sequential(nn.Linear(parent.outline.shape[1] + 7 + 5, 100), nn.LayerNorm(100), nn.GELU())
        self.delta = nn.Sequential(nn.Linear(292, 112), nn.LayerNorm(112), nn.GELU(), nn.Dropout(.2), nn.Linear(112, 4))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, index):
        cls, qty, depth = self.parent(index)
        rgb = self.parent.rgb[index]
        valid = F.avg_pool2d((rgb.amax(-1) > 2).float().unsqueeze(1), 14, 14)[:, 0]
        features = patch_summary(depth, valid) if self.use_depth else depth.new_zeros((len(index), 7))
        outline = self.parent.outline[index]
        reg = self.parent.regressor
        silhouette = ((outline - reg.shape_mean) / reg.shape_std).clamp(-8, 8)
        outside = self.shape(torch.cat((features.clamp(-8, 8), silhouette, qty), 1))
        appearance = self.context(torch.cat((self.parent.crop[index], self.parent.texture[index]), 1))
        offsets = CLIP * self.delta(torch.cat((appearance, outside), 1)).tanh()
        volume, energy, weight, density = (qty[:, :4] + offsets).unbind(1)
        quantity = torch.stack((volume, energy, weight, density, weight + density), 1)
        return cls, quantity.clamp(-7, 9.5), depth, offsets


@torch.inference_mode()
def predict(model, frames, n):
    model.eval()
    outputs = torch.cat([model(batch)[1].exp().cpu() for batch in frames.split(64)]).numpy().reshape(n, VIEWS, 5)
    return {'direct': outputs[..., :2], 'factor': outputs[..., (0, 4)],
            'energy_mean': np.stack((outputs[..., 0], (outputs[..., 1] + outputs[..., 4]) / 2), -1)}


def candidates(predictions, historical, incumbent):
    results = dict(predictions)
    for name, prediction in predictions.items():
        results[f'{name}_half_history'] = .5 * (prediction + historical)
        results[f'{name}_quarter_current'] = .25 * prediction + .75 * incumbent
        results[f'{name}_half_current'] = .5 * (prediction + incumbent)
        results[f'{name}_volume_only'] = np.stack((prediction[..., 0], incumbent[..., 1]), -1)
        results[f'{name}_energy_only'] = np.stack((incumbent[..., 0], prediction[..., 1]), -1)
    return results


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    if not torch.cuda.is_available():
        raise RuntimeError('This continuation uses CUDA.')
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    folder = args.output / args.arm
    folder.mkdir(parents=True, exist_ok=True)
    train, dev = (torch.as_tensor(x, device=device) for x in (data.train, data.val))
    frames = view_ids(dev)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    means = targets[train].mean(0)
    labels = torch.as_tensor(data.classes, device=device)
    protocol, previous = original_protocol('dense')
    digest = sha256(PARENT)
    if digest != previous['sha256']:
        raise ValueError('The original dense checkpoint has changed.')
    parent, _, (depth, support) = setup_model(data, 'dense', 7, protocol, train, labels, targets, device)
    parent.load_state_dict(torch.load(PARENT, map_location='cpu', weights_only=True)['model'])
    parent.encoder.requires_grad_(False)
    parent.encoder.blocks[-2:].requires_grad_(True)
    parent.encoder.norm.requires_grad_(True)
    model = Readout(parent, use_depth=args.arm == 'predicted-depth').to(device)
    old = reference_predictions(data, 'previous_plus_mesh_delta')
    incumbent = open_ledger(INCUMBENT, data)
    initial = predict(model, frames, len(dev))['factor']
    sanity = metrics(data, .5 * (initial + old), data.val)
    expected = previous['metrics']['factor_average']['selection_score']
    if abs(sanity['selection_score'] - expected) > 1e-7:
        raise ValueError('Epoch zero does not replay the saved depth-supervised model.')
    config = {'dataset': data.fingerprint, 'seed': 7, 'source_sha256': sha256(Path(__file__)), 'parent_sha256': digest,
              'train_objects': len(train), 'dev_objects': len(dev), 'test_evaluations': 0, 'images_per_prediction': 1,
              'patch_depth_consumed': model.use_depth, 'measured_depth_inference': 0, 'depth_loss': .25,
              'physical_loss': args.physical, 'epochs': args.epochs, 'incumbent_sha256': sha256(INCUMBENT),
              'initial_parent_half_history': sanity, 'targets': 'original volume, energy and measured training mass'}
    lock = fingerprint(config)
    params = [{'params': [p for p in parent.encoder.parameters() if p.requires_grad], 'lr': .000006},
              {'params': list(parent.regressor.parameters()) + list(parent.depth.parameters()), 'lr': .00015},
              {'params': list(model.context.parameters()) + list(model.shape.parameters()) + list(model.delta.parameters()), 'lr': .00045}]
    optimizer = torch.optim.AdamW(params, weight_decay=.035)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.000002)
    last = folder / 'last.pt'
    history = []
    best = float('inf')
    start = 1
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['signature'] != lock:
            raise ValueError('Continue using the same experiment configuration.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        restore_random_state(state['rng'])
        start, best, history = state['epoch'] + 1, state['best'], state['history']
        del state
    atomic_json(folder / 'protocol.json', config)
    print(f'{args.arm} parent replay {sanity["selection_score"]:.5%}', flush=True)
    for epoch in range(start, args.epochs + 1):
        began = time.perf_counter()
        model.train()
        total, count = 0., 0
        for index in training_batches(train, 3, 16):
            which = index // VIEWS
            category, qty, predicted, offsets = model(index)
            actual = targets[which]
            quantity = objective(category, qty, actual, labels[which], means, args.physical, 3)
            error = F.smooth_l1_loss(predicted, depth[index], beta=.3, reduction='none')
            w = support[index]
            depth_error = (error * w).sum() / w.sum().clamp_min(1.)
            # Keep the new head tied to physical mass and discourage extreme per-view shifts.
            mass_error = F.smooth_l1_loss(qty[:, 2].exp() / means[2], actual[:, 2] / means[2], beta=.07)
            loss = quantity + .25 * depth_error + .22 * mass_error + .12 * offsets.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 4., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(index)
            count += len(index)
        schedule.step()
        evaluated = candidates(predict(model, frames, len(dev)), old, incumbent)
        scores = {key: metrics(data, value, data.val) for key, value in evaluated.items()}
        choice = min(scores, key=lambda key: scores[key]['selection_score'])
        trial = scores[choice]
        score = trial['selection_score']
        row = {'epoch': epoch, 'best_recipe': choice, 'train_loss': total / count, 'metrics': scores,
               'seconds': time.perf_counter() - began}
        history.append(row)
        if score < best:
            best = score
            checkpoint = folder / 'best.pt'
            atomic_checkpoint(checkpoint, {'model': model.state_dict(), 'config': config, 'record': row})
            ledger = folder / 'best-predictions.csv'
            save_predictions(ledger, data, evaluated[choice], data.val)
            atomic_json(folder / 'best.json', {**row, 'gate_passed': best <= GATE, 'checkpoint_sha256': sha256(checkpoint),
                                               'ledger_sha256': sha256(ledger)})
        atomic_checkpoint(last, {'model': model.state_dict(), 'signature': lock, 'epoch': epoch,
                                 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                 'history': history, 'rng': random_state(), 'best': best})
        atomic_json(folder / 'history.json', history)
        print(f'{args.arm} e{epoch}/{args.epochs} {score:.3%} best={best:.3%} {choice} '
              f'V={trial["volume_mae_ml"]:.2f} E={trial["energy_mae_kcal"]:.2f}', flush=True)
        if best <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--arm', choices=('predicted-depth', 'zero-depth'), required=True)
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--physical', type=float, default=1.5)
    run(parser.parse_args())
