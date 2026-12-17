"""Train single-RGB quantity distributions using training-only ordinal thresholds."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_break25_dense as dense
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


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-ordinal-v1')
THRESHOLDS = (.025, .05, .10, .16, .23, .30, .40, .50, .60, .70, .77, .84, .90, .95, .98)


class OrdinalHead(nn.Module):
    def __init__(self, widths, center, scale, prior, thresholds):
        super().__init__()
        self.amount = SingleViewRegressor(widths, center, scale, prior)
        self.register_buffer('cuts', thresholds)
        self.register_buffer('spacing', (thresholds[:, 1:] - thresholds[:, :-1]).clamp_min(.02))
        self.features = nn.Sequential(nn.Linear(768 * 2, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(.18))
        self.geometry = nn.Sequential(nn.Linear(len(center) + 5, 72), nn.LayerNorm(72), nn.GELU())
        self.prediction = nn.Sequential(nn.Linear(264, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.15),
                                        nn.Linear(128, 2 * thresholds.shape[1]))
        nn.init.zeros_(self.prediction[-1].weight)
        nn.init.zeros_(self.prediction[-1].bias)

    def forward(self, feature, outline):
        labels, quantities = self.amount(feature, outline)
        normalized = ((outline - self.amount.shape_mean) / self.amount.shape_std).clamp(-8, 8)
        appearance = self.features(torch.cat((feature['crop'], feature['full']), 1))
        geometry = self.geometry(torch.cat((normalized, quantities), 1))
        parameters = self.prediction(torch.cat((appearance, geometry), 1)).reshape(len(labels), 2, -1)
        first = 2 * (quantities[:, :2] - self.cuts[:, 0]) + parameters[..., 0]
        spacing = 2 * self.spacing * parameters[..., 1:].clamp(-2., 2.).exp()
        logits = torch.cat((first.unsqueeze(-1), first.unsqueeze(-1) - spacing.cumsum(-1)), -1)
        return labels, torch.cat((quantities, logits.flatten(1)), 1)


def invert_survival(logits, cuts, threshold=.5):
    probability = logits.sigmoid()
    upper = (probability > threshold).sum(-1)
    # Extrapolation is capped to one extra bin on either side of the training cutpoints.
    i = upper.clamp(1, cuts.shape[1] - 1)
    j = i - 1
    tmp = cuts.unsqueeze(0).expand(len(logits), -1, -1)
    x1 = tmp.gather(2, j.unsqueeze(-1)).squeeze(-1)
    x2 = tmp.gather(2, i.unsqueeze(-1)).squeeze(-1)
    p1 = probability.gather(2, j.unsqueeze(-1)).squeeze(-1)
    p2 = probability.gather(2, i.unsqueeze(-1)).squeeze(-1)
    u = ((p1 - threshold) / (p1 - p2).clamp_min(.0001)).clamp(-1, 2)
    return torch.lerp(x1, x2, u).clamp(-7, 9.5).exp()


@torch.inference_mode()
def predict(model, frames, count, compare_distributions):
    model.eval()
    arrays = []
    for batch in frames.split(64):
        _, predictions, _ = model(batch)
        physical = predictions[:, :5].exp()
        logits = predictions[:, 5:].reshape(len(batch), 2, -1)
        ordinal = invert_survival(logits, model.regressor.cuts)
        arrays.append(torch.cat((physical, ordinal), 1).cpu().numpy())
    values = np.concatenate(arrays).reshape(count, VIEWS, 7)
    raw = {'direct': values[..., (0, 1)], 'factor': values[..., (0, 4)]}
    if compare_distributions:
        raw['ordinal_median'] = values[..., 5:]
        raw['ordinal_direct_mean'] = (values[..., 5:] + raw['direct']) / 2
        raw['factor_mean_ordinal'] = (values[..., 5:] + raw['factor']) / 2
    return raw


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    if not torch.cuda.is_available():
        raise RuntimeError('This study requires CUDA.')
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(x, device=device) for x in (data.train, data.val))
    train_frames, dev_frames = view_ids(train), view_ids(dev)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    labels = torch.as_tensor(data.classes, device=device)
    means = targets[train].mean(0)
    stats = targets[train, :2].clamp_min(.0001).log()
    cuts = torch.quantile(stats, stats.new_tensor(THRESHOLDS), dim=0).T.contiguous()
    protocol, _ = original_protocol('dense')
    shape, visual, widths = raw_inputs(data, False, train_frames, 'dense', device, protocol)
    depth, support, depth_hash = dense.training_depth(data, device)
    encoder, _ = load_encoder(WEIGHTS, 7)
    head = OrdinalHead(widths, shape[train_frames].mean(0), shape[train_frames].std(0).clamp_min(.003),
                       priors_from_train(train, labels, targets, shape, len(data.labels)), cuts)
    rgb = torch.as_tensor(data.rgb_cache()[data.view_indices.ravel()], device=device)
    model = dense.FullFrameDepthModel(encoder, head, rgb, visual['crop'], visual['texture'], shape, 4).to(device)
    opt = torch.optim.AdamW([{'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': .000024},
                             {'params': list(model.regressor.parameters()) + list(model.depth.parameters()), 'lr': .0007}],
                            weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.000004)
    old = reference_predictions(data, 'previous_plus_mesh_delta')
    best_existing = open_ledger(INCUMBENT, data)
    output = args.output / args.arm
    output.mkdir(parents=True, exist_ok=True)
    strength = .6 if args.arm == 'ordinal' else 0.
    config = {'dataset': data.fingerprint, 'seed': 7, 'arm': args.arm, 'source_sha256': sha256(Path(__file__)),
              'weights_sha256': sha256(WEIGHTS), 'train_depth_sha256': depth_hash, 'epochs': args.epochs,
              'train_objects': len(train), 'dev_objects': len(dev), 'test_evaluations': 0, 'images_per_prediction': 1,
              'training_quantiles': list(THRESHOLDS), 'training_log_cutpoints': cuts.cpu().tolist(), 'ordinal_loss': strength,
              'measured_depth_inputs_at_inference': 0, 'reference_sha256': sha256(INCUMBENT)}
    mark = fingerprint(config)
    last = output / 'last.pt'
    best, start, history = float('inf'), 1, []
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['fingerprint'] != mark:
            raise ValueError('Saved experiment has another configuration.')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        restore_random_state(saved['rng'])
        best, start, history = saved['best'], saved['epoch'] + 1, saved['history']
        del saved
    atomic_json(output / 'protocol.json', config)
    for epoch in range(start, args.epochs + 1):
        began = time.perf_counter()
        accum = np.zeros(2)
        model.train()
        for ix in training_batches(train, 3, 16):
            obj = ix // VIEWS
            cls, output_values, depth_out = model(ix)
            qty = output_values[:, :5]
            survival = output_values[:, 5:].reshape(len(ix), 2, -1)
            truth = targets[obj]
            above = (truth[:, :2].clamp_min(.0001).log().unsqueeze(-1) > cuts).float()
            ordinal = F.binary_cross_entropy_with_logits(survival, above)
            original = objective(cls, qty, truth, labels[obj], means, 1., 3)
            valid = support[ix]
            terms = F.smooth_l1_loss(depth_out, depth[ix], beta=.3, reduction='none')
            loss = original + .30 * (terms * valid).sum() / valid.sum().clamp_min(1.) + strength * ordinal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 4., error_if_nonfinite=True)
            opt.step()
            accum += np.array([original.item(), ordinal.item()]) * len(ix)
        schedule.step()
        values = candidates(predict(model, dev_frames, len(dev), bool(strength)), old, best_existing)
        scores = {k: metrics(data, p, data.val) for k, p in values.items()}
        choice = min(scores, key=lambda k: scores[k]['selection_score'])
        score = scores[choice]['selection_score']
        row = {'epoch': epoch, 'train_losses': (accum / (len(train) * 3)).tolist(), 'best_recipe': choice,
               'seconds': time.perf_counter() - began, 'metrics': scores}
        history.append(row)
        if score < best:
            best = score
            ckpt, ledger = output / 'best.pt', output / 'best-predictions.csv'
            atomic_checkpoint(ckpt, {'model': model.state_dict(), 'record': row, 'protocol': config})
            save_predictions(ledger, data, values[choice], data.val)
            atomic_json(output / 'best.json', {**row, 'ledger_sha256': sha256(ledger), 'checkpoint_sha256': sha256(ckpt)})
        atomic_checkpoint(last, {'model': model.state_dict(), 'fingerprint': mark, 'epoch': epoch, 'best': best,
                                 'optimizer': opt.state_dict(), 'schedule': schedule.state_dict(), 'history': history,
                                 'rng': random_state()})
        atomic_json(output / 'history.json', history)
        print(f'{args.arm} epoch {epoch}/{args.epochs} {score:.3%}, best={best:.3%}, {choice}', flush=True)
        if best <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=('ordinal', 'no-ordinal'))
    parser.add_argument('--epochs', type=int, default=26)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
