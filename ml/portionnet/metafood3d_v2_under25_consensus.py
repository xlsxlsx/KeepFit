"""Distill training-only view consensus and shape into single-view predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, seed_everything, sha256
from .metafood3d_v2_under25 import ASSETS, OUTPUT, PREPARED, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30 import mean_and_std


ARMS = {'direct': (0., 0.), 'view_teacher': (.40, 0.), 'view_teacher_and_shape': (.40, .18)}


class ConsensusResidual(nn.Module):
    def __init__(self, width, aux_dim):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(.24),
                                    nn.Linear(192, 96), nn.LayerNorm(96), nn.GELU())
        self.offset = nn.Linear(96, 3)
        self.auxiliary = nn.Linear(96, aux_dim)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, features, anchors):
        z = self.hidden(features)
        return anchors * (.5 * self.offset(z).tanh()).exp(), self.auxiliary(z)


def prepare(study, assets):
    data = study.data
    clip = study.tensor(np.load(assets / 'imagenet-crop.npy', allow_pickle=False)[..., :768])
    sam = study.tensor(np.load(assets / 'spatial-texture.npy', allow_pickle=False))
    center, spread = mean_and_std(sam[data.train])
    sam = (sam - center) / spread.clamp_min(.015)
    flat = sam[data.train].flatten(0, 1)
    _, vec = torch.linalg.eigh(flat.T @ flat / len(flat))
    basis = vec[:, -256:].contiguous()
    outline = study.tensor(study.outline)
    anchor = study.tensor(np.concatenate((study.anchors, study.mass[..., None]), axis=-1))
    all_features = torch.cat((clip, sam @ basis, outline, anchor.log()), -1)
    mean, std = mean_and_std(all_features[data.train])
    std = std.clamp_min(.015)
    features = ((all_features - mean) / std).clamp(-6., 6.).flatten(0, 1)
    shape = outline[data.train, :, :9]
    appearance = clip[data.train].mean(1)
    appearance -= appearance.mean(0)
    _, vectors = torch.linalg.eigh(appearance.T @ appearance / len(appearance))
    canonical = torch.cat((shape.median(1).values, shape.std(1, unbiased=False), appearance @ vectors[:, -24:]), -1)
    canonical = (canonical - canonical.mean(0)) / canonical.std(0, unbiased=False).clamp_min(.01)
    labels = study.tensor(np.column_stack((data.targets, study.labels_g)))[data.train]
    average = anchor[data.train].mean(1)
    indices = [torch.as_tensor((x[:, None] * VIEWS + np.arange(VIEWS)).ravel(), device=study.device)
               for x in (data.train, data.val)]
    tensors = features, anchor.flatten(0, 1), labels, average, canonical, *indices
    state = {'sam_mean': center.cpu(), 'sam_spread': spread.clamp_min(.015).cpu(), 'sam_basis': basis.cpu(),
             'feature_mean': mean.cpu(), 'feature_spread': std.cpu()}
    return tensors, state


def fit(study, args, folder, name, tensors, normal):
    seed_everything(args.seed)
    features, anchor, labels, teacher, canonical, train, val = tensors
    model = ConsensusResidual(features.shape[-1], canonical.shape[-1]).to(study.device)
    opt = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.035)
    learn = torch.optim.lr_scheduler.OneCycleLR(opt, .00045, pct_start=.15,
                                                steps_per_epoch=(len(train) + 127) // 128, epochs=args.epochs)
    factor, shape_weight = ARMS[name]
    scale = labels.mean(0)
    quantity_balance = scale.new_tensor([1., 1., .30])
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        accum = torch.zeros(3, device=study.device)
        for batch in torch.randperm(len(train), device=study.device).split(128):
            ix, obj = train[batch], batch // VIEWS
            prediction, extra = model(features[ix], anchor[ix])
            actual_error = F.smooth_l1_loss(prediction / scale, labels[obj] / scale, beta=.20, reduction='none')
            teacher_error = F.smooth_l1_loss(prediction / scale, teacher[obj] / scale, beta=.20, reduction='none')
            shape_error = F.smooth_l1_loss(extra, canonical[obj], beta=.40)
            real = (actual_error * quantity_balance).mean()
            shared = (teacher_error * quantity_balance).mean()
            deviation = ((prediction / anchor[ix]).log().square()).mean()
            loss = (1 - factor) * real + factor * shared + shape_weight * shape_error + .05 * deviation
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            opt.step()
            learn.step()
            accum += torch.stack((real.detach(), shared.detach(), shape_error.detach())) * len(ix)
        physical, mean_loss, shape_loss = (accum / len(train)).tolist()
        history.append({'epoch': epoch, 'quantity_loss': physical, 'teacher_loss': mean_loss, 'shape_loss': shape_loss})
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f'{name} epoch {epoch}/{args.epochs}, real {physical:.5f}, teacher {mean_loss:.5f}.', flush=True)
    model.eval()
    with torch.inference_mode():
        result = model(features[val], anchor[val])[0].reshape(len(study.data.val), VIEWS, 3).cpu().numpy()
    atomic_checkpoint(folder / f'{name}.pt', {'state': model.state_dict(), 'normalization': normal, 'history': history,
                                             'seed': args.seed, 'arm': name})
    return result.astype(np.float64), history


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(args.seed)
    inputs, normal = prepare(study, args.assets)
    folder = args.output / 'consensus'
    folder.mkdir(parents=True, exist_ok=True)
    original = np.concatenate((study.baseline, study.mass[study.data.val, :, None]), axis=-1)
    candidates, history, diversity = {}, {}, {}
    for name in args.arms:
        amount, history[name] = fit(study, args, folder, name, inputs, normal)
        diversity[name] = amount[..., :2].std(1).mean(0).tolist()
        for key, predictions in ((name, amount), (f'{name}_half_blend', .5 * (amount + original))):
            candidates[key] = predictions[..., :2], predictions[..., 2]
    study.write_stage('consensus', candidates, {'source_sha256': sha256(Path(__file__)), 'epochs': args.epochs,
                      'selected_arms': {name: ARMS[name] for name in args.arms}, 'training_history': history,
                      'development_view_spread_for_diagnostics': diversity,
                      'baseline_view_spread_for_diagnostics': study.baseline.std(1).mean(0).tolist(),
                      'teacher': 'Arithmetic mean of the frozen reference predictions on 20 training views',
                      'shape': 'Training-only projected dimensions across views and 24D mean appearance',
                      'development_teacher_inputs': 0, 'inference': 'one RGB view'}, seed=args.seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--seed', type=int, default=SCREEN_SEED)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    run(parser.parse_args())
