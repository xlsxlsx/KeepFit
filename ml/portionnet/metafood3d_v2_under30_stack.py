"""Blend learned portions with matched-view estimates using training folds only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import metrics, save_predictions
from .metafood3d_v2_under30_neighbors import FEATURES, RECIPES, predict_all
from .metafood3d_v2_validation import read_ledger
from .metafood3d_v2_under30_rgb import ASSETS


def fit_mixture(values, features, labels, scales, conditional):
    center, spread = features.mean(0), features.std(0, unbiased=False).clamp_min(1e-5)
    z = ((features - center) / spread).clamp(-3, 3) if conditional else torch.zeros_like(features)
    net = nn.Linear(z.shape[-1], 6, device=z.device)
    nn.init.zeros_(net.weight)
    with torch.no_grad():
        net.bias.copy_(torch.tensor([0., 0., 0., 0., -1.5, -1.5], device=z.device))
    optimizer = torch.optim.LBFGS(net.parameters(), max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        weights = net(z).reshape(-1, 3, 2).softmax(1)
        prediction = (values * weights).sum(1)
        residual = (prediction - labels) / scales
        loss = (F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.035) +
                .08 * F.smooth_l1_loss(prediction.log(), labels.log(), beta=.25) + .045 * net.weight.square().sum())
        loss.backward()
        return loss

    optimizer.step(closure)
    return net.eval(), center, spread


def input_parameters(args, data, device):
    oof_file = args.output / 'calibration/training-oof.npz'
    with np.load(oof_file, allow_pickle=False) as cached:
        if not np.array_equal(cached['train'], data.train):
            raise ValueError('Out-of-fold predictions reference a different training order.')
        left = torch.as_tensor(cached['logs_and_confidence'][..., :2], device=device).exp()
    method = 'crop_and_full'
    selection = next(row for row in read_json(args.output / 'neighbor-results.json')['candidates'] if row['candidate'] == method)
    slots = [RECIPES.index(tuple(p)) for p in selection['parameters']]
    arm = list(FEATURES).index(method)
    crop, full = [torch.as_tensor(np.load(args.assets / name, allow_pickle=False), device=device)
                  for name in ('imagenet-crop.npy', 'imagenet-full.npy')]
    outline = torch.as_tensor(foreground_cache(data, args.output), device=device)
    target = torch.as_tensor(data.targets, device=device).clamp_min(1e-6)
    oof = torch.empty((len(data.objects), VIEWS, 2), device=device)
    for i, (train, query) in enumerate(data.folds(SCREEN_SEED), 1):
        result = predict_all(target.log(), crop, full, outline, train, query)
        oof[query] = torch.stack([result[arm, slot, :, :, j] for j, slot in enumerate(slots)], -1)
        print(f'Matched-view out-of-fold predictions {i}/5.', flush=True)
    values = torch.cat([left, oof[data.train].unsqueeze(0)], dim=0).permute(1, 2, 0, 3)
    predictions = [args.output / f'runs/{passed}/validation-rgb-predictions.csv'
                   for passed in ('separate_density', 'spatial_and_vit_crop')]
    predictions.append(args.output / f'neighbor-{method}-validation.csv')
    records = []
    for path in predictions:
        with path.open(encoding='utf-8', newline='') as stream:
            records.append(torch.as_tensor(read_ledger(stream, data), dtype=torch.float32, device=device))
    return values, torch.stack(records, 2), outline, target, predictions, oof_file


def design(values, outline):
    return torch.cat([values.log().flatten(2, 3), outline[..., [0, 3, 5, 10, 12]]], -1)


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train, val, shape, target, paths, oof_file = input_parameters(args, data, device)
    train_design = design(train, shape[data.train]).flatten(0, 1)
    val_design = design(val, shape[data.val]).flatten(0, 1)
    labels = target[data.train].repeat_interleave(VIEWS, dim=0)
    scales = target[data.train].mean(0)
    path = args.output / 'stack'
    path.mkdir(parents=True, exist_ok=True)
    results, state = [], {}
    for name, conditional in (('fixed_mixture', False), ('shape_dependent_mixture', True)):
        model, center, spread = fit_mixture(train.flatten(0, 1), train_design, labels, scales, conditional)
        x = ((val_design - center) / spread).clamp(-3, 3) if conditional else torch.zeros_like(val_design)
        with torch.inference_mode():
            w = model(x).reshape(len(data.val), VIEWS, 3, 2).softmax(2)
            pred = (w * val).sum(2).cpu().numpy()
        result = metrics(data, pred, data.val)
        save_predictions(path / f'{name}-validation.csv', data, pred, data.val)
        results.append({'candidate': name, 'validation': result, 'average_weights': w.mean((0, 1)).tolist()})
        state[name] = {'model': model.state_dict(), 'center': center.cpu(), 'spread': spread.cpu(), 'conditional': conditional}
        print(f"{name} single-view validation score {result['selection_score']:.6f}.", flush=True)
    provenance = {str(p.relative_to(args.output)): sha256(p) for p in paths + [oof_file]}
    atomic_checkpoint(path / 'mixture.pt', {'state': state, 'source_predictions': provenance})
    atomic_json(args.output / 'stack-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': results,
                'source_sha256': sha256(Path(__file__)), 'source_predictions': provenance})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
