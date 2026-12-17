"""Fit volume fusion and continue the two original quantity heads with frozen energy."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_under25 import GATE, SCREEN_SEED
from .metafood3d_v2_volume_fusion_data import ASSETS, CACHE, EXPERTS, OUTPUT, PREPARED, VIEWS
from .metafood3d_v2_volume_fusion_data import Development, development_data, head_from_state, head_state, read_split, sources


CALIBRATORS = ('global_weight', 'image_weight', 'volume_residual')
HEAD_ARMS = {'dual_volume_refit': 0., 'dual_volume_consistency': .22}
HEAD_EPOCHS = 18
BATCH = 96
SHRINK = .35
LR = .00021


def design(components):
    volume = components['volume'].reshape(-1, 2)
    outline = components['outline']
    entropy = components['entropy'].reshape(-1, 2)
    return torch.cat((volume.mean(-1, keepdim=True).log(), volume[:, :1].log() - volume[:, 1:].log(),
                      outline, entropy), dim=-1)


def adjusted(mode, volume, features, params):
    if mode == 'global_weight':
        weight = volume.new_full((len(volume),), params['texture_weight'])
        return volume[:, 1] + (volume[:, 0] - volume[:, 1]) * weight, weight
    normalized = ((features - params['mean']) / params['spread']).clamp(-6., 6.)
    score = (normalized @ params['weight']).flatten() + params['bias']
    if mode == 'image_weight':
        weight = .02 + .96 * score.sigmoid()
        return volume[:, 1] + (volume[:, 0] - volume[:, 1]) * weight, weight
    return volume.mean(-1) * (.40 * score.tanh()).exp(), volume.new_full((len(volume),), .5)


def calibrate(mode, features, volumes, truth):
    if mode == 'global_weight':
        coefficients = volumes.new_tensor(sorted(np.linspace(0, 1, 101), key=lambda v: (abs(v - .5), v)))
        grid = volumes[:, 1:2] + (volumes[:, :1] - volumes[:, 1:2]) * coefficients
        loss = abs(grid - truth[:, None]).mean(0)
        return {'texture_weight': float(coefficients[loss.argmin()])}
    mean = features.mean(0)
    spread = features.std(0, unbiased=False).clamp_min(.025)
    weight = nn.Parameter(features.new_zeros((features.shape[-1], 1)))
    bias = nn.Parameter(features.new_zeros(()))
    state = {'mean': mean, 'spread': spread, 'weight': weight, 'bias': bias}
    optimizer = torch.optim.LBFGS([weight, bias], lr=.9, max_iter=85, line_search_fn='strong_wolfe')
    typical = truth.mean()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        guess = adjusted(mode, volumes, features, state)[0]
        cost = F.smooth_l1_loss(guess / typical, truth / typical, beta=.035)
        cost = cost + .043 * weight.square().sum() + .013 * bias.square()
        cost.backward()
        return cost

    optimizer.step(closure)
    return {name: value.detach() for name, value in state.items()}


def frame_ids(objects, device):
    return torch.as_tensor((objects[:, None] * VIEWS + np.arange(VIEWS)).ravel(), device=device)


def fit_calibrators(data, components, output, device):
    volume = components['volume'].reshape(-1, 2)
    inputs = design(components)
    target = torch.as_tensor(data.targets[:, 0], dtype=torch.float32, device=device).repeat_interleave(VIEWS)
    train = frame_ids(data.train, device)
    folds = data.folds(SCREEN_SEED)
    records, states = {}, {}
    for mode in CALIBRATORS:
        ready = torch.full_like(target, float('nan'))
        fold_rows = []
        for i, (fit, query) in enumerate(folds):
            a, b = (frame_ids(np.asarray(points), device) for points in (fit, query))
            if np.intersect1d(fit, query).size or (set(np.asarray(fit)) | set(np.asarray(query))) != set(data.train):
                raise ValueError('Calibration split overlaps or uses a nontraining object')
            state = calibrate(mode, inputs[a], volume[a], target[a])
            prediction, weight = adjusted(mode, volume[b], inputs[b], state)
            ready[b] = prediction
            fold_rows.append({'fold': i + 1, 'fit_objects': len(fit), 'query_objects': np.asarray(query).tolist(),
                              'query_mae_ml': float(abs(prediction - target[b]).mean()), 'mean_weight': float(weight.mean())})
        if not torch.isfinite(ready[train]).all():
            raise ValueError('The calibration cross-fit lost some original training frames')
        states[mode] = calibrate(mode, inputs[train], volume[train], target[train])
        absolute = float(abs(ready[train] - target[train]).mean())
        records[mode] = {'calibrator_cross_fit_mae_ml': absolute, 'folds': fold_rows}
        print(f'{mode}: training-only calibration cross-fit MAE {absolute:.4f} mL.', flush=True)
    atomic_checkpoint(output / 'calibrators.pt', states)
    atomic_json(output / 'calibrator-validation.json',
                {'seed': SCREEN_SEED, 'only_calibration_was_cross_fitted': True,
                 'parent_experts_previously_fitted_on_training_objects': True,
                 'original_average_train_mae_ml': float(abs(volume[train].mean(-1) - target[train]).mean()),
                 'estimated_global_texture_weight': states['global_weight']['texture_weight'], 'methods': records})


def paired_plan(train, epochs):
    rng = np.random.default_rng(SCREEN_SEED)
    plans = []
    for _ in range(epochs):
        rows = np.stack([VIEWS * i + rng.permutation(VIEWS) for i in train]).reshape(-1, 2)
        plans.append(rows[rng.permutation(len(rows))].ravel())
    digest = hashlib.sha256(np.stack(plans).astype('<i8').tobytes()).hexdigest()
    return plans, digest


def volume_objective(mean, actual, typical):
    physical = F.smooth_l1_loss(mean / typical, actual / typical, beta=.09)
    relative = F.smooth_l1_loss(mean.log(), actual.log(), beta=.20)
    return .76 * physical + .24 * relative


def volume_heads(saved, device):
    models = [head_from_state(saved[name], device) for name in ('texture', 'scale')]
    for model in models:
        model.requires_grad_(False)
        for part in (model.full_frame, model.outline, model.amount):
            part.requires_grad_(True)
            part.train()
    return models


def refit(arm, components, data, parents, plans, output, protocol, device):
    seed_everything(SCREEN_SEED)
    models = volume_heads(parents, device)
    params = [param for model in models for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=.026, fused=device.type == 'cuda')
    steps = (len(plans[0]) + BATCH - 1) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LR, epochs=len(plans), steps_per_epoch=steps, pct_start=.20)
    target = torch.as_tensor(data.targets[:, 0], dtype=torch.float32, device=device)
    typical = target[data.train].mean()
    original = components['volume'].reshape(-1, 2)
    history = []
    for epoch, ids in enumerate(plans, 1):
        start = time.perf_counter()
        totals = torch.zeros(5, device=device)
        for batch in torch.as_tensor(ids, device=device).split(BATCH):
            if len(batch) % 2:
                raise ValueError('Volume model encountered an incomplete view pair')
            actual = target[batch // VIEWS]
            outline = components['outline'][batch]
            a, b = (model(components[key][batch], outline)[1][:, 0].exp()
                    for key, model in zip(('texture', 'scale'), models, strict=True))
            mean = .5 * (a + b)
            loss = volume_objective(mean, actual, typical)
            independent = .5 * (volume_objective(a, actual, typical) + volume_objective(b, actual, typical))
            comp = torch.stack((a, b), dim=1)
            drift = (comp.log() - original[batch].log()).square().mean()
            logs = mean.log()
            consistency = F.smooth_l1_loss(logs[::2], logs[1::2], beta=.14)
            cost = loss + .22 * independent + .065 * drift + HEAD_ARMS[arm] * consistency
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(params, 4., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            totals += torch.stack((cost.detach(), loss.detach(), independent.detach(), drift.detach(),
                                   consistency.detach())) * len(batch)
        row = dict(zip(('total', 'average_volume', 'expert_volume', 'log_deviation', 'paired_view'), (totals / len(ids)).tolist()))
        history.append({'epoch': epoch, 'steps': steps, 'seconds': time.perf_counter() - start, **row})
        if epoch in (1, len(plans)) or epoch % 3 == 0:
            print(f"{arm} {epoch}/{len(plans)} volume loss {row['average_volume']:.6f}, "
                  f"pair loss {row['paired_view']:.6f}, {history[-1]['seconds']:.1f}s.", flush=True)
    states = {}
    changes = {}
    for key, model in zip(('texture', 'scale'), models, strict=True):
        states[key] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        changes[key] = sum(int(not torch.equal(states[key][k], value)) for k, value in parents[key].items())
        if changes[key] <= 0:
            raise ValueError(f'Planned volume parameters were not updated in {key}')
        for name, tensor in model.named_parameters():
            if not tensor.requires_grad and not torch.equal(states[key][name], parents[key][name]):
                raise ValueError(f'A frozen expert parameter changed: {key}/{name}')
    folder = output / arm
    folder.mkdir(exist_ok=True)
    atomic_json(folder / 'history.json', history)
    atomic_checkpoint(folder / 'final.pt', {'heads': states, 'history': history, 'arm': arm, 'seed': SCREEN_SEED,
                                             'changed_state_tensors': changes, 'protocol_sha256': sha256(protocol)})


def run(args):
    torch.set_num_threads(6)
    seed_everything(SCREEN_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(args.prepared)
    _, _, split, _ = read_split(data)
    args.output.mkdir(parents=True, exist_ok=True)
    path, evidence = development_data(data, args.assets, args.cache, device)
    with np.load(path, allow_pickle=False) as saved:
        keys = ('texture', 'scale', 'outline', 'volume', 'entropy')
        components = {key: torch.as_tensor(saved[key], dtype=torch.float32, device=device) for key in keys}
    views, order_hash = paired_plan(data.train, args.epochs)
    protocol = args.output / 'protocol.json'
    atomic_json(protocol, {'seed': SCREEN_SEED, 'candidate_seeds': [SCREEN_SEED], 'gate': GATE,
                           'dataset_sha': data.fingerprint, 'input_replay': evidence,
                           'trained_objects': len(data.train), 'frames_per_object': VIEWS, 'epochs': args.epochs,
                           'batch': BATCH, 'lr': LR, 'head_losses': HEAD_ARMS, 'paired_order_sha256': order_hash,
                           'calibration_modes': CALIBRATORS, 'refit_shrink': SHRINK, 'development_labels_in_fit': 0,
                           'holdout_image_inputs_in_fit': 0, 'energy_regression_updates': 0,
                           'source_sha256': sha256(Path(__file__))})
    atomic_json(args.output / 'locked-split.json', split)
    fit_calibrators(data, components, args.output, device)
    original, _, _, _ = sources()
    parents = {key: head_state(original[name]) for key, name in zip(('texture', 'scale'), EXPERTS[:2], strict=True)}
    for arm in HEAD_ARMS:
        refit(arm, components, data, parents, views, args.output, protocol, device)
    parts = {'calibrators.pt': args.output / 'calibrators.pt'}
    parts.update({f'{arm}/final.pt': args.output / arm / 'final.pt' for arm in HEAD_ARMS})
    atomic_json(args.output / 'locked-models.json',
                {'protocol_sha256': sha256(protocol), 'checkpoints': {name: sha256(p) for name, p in parts.items()},
                 'split_sha256': sha256(args.output / 'locked-split.json')})
    print('Locked fitted volume candidates before development and large-specimen scoring.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=HEAD_EPOCHS)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error('Use at least two matched training epochs.')
    run(args)
