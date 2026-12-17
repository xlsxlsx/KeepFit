"""Train independent silhouette-volume branches and calibrate them out of fold."""

import argparse
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_profile_volume_data import ASSETS, BOX_TO_ML, CACHE, OUTLINE_DIM, OUTPUT, PREPARED, PROFILE_DIM, VIEWS
from .metafood3d_v2_profile_volume_data import arrays, geometry_labels, inputs_from_args
from .metafood3d_v2_under25 import GATE, SCREEN_SEED


# Flags are profile inputs, geometric supervision, and large-volume training emphasis.
ARMS = {'outline': (False, False, 0.), 'sections': (True, False, 0.),
        'metric_shape': (True, True, 0.), 'metric_shape_tail': (True, True, .55)}
BATCH = 128
EPOCHS = 16
LR = .00082
BLEND = .35
LOWER_Q = .25


class VolumeEstimator(nn.Module):
    def __init__(self, use_profile, setup):
        super().__init__()
        self.use_profile = use_profile
        self.register_buffer('center', setup['center'])
        self.register_buffer('spread', setup['spread'])
        self.register_buffer('start_side', setup['start_side'])
        self.visual = nn.Sequential(nn.Linear(2560, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.30))
        self.outline = nn.Sequential(nn.Linear(OUTLINE_DIM + PROFILE_DIM, 64), nn.LayerNorm(64), nn.SiLU())
        self.amount = nn.Sequential(nn.Linear(192, 112), nn.LayerNorm(112), nn.SiLU(), nn.Dropout(.22), nn.Linear(112, 4))
        nn.init.normal_(self.amount[-1].weight, std=.016)
        nn.init.zeros_(self.amount[-1].bias)

    def forward(self, visual, outline, profile):
        descriptors = ((torch.cat((outline, profile), dim=1) - self.center) / self.spread).clamp(-7., 7.)
        if not self.use_profile:
            descriptors[:, OUTLINE_DIM:] = 0
        values = self.amount(torch.cat((self.visual(visual), self.outline(descriptors)), dim=1))
        log_sides = self.start_side + .5 * (outline[:, :1] - self.center[:1]) + 1.20 * values[:, :3].tanh()
        log_fill = F.logsigmoid(-.20 + 3.4 * values[:, 3].tanh())
        log_v = (log_sides.sum(1) + math.log(BOX_TO_ML) + log_fill).clamp(-5., 9.5)
        return log_v, log_sides, log_fill


def make_plan(objects, epochs):
    rng = np.random.default_rng(SCREEN_SEED)
    frames = (np.asarray(objects)[:, None] * VIEWS + np.arange(VIEWS)).ravel()
    order = np.stack([rng.permutation(frames) for _ in range(epochs)]).astype('<i8')
    return order, hashlib.sha256(order.tobytes()).hexdigest()


def fit(directory, arm, fit_ids, fold_query, features, v, geo, order, order_digest, protocol, device):
    seed_everything(SCREEN_SEED)
    use_profile, supervise, tail = ARMS[arm]
    descriptor = torch.cat((features[1][fit_ids], features[2][fit_ids]), dim=2).flatten(0, 1)
    fitted = v[fit_ids]
    setup = {'center': descriptor.mean(0).cpu(), 'spread': descriptor.std(0, unbiased=False).clamp_min(.025).cpu(),
             'start_side': (fitted.median() / (.5 * BOX_TO_ML)).log().cpu() / 3.}
    model = VolumeEstimator(use_profile, setup).to(device)
    recipe = {'study_sha256': protocol, 'arm': arm, 'train_ids': np.asarray(fit_ids).tolist(),
              'query_ids': np.asarray(fold_query).tolist(), 'order_sha256': order_digest}
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / f'{arm}.pt'
    if state_path.exists():
        saved = torch.load(state_path, weights_only=True, map_location='cpu')
        if saved['recipe'] != recipe or len(saved['history']) != len(order):
            raise ValueError(f'Checkpoint does not match the intended fold: {state_path}')
        model.load_state_dict(saved['model'])
        return model.eval(), saved['history']
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.045, fused=device.type == 'cuda')
    steps = math.ceil(order.shape[1] / BATCH)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LR, epochs=len(order), steps_per_epoch=steps, pct_start=.19)
    typical, tail_cutoff = fitted.mean(), torch.quantile(fitted, .75)
    inp = tuple(value.flatten(0, 1) for value in features)
    history = []
    for epoch, sequence in enumerate(order, 1):
        model.train()
        started = time.perf_counter()
        totals = torch.zeros(4, device=device)
        for frames in torch.as_tensor(sequence, device=device).split(BATCH):
            sample = frames // VIEWS
            label = v[sample]
            log_v, log_d, log_fill = model(*(value[frames] for value in inp))
            estimate = log_v.exp()
            priority = 1. + tail * (label / tail_cutoff - 1.).clamp(0., 2.)
            unit = F.smooth_l1_loss(estimate / typical, label / typical, beta=.11, reduction='none')
            relative = F.smooth_l1_loss(log_v, label.log(), beta=.21, reduction='none')
            objective = ((.74 * unit + .26 * relative) * priority).mean()
            sides = F.smooth_l1_loss(log_d, geo[sample, :3], beta=.20)
            fill = F.smooth_l1_loss(log_fill, geo[sample, 3], beta=.22)
            cost = objective + .25 * supervise * sides + .12 * supervise * fill
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            totals += torch.stack((cost.detach(), objective.detach(), sides.detach(), fill.detach())) * len(frames)
        history.append({'epoch': epoch, 'steps': steps, 'seconds': time.perf_counter() - started,
                        **dict(zip(('total', 'volume', 'extent', 'fill'), (totals / len(sequence)).tolist(), strict=True))})
    atomic_checkpoint(state_path, {'recipe': recipe, 'setup': setup, 'model': model.state_dict(), 'history': history})
    return model.eval(), history


@torch.inference_mode()
def predict(model, tensors):
    results = [[], [], []]
    shape = tensors[0].shape[:2]
    for samples in zip(*(part.flatten(0, 1).split(256) for part in tensors), strict=True):
        v, sides, fill = model(*samples)
        for group, value in zip(results, (v.exp(), sides, fill), strict=True):
            group.append(value.cpu().numpy())
    return (np.concatenate(results[0]).reshape(*shape), np.concatenate(results[1]).reshape(*shape, 3),
            np.concatenate(results[2]).reshape(*shape))


def lower_interval(pred, truth):
    vector = pred.reshape(-1)
    truth = np.broadcast_to(truth[:, None], pred.shape).reshape(-1)
    edges = np.quantile(vector, [.25, .50, .75])
    bin_ids = np.searchsorted(edges, vector)
    multiplier = []
    for i in range(4):
        rows = bin_ids == i
        errors = np.log(truth[rows] / vector[rows])
        value = min(1., np.exp(np.quantile(errors, LOWER_Q)))
        multiplier.append(float(value))
    lower = vector * np.asarray(multiplier)[bin_ids]
    return {'edges_ml': edges.tolist(), 'lower_multiplier': multiplier, 'training_oof_frame_coverage': float((truth >= lower).mean())}


def run(args):
    torch.set_num_threads(5)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    result = args.output
    result.mkdir(parents=True, exist_ok=True)
    inputs = inputs_from_args(args)
    data = inputs.data
    features, evidence = arrays(inputs, args.assets, args.cache, device)
    geo, geometry = geometry_labels(inputs, device)
    volume = torch.as_tensor(data.targets[:, 0], device=device)
    folds = data.folds(SCREEN_SEED)
    queries = np.concatenate([j for _, j in folds])
    if sorted(queries.tolist()) != sorted(data.train.tolist()) or any(np.intersect1d(a, b).size for a, b in folds):
        raise ValueError('The independent volume models require complete specimen-disjoint folds')
    protocol = {'seed': SCREEN_SEED, 'seeds_launched': [SCREEN_SEED], 'dataset_sha': data.fingerprint,
                'epochs': args.epochs, 'batch': BATCH, 'objective_arms': {k: list(v) for k, v in ARMS.items()},
                'recipe_sources': {Path(__file__).name: sha256(Path(__file__)),
                                   'metafood3d_v2_profile_volume_data.py': sha256(Path(__file__).with_name('metafood3d_v2_profile_volume_data.py'))},
                'inputs': evidence, 'training_geometry': geometry, 'blend': BLEND, 'lower_quantile': LOWER_Q,
                'validation_gate': GATE, 'holdout_rgb_in_fit': 0, 'development_labels_in_fit': 0}
    path = result / 'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('An existing run used a different experiment recipe; choose a new output directory')
    atomic_json(path, protocol)
    protocol_sha = sha256(path)
    atomic_json(result / 'locked-split.json', inputs.split)
    oof = {name: {'volume': np.zeros((len(data.objects), VIEWS), dtype=np.float32),
                  'log_sides': np.zeros((len(data.objects), VIEWS, 3), dtype=np.float32),
                  'log_fill': np.zeros((len(data.objects), VIEWS), dtype=np.float32)} for name in ARMS}
    all_checkpoints = []
    for number, (fit_ids, query) in enumerate(folds, 1):
        sequence, order_hash = make_plan(fit_ids, args.epochs)
        folder = result / f'fold-{number}'
        for arm in ARMS:
            model, history = fit(folder, arm, fit_ids, query, features, volume, geo, sequence, order_hash, protocol_sha, device)
            values = predict(model, tuple(value[query] for value in features))
            for name, value in zip(oof[arm], values, strict=True):
                oof[arm][name][query] = value
            error = np.mean(abs(values[0] - data.targets[query, :1]))
            print(f'Fold {number}/5, {arm}, {len(query)} unseen objects, MAE {error:.3f} mL.', flush=True)
            all_checkpoints.append(folder / f'{arm}.pt')
    target = data.targets[data.train, 0]
    folded = {arm: {name: values[data.train] for name, values in estimates.items()} for arm, estimates in oof.items()}
    calibration, table = {}, {}
    geometric_targets = geo[data.train].cpu().numpy()
    for arm, values in folded.items():
        calibration[arm] = lower_interval(values['volume'], target)
        error = abs(values['volume'] - target[:, None])
        large = target >= np.quantile(target, .75)
        table[arm] = {'volume_mae_ml': float(error.mean()), 'upper_quartile_volume_mae_ml': float(error[large].mean()),
                      'log_extent_mae': float(abs(values['log_sides'] - geometric_targets[:, None, :3]).mean()),
                      'log_fill_mae': float(abs(values['log_fill'] - geometric_targets[:, None, 3]).mean()),
                      'calibrated_lower_coverage': calibration[arm]['training_oof_frame_coverage']}
        print(f"OOF {arm}: {table[arm]['volume_mae_ml']:.3f} mL, "
              f"tail {table[arm]['upper_quartile_volume_mae_ml']:.3f} mL.", flush=True)
    np.savez_compressed(result / 'training-oof.npz', training_ids=data.train,
                        **{f'{arm}/{name}': value for arm, estimates in folded.items() for name, value in estimates.items()})
    atomic_json(result / 'training-oof.json', {'folded_metrics': table, 'lower_bound_calibration': calibration,
                                              'preferred_branch_by_oof_mae': min(table, key=lambda k: table[k]['volume_mae_ml']),
                                              'point_cloud_supervision_on_training_only': True,
                                              'prediction_sha256': sha256(result / 'training-oof.npz')})
    schedule, order_hash = make_plan(data.train, args.epochs)
    folder = result / 'complete-train'
    for arm in ARMS:
        _, history = fit(folder, arm, data.train, [], features, volume, geo, schedule, order_hash, protocol_sha, device)
        print(f"Full {arm} trained. Final training volume loss {history[-1]['volume']:.5f}.", flush=True)
        all_checkpoints.append(folder / f'{arm}.pt')
    atomic_json(result / 'locked-models.json',
                {'protocol_sha256': protocol_sha, 'split_sha256': sha256(result / 'locked-split.json'),
                 'oof_sha256': sha256(result / 'training-oof.json'),
                 'weights': {p.relative_to(result).as_posix(): sha256(p) for p in all_checkpoints}})
    print('Locked the independent heads, OOF calibration, and evaluation scope.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error('Train at least two matched epochs.')
    run(args)
