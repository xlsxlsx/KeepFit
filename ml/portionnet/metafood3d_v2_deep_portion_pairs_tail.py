"""Compare the same losses when each class's largest training specimen is held out."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import atomic_checkpoint, atomic_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_deep_portion_pairs import ABSOLUTE_BATCH, ARMS, OUTPUT, PAIR_BATCH, losses, make_plan
from .metafood3d_v2_portion_difference import training_pairs
from .metafood3d_v2_portion_difference_cv import pretrained_inputs
from .metafood3d_v2_under25 import ASSETS, PREPARED, REFERENCE, SCREEN_SEED, VIEWS, Development
from .metafood3d_v2_under30 import foreground_cache, mean_and_std
from .metafood3d_v2_under30_nutrient import training_mass


FOLDS = 3
EPOCHS = 14


def holdouts(data, mass):
    largest = []
    for category in np.unique(data.classes[data.train]):
        peers = data.train[data.classes[data.train] == category]
        if len(peers) >= 4:
            largest.append(int(peers[mass[peers].argmax()]))
    # Scatter the weight extremes across folds while keeping each specimen intact.
    order = np.asarray(sorted(largest, key=lambda obj: (-mass[obj], obj)))
    return [np.sort(order[fold::FOLDS]) for fold in range(FOLDS)]


def fit(arm, features, base, target, train, held, cutoff, plan, steps, output, config):
    seed_everything(SCREEN_SEED)
    device = features.device
    model = nn.Sequential(nn.Linear(features.shape[-1], 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.20),
                          nn.Linear(96, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(.12),
                          nn.Linear(48, 2)).to(device)
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    scale = target[train].mean(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00062, weight_decay=.035)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .00062, epochs=len(plan),
                                                   steps_per_epoch=steps, pct_start=.17)
    history = []
    for epoch, (ordinary, matched) in enumerate(plan, 1):
        model.train()
        totals = torch.zeros(5, device=device)
        for step, start in enumerate(range(0, len(ordinary), ABSOLUTE_BATCH)):
            ids = torch.as_tensor(np.concatenate((ordinary[start:start + ABSOLUTE_BATCH], matched[step].ravel())),
                                  device=device)
            adjustment = 2.0 * model(features[ids]).tanh()
            prediction = (base[ids] + adjustment).exp()
            joint, absolute, gap, units = losses(prediction, target[ids // VIEWS], scale, cutoff, PAIR_BATCH, arm)
            cost = joint + .015 * adjustment.square().mean()
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            totals += torch.stack((cost.detach(), absolute.detach(), *gap.detach(), units.detach()))
        row = (totals / steps).tolist()
        history.append(dict(zip(('total', 'absolute', 'volume_log_gap', 'weight_log_gap', 'physical_gap'),
                                row, strict=True)) | {'epoch': epoch})
    model.eval()
    with torch.inference_mode():
        ids = (held[:, None] * VIEWS + np.arange(VIEWS)).flatten()
        predicted = (base[ids] + 2.0 * model(features[ids]).tanh()).exp().cpu().numpy().reshape(-1, VIEWS, 2)
    output.mkdir(parents=True, exist_ok=True)
    atomic_checkpoint(output / 'model.pt', {'model': model.state_dict(), 'history': history, 'config': config,
                                              'arm': arm})
    return predicted


def write_evidence(data, root, mass, targets, queries, folds, predictions, training):
    rows = []
    info = {}
    order = np.concatenate(queries)
    truth = targets[order]
    density = data.targets[order, 1] / mass[order]
    weights = truth[:, 1] >= 187.
    out_of_range = []
    for fold, held in enumerate(queries):
        fitted = np.setdiff1d(data.train, held)
        limit = [data.targets[fitted[data.classes[fitted] == data.classes[obj]], 0].max() for obj in held]
        out_of_range.extend(data.targets[held, 0] > np.asarray(limit))
    extreme_volume = np.asarray(out_of_range)
    for arm, estimates in predictions.items():
        amount = np.concatenate(estimates)
        delta = amount - truth[:, None]
        error = np.abs(delta).mean(1)
        info[arm] = {'volume_mae_ml': float(error[:, 0].mean()), 'weight_mae_g': float(error[:, 1].mean()),
                     'weight_error_as_energy_kcal': float((error[:, 1] * density).mean()),
                     'large_portion_volume_mae_ml': float(error[weights, 0].mean()),
                     'large_portion_weight_mae_g': float(error[weights, 1].mean()),
                     'large_portion_mean_weight_bias_g': float(delta[weights, :, 1].mean()),
                     'above_training_volume_mae_ml': float(error[extreme_volume, 0].mean())}
        for k, obj in enumerate(order):
            group = data.objects[obj]
            rows.extend({'arm': arm, 'fold': folds[int(obj)], 'object_id': group['object_id'], 'rgb_member': path,
                         'actual_volume_ml': float(truth[k, 0]), 'actual_weight_g': float(truth[k, 1]),
                         'predicted_volume_ml': float(v), 'predicted_weight_g': float(w)}
                        for path, (v, w) in zip(group['views'], amount[k], strict=True))
    ledger = root / 'tail-held-out-predictions.csv'
    save_csv(ledger, rows)
    file_hashes = {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob('model.pt')}
    atomic_json(root / 'tail-results.json', {**training, 'objects': len(order), 'objects_at_least_187g': int(weights.sum()),
                   'objects_exceeding_class_volume_max': int(extreme_volume.sum()), 'metrics': info, 'models': file_hashes,
                   'prediction_sha256': sha256(ledger)})


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    truth_mass = training_mass(data)
    all_pairs, _, _ = training_pairs(data, truth_mass)
    true_amount = np.column_stack((data.targets[:, 0], truth_mass))
    target = torch.as_tensor(true_amount, device=device)
    outline = torch.as_tensor(foreground_cache(data, REFERENCE), device=device)
    public_features = pretrained_inputs(args.assets, data, device)
    queries = holdouts(data, truth_mass)
    folders = args.output / 'tail-holdout'
    folders.mkdir(parents=True, exist_ok=True)
    predictions = {name: [] for name in ARMS}
    config = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'epochs': args.epochs,
              'source_sha256': sha256(Path(__file__)), 'kind': 'Cross-fit on original training objects only',
              'appearance': 'Frozen public RGB and SAM backbone features',
              'folds': [], 'true_kcal_per_g_usage': 'Only to express the size of weight errors after inference'}
    fold_numbers = {}
    for fold, held in enumerate(queries, 1):
        train = np.setdiff1d(data.train, held)
        membership = set(train)
        cutoff = float(np.quantile(truth_mass[train], .75))
        pairs = [{**r, 'crosses_large_portion_cutoff': r['low_g'] < cutoff <= r['high_g']}
                 for r in all_pairs if r['low_index'] in membership and r['high_index'] in membership]
        plan, steps, digest = make_plan(train, pairs, args.epochs, SCREEN_SEED)
        center, spread = mean_and_std(outline[train])
        spread = spread.clamp_min(.01)
        inputs = torch.cat([public_features, ((outline - center) / spread).clamp(-5., 5.)], dim=-1).flatten(0, 1)
        projection = 1.5 * outline[..., :1]
        intercept = (target[train].log() - projection[train].mean(1)).median(0).values
        base = (projection + intercept).flatten(0, 1)
        record = {'fold': fold, 'held_objects': [data.objects[i]['object_id'] for i in held], 'training_pairs': len(pairs),
                  'cutoff_g_for_fitting': cutoff, 'plan_sha256': digest}
        config['folds'].append(record)
        fold_numbers.update({int(i): fold for i in held})
        for arm in ARMS:
            folder = folders / f'fold-{fold}' / arm
            amount = fit(arm, inputs, base, target, train, held, cutoff, plan, steps, folder,
                         {'fold': record, 'feature_mean': center.cpu(), 'feature_std': spread.cpu(),
                          'area_intercept': intercept.cpu()})
            predictions[arm].append(amount)
            print(f'Tail holdout fold {fold}/{FOLDS}, {arm}, {len(held)} objects complete.', flush=True)
    write_evidence(data, folders, truth_mass, true_amount, queries, fold_numbers, predictions, config)
    print('Training-split tail holdout complete.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
