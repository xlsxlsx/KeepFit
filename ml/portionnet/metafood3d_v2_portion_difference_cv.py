"""Compare log and gram gaps on food-code groups held out from weight training."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_portion_difference import BATCH, OUTPUT, load_reference, predict, predict_views
from .metafood3d_v2_portion_difference import training_pairs, training_plan, validation_summary, weight_ledger
from .metafood3d_v2_under30 import Development, GATE, OUTPUT as REFERENCE, SCREEN_SEED, VIEWS
from .metafood3d_v2_under30 import foreground_cache, mean_and_std, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS

ARMS = ('absolute', 'log_difference', 'gram_difference')
PAIR_WEIGHT = .5
LR = .00065
EPOCHS = 24


def held_groups(data, groups):
    entries = sorted(groups.items())
    rng = np.random.default_rng(SCREEN_SEED)
    randomized = [entries[k] for k in rng.permutation(len(entries))]
    ordered = sorted(randomized, key=lambda row: -len(row[1]))
    folds = [[] for _ in range(5)]
    for _, ids in ordered:
        min(folds, key=len).extend(ids)
    if set().union(*map(set, folds)) != set(data.train) or sum(map(len, folds)) != len(data.train):
        raise ValueError('Fold grouping repeats or omits a physical training object.')
    return [(np.setdiff1d(data.train, held), np.array(sorted(held))) for held in folds]


def pretrained_inputs(assets, data, device):
    features = []
    for file, blocks in (('imagenet-crop.npy', (768, 512)), ('spatial-texture.npy', (1280,))):
        array = np.load(assets / file, allow_pickle=False)
        if array.shape[:2] != (len(data.objects), VIEWS):
            raise ValueError('The frozen appearance cache has unexpected object or view dimensions.')
        tensor = torch.as_tensor(array, device=device)
        features.extend(F.normalize(block, dim=-1) * block.shape[-1] ** .5 for block in tensor.split(blocks, -1))
    return torch.cat(features, -1)


def fit_regressor(folder, feature, outline, mass, train, held, pairs, plan, steps, settings):
    # The estimator uses independently frozen RGB features. Stats below see only fitted groups.
    mean, spread = mean_and_std(outline[train])
    input_features = torch.cat((feature, ((outline - mean) / spread).clamp(-5, 5)), -1).flatten(0, 1)
    y = torch.as_tensor(mass, device=feature.device).log()
    scale = 1.5 * outline[..., 0]
    center = (y[train] - scale[train].mean(1)).median()
    offset = (scale + center).flatten()
    normalizer = float(mass[train].mean())
    seed_everything(settings['seed'])
    net = nn.Sequential(nn.Linear(input_features.shape[-1], 144), nn.LayerNorm(144), nn.GELU(), nn.Dropout(.20),
                        nn.Linear(144, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(.12), nn.Linear(64, 1)).to(feature.device)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    checkpoint = folder / 'model.pt'
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['configuration_fingerprint'] != fingerprint(settings):
            raise ValueError(f'Existing fold model has another configuration: {folder}.')
        net.load_state_dict(state['model'])
        return predict_views(net, input_features, offset, held)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LR, epochs=len(plan), steps_per_epoch=steps, pct_start=.15)
    history = []
    for frame, matches in plan:
        net.train()
        sums = torch.zeros(2, device=feature.device)
        for step, start in enumerate(range(0, len(frame), BATCH)):
            count = len(frame[start:start + BATCH])
            sample = torch.as_tensor(np.concatenate((frame[start:start + BATCH], matches[step].flatten())), device=feature.device)
            logs = predict(net, input_features, offset, sample)
            correct = y[sample // VIEWS]
            absolute = F.smooth_l1_loss(logs[:count], correct[:count], beta=.20)
            a, b = logs[count:], correct[count:]
            if settings['arm'] == 'gram_difference':
                a, b = a.exp() / normalizer, b.exp() / normalizer
            gap = F.smooth_l1_loss(a[1::2] - a[::2], b[1::2] - b[::2], beta=.20)
            loss = absolute + (PAIR_WEIGHT if settings['arm'] != 'absolute' else 0.) * gap
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            sums += torch.stack((absolute.detach(), gap.detach()))
        history.append({'epoch': len(history) + 1, 'point_loss': float(sums[0] / steps), 'pair_loss': float(sums[1] / steps)})
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / 'history.json', history)
    atomic_checkpoint(checkpoint, {'model': net.state_dict(), 'configuration': settings,
                                   'configuration_fingerprint': fingerprint(settings), 'mean': mean.cpu(), 'spread': spread.cpu(),
                                   'area_intercept': float(center), 'training_mean_mass_g': normalizer,
                                   'training_pairs': len(pairs)})
    return predict_views(net, input_features, offset, held)


def held_metrics(values, data, mass, pairs, cutoff):
    low = np.array([row['low_index'] for row in pairs])
    high = np.array([row['high_index'] for row in pairs])
    difference = values[high, :, None] - values[low, None, :]
    true = mass[high] - mass[low]
    error = abs(difference - true[:, None, None])
    order = (difference > 0).mean((1, 2)) + .5 * (difference == 0).mean((1, 2))
    crossing = np.array([row['crosses_large_portion_cutoff'] for row in pairs])
    weight_error = abs(values[data.train] - mass[data.train, None]).mean(1)
    equivalent = weight_error * data.targets[data.train, 1] / mass[data.train]
    large = mass[data.train] >= cutoff
    return {'held_weight_mae_g': float(weight_error.mean()), 'held_energy_equivalent_mae_kcal': float(equivalent.mean()),
            'large_portion_energy_equivalent_mae_kcal': float(equivalent[large].mean()),
            'pair_order_fraction': float(order.mean()), 'weight_gap_mae_g': float(error.mean()),
            'crossing_pair_gap_mae_g': float(error[crossing].mean())}


def development_recheck(args, data, inputs, mass, pairs, cutoff, method, base_config):
    reference, _, density = load_reference(data)
    expected = mass.copy()
    expected[data.val] = training_mass(replace(data, train=data.val))[data.val]
    results = []
    seeds = [SCREEN_SEED]
    for seed in seeds:
        plan, steps, order = training_plan(data.train, pairs, seed, args.epochs)
        for arm in ('absolute', method):
            folder = args.output / 'pretrained-recheck' / f'seed-{seed}' / arm
            config = {**base_config, 'seed': seed, 'arm': arm, 'training_plan_sha256': order, 'fit': 'original_all_training_objects'}
            grams = fit_regressor(folder, *inputs, mass, data.train, data.val, pairs, plan, steps, config)
            predicted = np.stack((reference[..., 0], grams * density), -1)
            info = validation_summary(data, predicted, grams, expected, cutoff)
            ledger = folder / 'validation-rgb-predictions.csv'
            save_predictions(ledger, data, predicted, data.val)
            weight_ledger(folder / 'validation-weight-predictions.csv', data, grams, expected)
            results.append({'seed': seed, 'arm': arm, 'validation': info, 'ledger': str(ledger.relative_to(args.output)),
                            'ledger_sha256': sha256(ledger), 'model_sha256': sha256(folder / 'model.pt')})
            print(f"Frozen-pretrained {arm}, seed {seed}: score {info['selection_score']:.8f}, "
                  f"energy {info['energy_mae_kcal']:.3f}.", flush=True)
        if seed == SCREEN_SEED and any(row['validation']['selection_score'] <= GATE for row in results):
            atomic_json(args.output / 'pretrained-seed7-gate.json', {'score': min(r['validation']['selection_score'] for r in results),
                        'threshold': GATE, 'passed': True, 'replication_seeds': [13, 2023]})
            seeds.extend((13, 2023))
    return results


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mass = training_mass(data)
    pairs, groups, cutoff = training_pairs(data, mass)
    outline = torch.as_tensor(foreground_cache(data, REFERENCE), device=device)
    appearance = pretrained_inputs(args.assets, data, device)
    config = {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint,
              'epochs': args.epochs, 'pair_coefficient': PAIR_WEIGHT, 'max_lr': LR, 'source_sha256': sha256(Path(__file__)),
              'training_source_sha256': sha256(Path(__file__).with_name('metafood3d_v2_portion_difference.py')),
              'assets_sha256': {name: sha256(args.assets / name) for name in ('imagenet-crop.npy', 'spatial-texture.npy')}}
    output = args.output / 'held-food-code'
    output.mkdir(parents=True, exist_ok=True)
    estimates = {arm: np.zeros((len(data.objects), VIEWS), np.float32) for arm in ARMS}
    folds = []
    for count, (train, held) in enumerate(held_groups(data, groups), 1):
        allowed = set(train)
        matched = [p for p in pairs if p['low_index'] in allowed and p['high_index'] in allowed]
        plan, steps, order = training_plan(train, matched, SCREEN_SEED, args.epochs)
        folds.append({'fold': count, 'held_objects': held.tolist(), 'training_pairs': len(matched), 'updates_per_epoch': steps})
        for arm in ARMS:
            settings = {**config, 'arm': arm, 'fold': count, 'train_plan_sha256': order, 'held_objects': held.tolist()}
            target = output / f'fold-{count}' / arm
            estimates[arm][held] = fit_regressor(target, appearance, outline, mass, train, held, matched, plan, steps, settings)
            print(f'Held-food-code fold {count}/5 {arm} complete.', flush=True)
    fold_ids = {obj: k for k, f in enumerate(folds) for obj in f['held_objects']}
    if any(fold_ids[row['low_index']] != fold_ids[row['high_index']] for row in pairs):
        raise ValueError('Both endpoints must be held out of the same fit for comparison.')
    results = {name: held_metrics(values, data, mass, pairs, cutoff) for name, values in estimates.items()}
    atomic_json(output / 'held-results.json', {'seed': SCREEN_SEED, 'stages': results, 'source': config, 'folds': folds,
                'same_food_code_pairs': len(pairs), 'training_objects': len(data.train)})
    np.savez_compressed(output / 'held-weight-predictions.npz', train_objects=data.train,
                        **{name: values[data.train] for name, values in estimates.items()})
    selected = min(ARMS, key=lambda name: results[name]['held_energy_equivalent_mae_kcal'])
    print(f'Held-food-code results: {results}.', flush=True)
    confirmation = []
    if selected != 'absolute':
        confirmation = development_recheck(args, data, (appearance, outline), mass, pairs, cutoff, selected, config)
    atomic_json(args.output / 'pretrained-recheck.json', {'seed': SCREEN_SEED, 'training_fold_selected_arm': selected,
                'selection_measure': 'held_energy_equivalent_mae_kcal', 'development_rechecks': confirmation})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error('Use at least two epochs.')
    run(args)
