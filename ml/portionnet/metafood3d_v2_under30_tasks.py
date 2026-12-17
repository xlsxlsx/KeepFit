"""Test task-specific prediction heads on the frozen, fully tuned crop representation."""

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
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import group_pairs, training_mass
from .metafood3d_v2_under30_rebalance import crop_embeddings
from .metafood3d_v2_validation import read_ledger
from .metafood3d_v2_under30_rgb import ASSETS


def open_predictions(path, data):
    with path.open(encoding='utf-8', newline='') as file:
        return read_ledger(file, data)


def fit_task(args, data, unpacked, state, baseline, branch, device, digest):
    rgb, outline, target, labels = unpacked
    seed_everything(SCREEN_SEED)
    main = torch.as_tensor(data.train, device=device)
    query = torch.as_tensor(data.val, device=device)
    indices = (query[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    head = PortionExperts(state['shape_mean'], state['shape_std'], state['prior'], 0.).to(device)
    head.load_state_dict(state)
    if branch == 0:
        for module in (head.semantic, head.category, head.density):
            module.requires_grad_(False)
    avg = target[main].mean(0)[branch]
    optimizer = torch.optim.AdamW((p for p in head.parameters() if p.requires_grad), lr=.0002, weight_decay=.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .0002, epochs=args.epochs,
                                                   steps_per_epoch=(len(main) * VIEWS + 127) // 128, pct_start=.15)
    arm = 'volume_only_rebalance' if branch == 0 else 'energy_only_rebalance'
    path = args.output / 'runs' / arm
    path.mkdir(parents=True, exist_ok=True)
    config = {'seed': SCREEN_SEED, 'stage': arm, 'epochs': args.epochs, 'parent_sha256': digest,
              'dataset_fingerprint': data.fingerprint, 'source_sha256': sha256(Path(__file__))}
    atomic_json(path / 'config.json', config)
    best = float('inf')
    history, selected = [], None
    for epoch in range(1, args.epochs + 1):
        head.train()
        if branch == 0:
            head.semantic.eval()
        for ids in group_pairs(main).split(128):
            objects = ids // VIEWS
            logits, values = head(rgb[ids], outline[ids])
            actual = target[objects]
            log_error = F.smooth_l1_loss(values[:, branch], actual[:, branch].log(), beta=.25)
            raw_error = (values[:, branch].exp() - actual[:, branch]) / avg
            cost = log_error + .65 * F.smooth_l1_loss(raw_error, torch.zeros_like(raw_error), beta=.035)
            if branch == 1:
                nutrition = torch.stack([actual[:, 2].log(), (actual[:, 1] / actual[:, 2]).log()], -1)
                cost = cost + .35 * F.smooth_l1_loss(values[:, 2:], nutrition, beta=.25)
                cost += .30 * F.cross_entropy(logits, labels[objects], label_smoothing=.05)
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        head.eval()
        with torch.inference_mode():
            _, logs = head(rgb[indices], outline[indices])
            pred = logs[:, branch].exp().reshape(len(data.val), VIEWS).cpu().numpy()
        pair = baseline.copy()
        pair[..., branch] = pred
        result = metrics(data, pair, data.val)
        entry = {'epoch': epoch, 'validation': result, 'updates': schedule.last_epoch}
        history.append(entry)
        score = result['selection_score']
        if score < best:
            best, selected = score, pair
            atomic_checkpoint(path / 'best.pt', {'head': head.state_dict(), 'config': config, 'best': entry})
        if epoch == 1 or epoch % 4 == 0:
            print(f'{arm} epoch {epoch}/{args.epochs} score {score:.6f}, best {best:.6f}.', flush=True)
    save_predictions(path / 'validation-rgb-predictions.csv', data, selected, data.val)
    atomic_json(path / 'history.json', history)
    best_entry = min(history, key=lambda entry: entry['validation']['selection_score'])
    record = {'arm': arm, 'seed': SCREEN_SEED, 'validation': best_entry['validation'], 'best_epoch': best_entry['epoch'],
              'best_checkpoint_sha256': sha256(path / 'best.pt')}
    atomic_json(path / 'summary.json', record)
    return record, selected[..., branch]


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    source = args.output / 'runs/spatial_crop_full_tune/best.pt'
    path = source.with_name('summary.json')
    digest = sha256(source)
    if digest != read_json(path)['best_checkpoint_sha256']:
        raise ValueError('Unexpected full crop weights.')
    model = torch.load(source, map_location='cpu', weights_only=True)
    crop, full = crop_embeddings(args, data, device, args.output / 'spatial-projection.pt', model['encoder'])
    rgb = unit_chunks(torch.cat([crop, full], -1))
    outline = torch.as_tensor(foreground_cache(data, args.output), device=device).flatten(0, 1)
    target = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device).clamp_min(1e-6)
    labels = torch.as_tensor(data.classes, device=device)
    base = open_predictions(source.with_name('validation-rgb-predictions.csv'), data)
    results = []
    for source_name, pair_name in (('deeper_scale_head', 'scale_and_full_energy'),
                                   ('texture_pooling', 'texture_volume_and_full_energy')):
        volume_path = args.output / 'runs' / source_name / 'validation-rgb-predictions.csv'
        fixed_volume = open_predictions(volume_path, data)
        mixed = np.stack((fixed_volume[..., 0], base[..., 1]), -1)
        paired_path = args.output / 'runs' / pair_name
        paired_path.mkdir(parents=True, exist_ok=True)
        save_predictions(paired_path / 'validation-rgb-predictions.csv', data, mixed, data.val)
        results.append({'arm': pair_name, 'validation': metrics(data, mixed, data.val),
                        'volume_source_sha256': sha256(volume_path),
                        'energy_source_sha256': sha256(source.with_name('validation-rgb-predictions.csv'))})
    parts = []
    if all(record['validation']['selection_score'] > GATE for record in results):
        for j in range(2):
            row, task_output = fit_task(args, data, (rgb, outline, target, labels), model['head'], base, j, device, digest)
            results.append(row)
            parts.append(task_output)
            if row['validation']['selection_score'] <= GATE:
                break
    if len(parts) == 2:
        pair_path = args.output / 'runs/independent_task_heads'
        pair_path.mkdir(parents=True, exist_ok=True)
        output = np.stack(parts, -1)
        save_predictions(pair_path / 'validation-rgb-predictions.csv', data, output, data.val)
        results.append({'arm': pair_path.name, 'validation': metrics(data, output, data.val)})
    atomic_json(args.output / 'tasks-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': results,
                 'dataset_fingerprint': data.fingerprint, 'full_encoder_sha256': digest})
    for result in results:
        print(f"{result['arm']} score {result['validation']['selection_score']:.6f}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
