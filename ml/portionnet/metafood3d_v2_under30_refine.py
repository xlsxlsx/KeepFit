"""Refine the crop-and-scale expert against the physical validation objective."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS, foreground_cache
from .metafood3d_v2_under30 import mean_and_std, save_predictions
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import evaluate, group_pairs, loss, training_mass
from .metafood3d_v2_under30_rgb import ASSETS


def feature_inputs(data, assets, device, saved_projection):
    source = assets / 'sam-crop.npy'
    sam = torch.as_tensor(np.load(source, allow_pickle=False), device=device)
    if saved_projection.exists():
        state = torch.load(saved_projection, map_location=device, weights_only=True)
        if state['dataset_fingerprint'] != data.fingerprint or state['sam_sha256'] != sha256(source):
            raise ValueError('Spatial projection input changed.')
        mean, std, basis = state['mean'], state['std'], state['basis']
    else:
        mean, std = mean_and_std(sam[data.train])
        train_sam = ((sam - mean) / std)[data.train].flatten(0, 1)
        _, components = torch.linalg.eigh(train_sam.T @ train_sam / len(train_sam))
        basis = components[:, -512:].contiguous()
        atomic_checkpoint(saved_projection, {'dataset_fingerprint': data.fingerprint, 'sam_sha256': sha256(source),
                                             'mean': mean.cpu(), 'std': std.cpu(), 'basis': basis.cpu()})
    crop = torch.as_tensor(np.load(assets / 'imagenet-crop.npy', allow_pickle=False), device=device)
    full = torch.as_tensor(np.load(assets / 'imagenet-full.npy', allow_pickle=False), device=device)
    appearance = torch.cat([crop[..., :768], (sam - mean) / std @ basis], -1)
    return appearance.flatten(0, 1), full.flatten(0, 1)


def physical_terms(prediction, targets, scales):
    v, energy, mass, density = prediction.exp().unbind(-1)
    v_goal, e_goal, m_goal = targets.unbind(-1)
    d_goal = e_goal / m_goal
    aligned = torch.stack([(v - v_goal) / scales[0], (energy - e_goal) / scales[1]], -1)
    factor_error = torch.stack([(mass - m_goal) * d_goal, (density - d_goal) * m_goal], -1) / scales[1]
    primary = F.smooth_l1_loss(aligned, torch.zeros_like(aligned), beta=.035)
    components = F.smooth_l1_loss(factor_error, torch.zeros_like(factor_error), beta=.035)
    return primary + .2 * components


def run(args):
    torch.set_num_threads(4)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    crop, full = feature_inputs(data, args.assets, device, args.output / 'spatial-projection.pt')
    embedding = unit_chunks(torch.cat([crop, full], -1))
    labels = torch.as_tensor(data.classes, device=device)
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device).flatten(0, 1)
    raw_targets = np.column_stack((data.targets, training_mass(data)))
    targets = torch.as_tensor(raw_targets, device=device).clamp_min(1e-6)
    scales = targets[data.train].mean(0)[:2]
    training = torch.as_tensor(data.train, device=device)
    query = torch.as_tensor(data.val, device=device)
    view_ids = (query[:, None] * VIEWS + torch.arange(VIEWS, device=device)).flatten()
    parent = args.output / 'runs/spatial_and_vit_crop/best.pt'
    summary = read_json(parent.with_name('summary.json'))
    checkpoint = torch.load(parent, map_location='cpu', weights_only=True)
    if summary['best_checkpoint_sha256'] != sha256(parent):
        raise ValueError('Spatial baseline state changed.')
    originals = checkpoint['head']
    records = []
    for weight in (.40, 1.00):
        seed_everything(SCREEN_SEED)
        model = PortionExperts(originals['shape_mean'], originals['shape_std'], originals['prior'], 0.).to(device)
        model.load_state_dict(originals)
        initial, initial_prediction = evaluate(data, model, None, crop, full, shape, view_ids, labels, 128)
        if abs(initial['selection_score'] - summary['validation']['selection_score']) > 2e-6:
            raise ValueError('The spatial baseline does not replay after projection serialization.')
        arm = f'physical_refine_{weight:.2f}'
        path = args.output / 'runs' / arm
        path.mkdir(parents=True, exist_ok=True)
        lr = .00016
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.02)
        num_updates = (len(training) * VIEWS + 127) // 128
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, epochs=args.epochs, steps_per_epoch=num_updates,
                                                       pct_start=.2)
        history = []
        best_epoch, best, prediction = 0, initial, initial_prediction
        best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        config = {'seed': SCREEN_SEED, 'threshold': GATE, 'dataset_fingerprint': data.fingerprint,
                  'epochs': args.epochs, 'coefficient': weight, 'parent_sha256': summary['best_checkpoint_sha256'],
                  'projection_sha256': sha256(args.output / 'spatial-projection.pt'), 'source_sha256': sha256(Path(__file__))}
        atomic_json(path / 'config.json', config)
        for epoch in range(1, args.epochs + 1):
            model.train()
            seen = group_pairs(training)
            total = torch.zeros((), device=device)
            for indices in seen.split(128):
                objects = indices // VIEWS
                logits, logs = model(embedding[indices], shape[indices])
                y = targets[objects]
                error = loss(logits, logs, y, labels[objects]) + weight * physical_terms(logs, y, scales)
                optimizer.zero_grad(set_to_none=True)
                error.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                total += error.detach() * len(indices)
            result, actual = evaluate(data, model, None, crop, full, shape, view_ids, labels, 128)
            if result['selection_score'] < best['selection_score']:
                best_epoch, best, prediction = epoch, result, actual
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append({'epoch': epoch, 'validation': result, 'train_objective': float(total / len(seen)),
                            'updates': schedule.last_epoch})
            print(f"{arm} epoch {epoch}/{args.epochs} score {result['selection_score']:.6f}, "
                  f"best {best['selection_score']:.6f}.", flush=True)
        atomic_json(path / 'history.json', history)
        atomic_checkpoint(path / 'best.pt', {'head': best_weights, 'config': config, 'validation': best, 'epoch': best_epoch})
        save_predictions(path / 'validation-rgb-predictions.csv', data, prediction, data.val)
        result = {'arm': arm, 'seed': SCREEN_SEED, 'best_epoch': best_epoch, 'validation': best,
                  'best_checkpoint_sha256': sha256(path / 'best.pt')}
        atomic_json(path / 'summary.json', result)
        records.append(result)
        if best['selection_score'] <= GATE:
            break
    atomic_json(args.output / 'refine-results.json', {'seed': SCREEN_SEED, 'threshold': GATE, 'candidates': records})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--epochs', type=int, default=14)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive refinement budget.')
    run(args)
