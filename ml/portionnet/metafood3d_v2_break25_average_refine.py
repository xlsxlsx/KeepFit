"""Adapt the seed-7 averaged encoder with a separate energy-density objective."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, objective, training_batches, view_ids
from .metafood3d_v2_break25_dense import evaluate
from .metafood3d_v2_break25_depth_readout import INCUMBENT, candidates
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_break25_seeds import original_protocol, setup_model
from .metafood3d_v2_break25_weight_average import OUTPUT as AVERAGE, GROUPS, compatible_state, mean_state
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-average-refine-v1')
REFERENCE_RECIPE = 'four-full-frame--encoder-only--factor_quarter_current'


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    device = torch.device('cuda')
    data = Development.load(PREPARED)
    train, dev = (torch.as_tensor(i, device=device) for i in (data.train, data.val))
    truth = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    label = torch.as_tensor(data.classes, device=device)
    means = truth[train].mean(0)
    original, _ = original_protocol('dense')
    model, _, (depth, support) = setup_model(data, 'dense', 7, original, train, label, truth, device)
    names = GROUPS['four-full-frame']
    values = [compatible_state(name, model.state_dict()) for name in names]
    source = {key: meta for key, (_, meta) in zip(names, values, strict=True)}
    states = [weight for weight, _ in values]
    model.load_state_dict(mean_state(states, anchor=states[-1]))
    del states, values
    historical = reference_predictions(data, 'previous_plus_mesh_delta')
    incumbent = open_ledger(INCUMBENT, data)
    anchor_result = read_json(AVERAGE / 'results.json')['candidates'][REFERENCE_RECIPE]
    anchor_path = AVERAGE / f'{REFERENCE_RECIPE}.csv'
    if anchor_result['ledger_sha256'] != sha256(anchor_path):
        raise ValueError('The averaged encoder reference changed.')
    anchor = open_ledger(anchor_path, data)
    indices = view_ids(dev)
    initial = .25 * evaluate(model, indices, len(dev))['factor'] + .75 * incumbent
    if not np.allclose(anchor, initial, rtol=1e-7, atol=.001):
        raise ValueError('The averaged encoder failed to replay before continuation.')
    model.encoder.requires_grad_(False)
    if args.arm == 'last-block':
        model.encoder.blocks[-1:].requires_grad_(True)
        model.encoder.norm.requires_grad_(True)
    model.depth.requires_grad_(False)
    params = [{'params': list(model.regressor.parameters()), 'lr': .000085}]
    if args.arm == 'last-block':
        params.append({'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': .0000025})
    schedule_base = torch.optim.AdamW(params, weight_decay=.045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(schedule_base, args.epochs, eta_min=.000001)
    out = args.output / args.arm
    out.mkdir(parents=True, exist_ok=True)
    config = {'dataset': data.fingerprint, 'seed': 7, 'arm': args.arm, 'source_sha256': sha256(Path(__file__)),
              'train_objects': len(train), 'dev_objects': len(dev), 'test_evaluations': 0, 'images_per_prediction': 1,
              'epochs': args.epochs, 'sources': source, 'starting_score': metrics(data, initial, data.val),
              'reference_sha256': sha256(INCUMBENT), 'averaged_ledger_sha256': sha256(anchor_path)}
    atomic_json(out / 'protocol.json', config)
    history = []
    top = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        aggregate = 0.
        for sample in training_batches(train, 3, 16):
            parts = sample // VIEWS
            y = truth[parts].clamp_min(.0001)
            log_y = y.log()
            labels, amount, visual_depth = model(sample)
            old_loss = objective(labels, amount, y, label[parts], means, .8, 3)
            energy = F.smooth_l1_loss(amount[:, (1, 4)].exp() / means[1], y[:, 1:2].expand(-1, 2) / means[1], beta=.06)
            concentration = F.smooth_l1_loss(amount[:, 1] - amount[:, 0], log_y[:, 1] - log_y[:, 0], beta=.22)
            density = F.smooth_l1_loss(amount[:, 3], log_y[:, 1] - log_y[:, 2], beta=.22)
            w = support[sample]
            depth_error = (F.smooth_l1_loss(visual_depth, depth[sample], beta=.3, reduction='none') * w).sum() / w.sum().clamp_min(1.)
            loss = old_loss + .52 * energy + .22 * concentration + .20 * density + .10 * depth_error
            schedule_base.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 3., error_if_nonfinite=True)
            schedule_base.step()
            aggregate += loss.item() * len(sample)
        schedule.step()
        raw = evaluate(model, indices, len(dev))
        estimates = candidates(raw, historical, incumbent)
        for name, value in raw.items():
            estimates[f'{name}_quarter_averaged'] = .25 * value + .75 * anchor
        scores = {key: metrics(data, p, data.val) for key, p in estimates.items()}
        choice = min(scores, key=lambda x: scores[x]['selection_score'])
        score = scores[choice]['selection_score']
        row = {'epoch': epoch, 'train_loss': aggregate / (len(train) * 3), 'best_recipe': choice, 'metrics': scores}
        history.append(row)
        if score < top:
            top = score
            p, q = out / 'best.pt', out / 'best-predictions.csv'
            atomic_checkpoint(p, {'model': model.state_dict(), 'record': row, 'protocol': config})
            save_predictions(q, data, estimates[choice], data.val)
            atomic_json(out / 'best.json', {**row, 'ledger_sha256': sha256(q), 'checkpoint_sha256': sha256(p)})
        atomic_json(out / 'history.json', history)
        print(f'{args.arm} averaged refinement e{epoch}/{args.epochs} {score:.3%}, best={top:.3%}, {choice}', flush=True)
        if top <= GATE:
            break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--arm', required=True, choices=('head-only', 'last-block'))
    parser.add_argument('--epochs', type=int, default=12)
    run(parser.parse_args())
