"""Fit matched CAFSD transfer classifiers with training-only nutrition targeting."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under25 import ASSETS, PREPARED, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30 import mean_and_std
from . import metafood3d_v2_under25_transfer as transfer


OUTPUT = Path('research/portionnet/metafood3d-v2-focused-cafsd-v1')
SCRATCH = Path('.cache/metafood3d-v2-focused-cafsd')
ARMS = ('metafood_only', 'uniform_cafsd', 'focused_cafsd', 'focused_energy_cost')
CAFSD_CAP = 160
EPOCHS = 18
LOCAL_BATCH = 128
EXTERNAL_BATCH = 64
TEMPERATURE = 1.2
EXTERNAL_LOSS = .28
COST_LOSS = .22


def balanced_embedding(raw, fitted):
    result = []
    for part in raw.split((768, 512), dim=-1):
        result.append(F.normalize(part - part[fitted].mean((0, 1)), dim=-1))
    return torch.cat(result, dim=-1) / 2 ** .5


def nutrient_cost(study, fitted):
    labels = study.data.classes[fitted]
    density = study.data.targets[fitted, 1] / study.labels_g[fitted]
    outcome = np.full(len(study.data.labels), float(np.median(density)), dtype=np.float32)
    for c in np.unique(labels):
        outcome[c] = np.median(density[labels == c])
    grams = study.labels_g[fitted]
    normal = study.data.targets[fitted, 1].mean()
    absolute = np.abs(density[:, None] - outcome[None, :]) * grams[:, None] / normal
    relative = np.abs(np.log(density[:, None]) - np.log(outcome[None, :]))
    return study.tensor((absolute + .18 * relative).clip(0., 3.)), outcome


@torch.no_grad()
def focus_classes(study, raw, fitted, external_targets, cost, median_density):
    """Leave each object out of its own RGB prototype search."""
    data = study.data
    x = balanced_embedding(raw, fitted)[fitted]
    anchors = F.normalize(x.mean(1), dim=-1)
    sim = x @ anchors.T
    diagonal = torch.arange(len(anchors), device=raw.device)
    sim[diagonal, :, diagonal] = -torch.inf
    nearest = sim.argmax(-1).cpu().numpy()
    actual_class = data.classes[fitted]
    predicted_class = actual_class[nearest]
    mismatch = predicted_class != actual_class[:, None]
    cost_values = cost.cpu().numpy()[np.arange(len(fitted))[:, None], predicted_class] * mismatch
    class_count = np.bincount(actual_class, minlength=len(data.labels))
    pair_costs = np.zeros((len(data.labels), len(data.labels)), dtype=np.float64)
    np.add.at(pair_costs, (np.repeat(actual_class, VIEWS), predicted_class.ravel()),
              (cost_values / class_count[actual_class, None] / VIEWS).ravel())
    class_risk = pair_costs.sum(1) + .4 * pair_costs.sum(0)
    eligible = sorted(set(external_targets) & set(actual_class))
    by_risk = sorted(eligible, key=lambda c: (-class_risk[c], c))
    costly = by_risk[:12]
    remaining = sorted((c for c in eligible if c not in costly), key=lambda c: (-median_density[c], c))
    dense = remaining[:4]
    info = {'risky_classes': [data.labels[c] for c in costly], 'high_density_classes': [data.labels[c] for c in dense],
            'nn_training_retrieval_accuracy': float((~mismatch).mean()),
            'classes': [{'class': data.labels[c], 'calorie_risk': float(class_risk[c]),
                         'median_kcal_per_g': float(median_density[c]), 'fitted_objects': int(class_count[c]),
                         'highest_cost_confusion': data.labels[int(pair_costs[c].argmax())] if pair_costs[c].sum() else None}
                        for c in by_risk]}
    return costly + dense, info


def classifier(width, classes):
    return nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(.22), nn.Linear(192, classes))


def train_model(study, name, fitted, held, raw, external, labels, focus, cost, epochs):
    seed_everything(SCREEN_SEED)
    data, device = study.data, raw.device
    center, sd = mean_and_std(raw[fitted])
    sd = sd.clamp_min(.015)
    val = ((raw[held] - center) / sd).clamp(-6., 6.)
    images = ((raw[fitted] - center) / sd).clamp(-6., 6.).flatten(0, 1)
    y = torch.as_tensor(data.classes[fitted], device=device).repeat_interleave(VIEWS)
    active = torch.bincount(y, minlength=len(data.labels)) > 0
    if not active[labels].all():
        raise ValueError('A training fold has no in-domain examples for an external class.')
    model = classifier(images.shape[-1], len(data.labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007, weight_decay=.04)
    order = torch.Generator(device=device).manual_seed(SCREEN_SEED)
    other_order = torch.Generator(device=device).manual_seed(SCREEN_SEED)
    counts = torch.bincount(labels, minlength=len(data.labels))
    selected = torch.isin(labels, torch.as_tensor(focus, device=device))
    uniform = torch.full((len(labels),), 1 / len(labels), device=device)
    boosting = selected.float() / counts[labels]
    weights = .50 * uniform + .50 * boosting / boosting.sum() if name.startswith('focused') else uniform
    totals = torch.zeros(len(data.labels), device=device, dtype=torch.long)
    trace = []
    presentations = len(images)
    for epoch in range(1, epochs + 1):
        model.train()
        running = torch.zeros(3, device=device)
        for batch in torch.randperm(presentations, device=device, generator=order).split(LOCAL_BATCH):
            subset = torch.multinomial(weights, EXTERNAL_BATCH, replacement=True, generator=other_order)
            # The same tensor shapes and dropout calls keep stochastic work matched.
            local, aux = model(torch.cat((images[batch], external[subset]))).split((len(batch), EXTERNAL_BATCH))
            ce = F.cross_entropy(local, y[batch], label_smoothing=.055)
            extra = F.cross_entropy(aux, labels[subset], label_smoothing=.055)
            expected_cost = (local.softmax(-1) * cost[batch // VIEWS]).sum(1).mean()
            loss = ce + (EXTERNAL_LOSS if name != 'metafood_only' else 0.) * extra
            if name == 'focused_energy_cost':
                loss = loss + COST_LOSS * expected_cost
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if name != 'metafood_only':
                totals += torch.bincount(labels[subset], minlength=len(data.labels))
            running += torch.stack((ce.detach(), extra.detach(), expected_cost.detach())) * len(batch)
        local_loss, ext_loss, energy_risk = (running / presentations).tolist()
        trace.append({'epoch': epoch, 'metafood_ce': local_loss, 'external_ce': ext_loss, 'energy_cost': energy_risk})
    model.eval()
    with torch.inference_mode():
        probability = (model(val).masked_fill(~active, -torch.inf) / TEMPERATURE).softmax(-1)
    state = {'head': model.state_dict(), 'in_domain_center': center.cpu(), 'in_domain_scale': sd.cpu(),
             'seed': SCREEN_SEED, 'arm': name, 'temperature': TEMPERATURE}
    exposure = {data.labels[i]: int(v) for i, v in enumerate(totals.cpu().tolist()) if v}
    signals = {'history': trace, 'external_training_draws': sum(exposure.values()), 'external_draws_by_class': exposure,
               'focused_class_draws': sum(exposure.get(data.labels[i], 0) for i in focus)}
    return probability.cpu().numpy(), state, signals


def fit_partition(study, args, raw, external, index, fitted, held):
    cost, densities = nutrient_cost(study, fitted)
    focus, diagnostics = focus_classes(study, raw, fitted, index.cpu().tolist(), cost, densities)
    fitted_models, scores, ledger = {}, {}, {}
    for name in ARMS:
        scores[name], fitted_models[name], ledger[name] = train_model(
            study, name, fitted, held, raw, external, index, focus, cost, args.epochs)
    return fitted_models, scores, {'focus': diagnostics, 'arms': ledger}


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(SCREEN_SEED)
    data = study.data
    input_path = args.assets / 'imagenet-crop.npy'
    raw = study.tensor(np.load(input_path, allow_pickle=False))
    # Reuse the original CAFSD loader with a larger, uniformly capped source bank.
    with patch.object(transfer, 'MAX_PER_CLASS', CAFSD_CAP):
        ext, target, source = transfer.external_embeddings(study, args)
    external = study.tensor(ext)
    external_center = external.mean(0)
    spread = external.std(0, unbiased=False).clamp_min(.015)
    external = ((external - external_center) / spread).clamp(-6., 6.)
    ext_y = torch.as_tensor(target, device=study.device)
    folder = args.output / 'classification'
    folder.mkdir(parents=True, exist_ok=True)
    save_csv(folder / 'cafsd-training-crops.csv', source['records'])
    objective = {name: np.zeros((len(data.objects), VIEWS, len(data.labels)), dtype=np.float32) for name in ARMS}
    held_history = []
    for fold, (train, query) in enumerate(data.folds(SCREEN_SEED), 1):
        _, probabilities, stats = fit_partition(study, args, raw, external, ext_y, train, query)
        for arm in ARMS:
            objective[arm][query] = probabilities[arm]
        held_history.append({'fold': fold, 'held': query.tolist(), 'focus': stats['focus'],
                             'training_last_epoch': {name: value['history'][-1] for name, value in stats['arms'].items()}})
        print(f'All four classifier arms finished grouped fold {fold}/5 ({len(query)} held objects).', flush=True)
    models, probabilities, stats = fit_partition(study, args, raw, external, ext_y, data.train, data.val)
    print(f"CAFSD bank: {len(target)} training crops, {len(set(target))} classes. "
          f"Priority classes: {', '.join(stats['focus']['risky_classes'] + stats['focus']['high_density_classes'])}.",
          flush=True)
    files = {}
    for arm, values in models.items():
        path = folder / f'{arm}.pt'
        values['external_center'] = external_center.cpu()
        values['external_scale'] = spread.cpu()
        atomic_checkpoint(path, values)
        files[arm] = sha256(path)
        out = objective[arm][data.train]
        truth = data.classes[data.train, None]
        stats['arms'][arm]['training_oof_top1'] = float((out.argmax(-1) == truth).mean())
        print(f"{arm}: training OOF top1 {stats['arms'][arm]['training_oof_top1']:.3%}.", flush=True)
    ledger = folder / 'probabilities.npz'
    np.savez_compressed(ledger, train_objects=data.train, development_objects=data.val,
                        **{f'{arm}_train': objective[arm][data.train] for arm in ARMS},
                        **{f'{arm}_dev': probabilities[arm] for arm in ARMS})
    numbers = Counter(map(int, target))
    atomic_json(folder / 'results.json',
                {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint, 'protocol_source_sha256': sha256(Path(__file__)),
                 'rgb_embedding_sha256': sha256(input_path), 'oof_and_development_probabilities_sha256': sha256(ledger),
                 'crop_index_sha256': sha256(folder / 'cafsd-training-crops.csv'), 'external_source': source['protocol'],
                 'external_embedding_sha256': source['cache_sha256'], 'external_crops': len(target),
                 'external_labels': {data.labels[i]: v for i, v in sorted(numbers.items())}, 'folds': held_history,
                 'epochs': args.epochs, 'arms': stats['arms'], 'focus': stats['focus'], 'checkpoint_sha256': files,
                 'historical_test_inference_runs': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--scratch', type=Path, default=SCRATCH)
    parser.add_argument('--external', type=Path, default=transfer.CAFSD)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
