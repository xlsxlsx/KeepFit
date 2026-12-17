"""Compare adaptive task weights and anchored relative energy on object-disjoint MetaFood3D."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_json, fingerprint, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_moge_capacity import rgb_inputs
from .metafood3d_v2_under30 import Development, GEOMETRY_DIM, VIEWS, save_predictions


OUTPUT = Path('research/portionnet/portionnet-deep-loss-v1')
SEEDS = (7, 13, 2023)
STEPS = (8, 12, 16, 20, 24)
INITIAL = (.25, .04, .06)
VIEWS_PER_EPOCH = 4
BATCH = 64
ARMS = tuple((balance, energy) for balance in ('fixed', 'gradnorm')
             for energy in ('log', 'physical', 'physical-relative'))


class Predictor(nn.Module):
    def __init__(self, features, classes):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(features, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.1),
                                    nn.Linear(160, 96), nn.GELU())
        self.category = nn.Linear(96, classes)
        self.volume = nn.Linear(96, 1)
        self.energy = nn.Linear(97, 1)

    def forward(self, rgb):
        image = self.shared(rgb)
        volume = 5. + self.volume(image)
        energy = 5. + self.energy(torch.cat([image, volume - 5.], -1))
        return self.category(image), torch.cat([volume, energy], -1).clamp(0., 9.35)


def distance(prediction, target):
    return F.l1_loss(prediction, target) + F.huber_loss(prediction, target, delta=.5)


def standardize(values):
    centered = values - values.mean()
    return centered / (centered.square().mean() + 1.e-3).sqrt()


def tasks(logits, prediction, target, label, scale, energy_loss):
    truth = target.log1p()
    classification = F.cross_entropy(logits, label, label_smoothing=.05)
    volume = distance(prediction[:, 0], truth[:, 0])
    energy = distance(prediction[:, 1], truth[:, 1])
    if energy_loss != 'log':
        energy = energy + .5 * distance(prediction[:, 1].expm1() / scale, target[:, 1] / scale)
    if energy_loss == 'physical-relative':
        energy = energy + .25 * distance(standardize(prediction[:, 1]), standardize(truth[:, 1]))
    return torch.stack([classification, volume, energy])


class AdaptiveWeights:
    def __init__(self):
        self.weights = nn.Parameter(torch.tensor(INITIAL))
        self.optimizer = torch.optim.Adam([self.weights], lr=.001)
        self.initial_losses = None

    def next(self, losses, shared):
        with torch.no_grad():
            fixed_for_step = self.weights.clone()
            if self.initial_losses is None:
                self.initial_losses = losses.detach().clamp_min(1.e-6)
            relative = losses.detach() / self.initial_losses
            relative /= relative.mean().clamp_min(1.e-6)
        norms = torch.stack([torch.autograd.grad(loss, shared, retain_graph=True)[0].norm().detach()
                             for loss in losses])
        weighted = self.weights * norms
        desired = weighted.detach().mean() * relative.pow(1.5)
        self.optimizer.zero_grad(set_to_none=True)
        F.l1_loss(weighted, desired, reduction='sum').backward()
        self.optimizer.step()
        with torch.no_grad():
            self.weights.clamp_(min=.0001)
            self.weights.mul_(sum(INITIAL) / self.weights.sum())
        return fixed_for_step


def normalized_features(data):
    raw, outline, digest = rgb_inputs(data)
    rng = np.random.default_rng(593)
    images = []
    for bank in raw:
        projection = rng.standard_normal((bank.shape[-1], 88), dtype=np.float32) / np.sqrt(88.)
        images.append(bank @ projection.astype(np.float32))
    images.append(outline[:, :, :GEOMETRY_DIM])
    ordered = np.concatenate(images, axis=-1).astype(np.float32, copy=False)
    return torch.from_numpy(ordered), digest, fingerprint(rng.bit_generator.state)


def batches(train, rng):
    selection = np.argsort(rng.random((len(train), VIEWS)), axis=-1)[:, :VIEWS_PER_EPOCH]
    rows = (train[:, None] * VIEWS + selection).ravel()
    rng.shuffle(rows)
    return torch.from_numpy(rows).split(BATCH)


@torch.no_grad()
def evaluation(model, features, ids):
    model.eval()
    selected = features[ids].flatten(0, 1)
    by_view = [model(rows) for rows in selected.split(256)]
    category = torch.cat([part[0].argmax(-1) for part in by_view]).reshape(len(ids), VIEWS)
    regression = torch.cat([part[1] for part in by_view]).expm1().reshape(len(ids), VIEWS, 2)
    return category.numpy(), regression.numpy()


def train_model(features, targets, classes, label_count, train, query, seed, arm, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    estimate = features[train].flatten(0, 1)
    features = ((features - estimate.mean(0)) / estimate.std(0).clamp_min(1.e-5)).clamp(-9., 9.)
    flat = features.flatten(0, 1)
    model = Predictor(features.shape[-1], label_count)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(STEPS), eta_min=.00015)
    scale = targets[train, 1].mean()
    weight_mode, energy_loss = arm
    weights = torch.tensor(INITIAL)
    adaptive = AdaptiveWeights() if weight_mode == 'gradnorm' else None
    output, history = [], []
    for epoch in range(1, max(steps) + 1):
        model.train()
        totals = torch.zeros(3)
        gradients_clipped = 0
        train_batches = batches(train, rng)
        for ids in train_batches:
            objects = ids // VIEWS
            logits, forecast = model(flat[ids])
            losses = tasks(logits, forecast, targets[objects], classes[objects], scale, energy_loss)
            weights = adaptive.next(losses, model.shared[4].weight) if adaptive is not None else weights
            totals += losses.detach() * len(ids)
            optimizer.zero_grad(set_to_none=True)
            (weights @ losses).backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            gradients_clipped += int(norm > 2.0)
            optimizer.step()
        schedule.step()
        record = {'epoch': epoch, 'losses': (totals / (len(train) * VIEWS_PER_EPOCH)).tolist(),
                  'weights': (adaptive.weights.detach() if adaptive is not None else weights).tolist(),
                  'clip_fraction': gradients_clipped / len(train_batches)}
        history.append(record)
        if epoch in steps:
            output.append(evaluation(model, features, query))
    return (np.stack([part[0] for part in output]), np.stack([part[1] for part in output]), history)


def masks(data, splits, query):
    targets, classes = data.targets, data.classes
    upper, lower = np.full((len(data.objects), 2), np.nan), np.full((len(data.objects), 2), np.nan)
    quartiles = np.full((len(data.objects), 2, 2), np.nan)
    for train, held in splits:
        if len(np.intersect1d(train, held)):
            raise ValueError('Training and evaluation specimens overlap.')
        quartiles[held] = np.quantile(targets[train], [.25, .75], axis=0)
        for label in np.unique(classes[held]):
            reference = train[classes[train] == label]
            rows = held[classes[held] == label]
            if len(reference):
                lower[rows], upper[rows] = targets[reference].min(0), targets[reference].max(0)
    truth = targets[query]
    return {'all': np.ones(truth.shape, bool), 'lower_quartile': truth <= quartiles[query, 0],
            'upper_quartile': truth >= quartiles[query, 1],
            'within_class_range': (truth >= lower[query]) & (truth <= upper[query]),
            'above_class_range': truth > upper[query]}


def summarize(data, classification, prediction, query, groups):
    truth = data.targets[query].astype(np.float64)
    error = prediction - truth[:, None]
    record = {'top1_pct': float(100. * (classification == data.classes[query, None]).mean()),
              'score_pct': float(100. * (np.abs(error).mean((0, 1)) / data.targets[data.train].mean(0)).mean())}
    for name, mask in groups.items():
        record[name] = []
        for feature in range(2):
            good = mask[:, feature]
            selected = error[good, :, feature]
            positive = truth[:, feature] > 0
            valid = good & positive
            record[name].append({'objects': int(good.sum()),
                                 'mae': float(np.abs(selected).mean()) if good.any() else None,
                                 'bias': float(selected.mean()) if good.any() else None,
                                 'mape_pct': float((100. * np.abs(error[valid, :, feature]) / truth[valid, feature, None]).mean())
                                 if valid.any() else None})
    return record


def paired(data, before, after, query, groups):
    truth = data.targets[query, None, :]
    delta = (np.abs(after - truth) - np.abs(before - truth)).mean((0, 2)).astype(np.float64)
    rng = np.random.default_rng(18)
    result = {}
    for group, subset in groups.items():
        result[group] = []
        for feature in range(2):
            individual = delta[subset[:, feature], feature]
            draw = rng.integers(0, len(individual), size=(4000, len(individual)))
            resampled = individual[draw].mean(1)
            result[group].append({'delta_mae': float(individual.mean()),
                                  '95_pct': np.quantile(resampled, [.025, .975]).tolist()})
    return result


def stored_fit(path, identity, features, targets, classes, count, fit, held, seed, arm, steps):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.with_suffix('.json').exists():
        record = read_json(path.with_suffix('.json'))
        if record['identity'] != identity or record['sha256'] != sha256(path):
            raise ValueError(f'Resume identity differs for {path}.')
        with np.load(path, allow_pickle=False) as stored:
            return stored['class'], stored['prediction'], record['history']
    outputs = train_model(features, targets, classes, count, fit, held, seed, arm, steps)
    np.savez_compressed(path, **{'class': outputs[0], 'prediction': outputs[1]})
    atomic_json(path.with_suffix('.json'), {'identity': identity, 'sha256': sha256(path), 'history': outputs[2]})
    return outputs


def run(output, seeds):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    data = Development.load(PREPARED)
    features, digest, projection = normalized_features(data)
    targets, classes = torch.from_numpy(data.targets), torch.from_numpy(data.classes)
    folds = data.folds(7)
    val_groups = masks(data, [(data.train, data.val)], data.val)
    oof_groups = masks(data, folds, data.train)
    config = {'source': sha256(__file__), 'dataset': data.fingerprint, 'rgb_features': digest,
              'projection_state': projection, 'seeds': list(seeds), 'epochs': list(STEPS), 'fold_seed': 7,
              'targets': ['volume_ml', 'energy_kcal'], 'test_evaluations': 0, 'initial_task_weights': list(INITIAL),
              'predictions_per_trial': 'single independent RGB at a time'}
    atomic_json(output / 'protocol.json', config)
    results, predictions, oofs = {}, {}, {}
    for arm in ARMS:
        name = '-'.join(arm)
        trials = []
        for seed in seeds:
            oof = np.full((len(STEPS), len(data.objects), VIEWS, 2), np.nan, dtype=np.float32)
            oof_class = np.full((len(STEPS), len(data.objects), VIEWS), -1, dtype=np.int16)
            for fold, (fit, held) in enumerate(folds, 1):
                stamp = fingerprint([config, arm, seed, fold, fit.tolist(), held.tolist()])
                category, estimate, _ = stored_fit(output / 'trials' / name / f'{seed}-fold-{fold}.npz', stamp,
                                                   features, targets, classes, len(data.labels), fit, held, seed + fold * 17,
                                                   arm, STEPS)
                oof[:, held], oof_class[:, held] = estimate, category
                print(f'{name} seed {seed} fold {fold} complete', flush=True)
            candidate = [summarize(data, category[data.train], estimate[data.train], data.train, oof_groups)
                         for category, estimate in zip(oof_class, oof, strict=True)]
            best = int(np.argmin([row['score_pct'] for row in candidate]))
            epoch = STEPS[best]
            stamp = fingerprint([config, arm, seed, epoch, data.train.tolist(), data.val.tolist()])
            cl, predict, history = stored_fit(output / 'trials' / name / f'{seed}-development.npz', stamp,
                                              features, targets, classes, len(data.labels), data.train, data.val, seed,
                                              arm, (epoch,))
            development = summarize(data, cl[0], predict[0], data.val, val_groups)
            trials.append({'seed': seed, 'epoch': epoch, 'train_oof': candidate[best], 'development': development,
                           'weights_at_epoch': history[-1]['weights']})
            predictions.setdefault(name, []).append(predict[0])
            oofs.setdefault(name, []).append(oof[best, data.train])
            print(f'{name} seed {seed} epoch {epoch} mean {development["score_pct"]:.3f}% '
                  f'volume {development["all"][0]["mae"]:.2f} energy {development["all"][1]["mae"]:.2f}', flush=True)
        results[name] = trials
        save_predictions(output / f'{name}-seed-mean.csv', data, np.mean(predictions[name], axis=0), data.val)
        atomic_json(output / 'interim.json', results)
    compare = [('fixed-physical', 'fixed-log'), ('fixed-physical-relative', 'fixed-physical'),
               ('gradnorm-log', 'fixed-log'), ('gradnorm-physical', 'fixed-physical'),
               ('gradnorm-physical-relative', 'fixed-physical-relative'),
               ('gradnorm-physical-relative', 'gradnorm-physical')]
    contrasts = {f'{after}_vs_{before}': {
        'development': paired(data, np.stack(predictions[before]), np.stack(predictions[after]), data.val, val_groups),
        'training_oof': paired(data, np.stack(oofs[before]), np.stack(oofs[after]), data.train, oof_groups)}
        for after, before in compare}
    atomic_json(output / 'results.json', {'config': config, 'runs': results, 'contrasts': contrasts})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = parser.parse_args()
    run(args.output, args.seeds)
