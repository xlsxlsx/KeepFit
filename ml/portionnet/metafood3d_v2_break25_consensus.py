"""Distill object-disjoint multiview teachers into single-RGB students."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25 import GATE, PROFILES, SingleViewRegressor, benchmark, model_inputs
from .metafood3d_v2_break25 import priors_from_train, training_batches, view_ids
from .metafood3d_v2_break25_finetune import reference_predictions
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as OLD, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rgb import ASSETS


OUTPUT = Path('research/portionnet/metafood3d-v2-break25-consensus-v1')


class ObjectTeacher(nn.Module):
    def __init__(self, width, scales, category_count):
        super().__init__()
        self.register_buffer('scales', scales)
        self.view = nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.12),
                                  nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU())
        self.obj = nn.Sequential(nn.Linear(384, 180), nn.LayerNorm(180), nn.GELU(), nn.Dropout(.18))
        self.amount = nn.Linear(180, 3)
        self.category = nn.Linear(180, category_count)

    def forward(self, views):
        x = self.view(views)
        summary = torch.cat((x.mean(1), x.amax(1), x.std(1, unbiased=False)), 1)
        representation = self.obj(summary)
        log = (self.amount(representation) + self.scales.log()).clamp(-7., 9.5)
        return log, self.category(representation)


def train_teacher(data, features, targets, labels, output, epochs, device):
    groups = data.folds(7)
    oof = torch.zeros_like(targets)
    coverage = np.zeros(len(data.objects), dtype=np.int64)
    report = []
    for fold, (train, withheld) in enumerate(groups, 1):
        seed_everything(7 + fold)
        assert not set(train) & set(withheld)
        train, withheld = (torch.as_tensor(ids, device=device) for ids in (train, withheld))
        fit_x = features[train]
        offset = fit_x.mean((0, 1))
        spread = fit_x.flatten(0, 1).std(0).clamp_min(.003)
        fit_x = ((fit_x - offset) / spread).clamp(-8, 8)
        scale = targets[train].mean(0)
        model = ObjectTeacher(features.shape[-1], scale, len(data.labels)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.045)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00007)
        history = []
        for _ in range(epochs):
            model.train()
            total = 0.
            for batch in torch.randperm(len(train), device=device).split(32):
                positions = torch.randperm(VIEWS, device=device)[:12]
                log, category = model(fit_x[batch][:, positions])
                y = targets[train[batch]]
                qloss = F.smooth_l1_loss(log, y.clamp_min(1e-4).log(), beta=.25)
                physical = F.smooth_l1_loss(log.exp() / scale, y / scale, beta=.08)
                loss = qloss + .55 * physical + .22 * F.cross_entropy(category, labels[train[batch]])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
                optimizer.step()
                total += loss.item() * len(batch)
            scheduler.step()
            history.append(total / len(train))
        with torch.inference_mode():
            model.eval()
            oof[withheld] = torch.cat([model(((features[i] - offset) / spread).clamp(-8, 8))[0].exp()
                                       for i in withheld.split(64)])
        coverage[withheld.cpu().numpy()] += 1
        path = output / f'teacher-{fold}.pt'
        atomic_checkpoint(path, {'model': model.state_dict(), 'offset': offset, 'spread': spread})
        score = ((oof[withheld, :2] - targets[withheld, :2]).abs().mean(0) / targets[data.train, :2].mean(0)).mean()
        report.append({'fold': fold, 'train': train.cpu().tolist(), 'withheld': withheld.cpu().tolist(),
                       'oof_composite': score.item(), 'train_loss': history, 'weights_sha256': sha256(path)})
        print(f'Multiview teacher fold {fold}: {score:.3%} on {len(withheld)} unseen training objects.', flush=True)
    if not np.all(coverage[data.train] == 1) or coverage[data.val].any():
        raise ValueError('Teacher crossfitting did not isolate all training objects.')
    np.save(output / 'teacher-oof.npy', oof[data.train].cpu().numpy(), allow_pickle=False)
    atomic_json(output / 'teacher-folds.json', report)
    return oof


class Student(nn.Module):
    def __init__(self, widths, mean, std, priors):
        super().__init__()
        self.amount = SingleViewRegressor(widths, mean, std, priors)
        self.completion = nn.Sequential(nn.Linear(len(mean) + 5, 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 24))

    def forward(self, x, shape):
        logits, log = self.amount(x, shape)
        return logits, log, self.completion(torch.cat((log, shape.clamp(-10, 10)), -1))


@torch.inference_mode()
def evaluate(model, visual, shape, view, length):
    model.eval()
    q = torch.cat([model({k: x[i] for k, x in visual.items()}, shape[i])[1].exp().cpu()
                   for i in view.split(256)]).numpy().reshape(length, VIEWS, 5)
    return {'direct': q[..., :2], 'factor': q[..., (0, 4)],
            'energy_mean': np.stack((q[..., 0], (q[..., 1] + q[..., 4]) / 2), -1)}


def train_student(data, args, folder, device, visual, shape, targets, labels, canonical, teacher, reference, history_ref, strength):
    seed_everything(args.seed)
    train = torch.as_tensor(data.train, device=device)
    dev = torch.as_tensor(data.val, device=device)
    train_views = view_ids(train)
    means = targets[train].mean(0)
    model = Student({k: x.shape[1] for k, x in visual.items()}, shape[train_views].mean(0),
                    shape[train_views].std(0).clamp_min(.001),
                    priors_from_train(train, labels, targets, shape, len(data.labels))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.00055, weight_decay=.055)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00006)
    history = []
    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        accum = np.zeros(3, dtype=np.float64)
        for ix in training_batches(train, 8, 20):
            obj = ix // VIEWS
            cls, log, predicted_shape = model({k: x[ix] for k, x in visual.items()}, shape[ix])
            amount = log[:, :3].exp()
            target = targets[obj]
            raw = F.smooth_l1_loss(amount / means, target / means, beta=.075)
            rel = F.smooth_l1_loss(log[:, :3], target.clamp_min(1e-4).log(), beta=.3)
            density = F.smooth_l1_loss(log[:, 3], (target[:, 1] / target[:, 2]).clamp_min(1e-4).log(), beta=.25)
            factor = F.smooth_l1_loss(log[:, 4].exp() / means[1], target[:, 1] / means[1], beta=.075)
            grouped = log[:, :3].reshape(-1, 8, 3)
            share = (grouped - grouped.mean(1, keepdim=True)).square().mean()
            sup = rel + .7 * raw + .25 * density + .3 * factor + .15 * share + .26 * F.cross_entropy(cls, labels[obj])
            soft = F.smooth_l1_loss(log[:, :3], teacher[obj].clamp_min(.0001).log(), beta=.30)
            shape_loss = F.smooth_l1_loss(predicted_shape, canonical[obj], beta=.50)
            loss = sup + strength * (soft + .15 * shape_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4., error_if_nonfinite=True)
            opt.step()
            accum += np.array([sup.item(), soft.item(), shape_loss.item()]) * len(ix)
        schedule.step()
        pred = evaluate(model, visual, shape, view_ids(dev), len(dev))
        scores, candidates = benchmark(data, pred, reference)
        for name, values in pred.items():
            key = f'{name}_mean_with_historical'
            candidates[key] = (values + history_ref) / 2
            scores[key] = metrics(data, candidates[key], data.val)
        winner = min(scores, key=lambda k: scores[k]['selection_score'])
        result = scores[winner]
        score = result['selection_score']
        entry = {'epoch': epoch, 'train_losses': (accum / (len(train) * 8)).tolist(), 'metrics': scores,
                 'winner': winner, 'gate_passed': score <= GATE}
        history.append(entry)
        if score < best:
            best = score
            path = folder / 'best.pt'
            atomic_checkpoint(path, {'state': model.state_dict(), 'epoch': epoch, 'strength': strength,
                                     'seed': args.seed, 'rgb_modalities': {k: x.shape[1] for k, x in visual.items()}})
            atomic_json(folder / 'best.json', {**entry, 'weights_sha256': sha256(path)})
            save_predictions(folder / 'best-predictions.csv', data, candidates[winner], data.val)
        if epoch == 1 or epoch % 10 == 0 or score <= GATE:
            print(f'{folder.name} e{epoch}/{args.epochs} current={score:.3%}, best={best:.3%}, '
                  f'V={result["volume_mae_ml"]:.2f}, E={result["energy_mae_kcal"]:.2f}', flush=True)
        if best <= GATE:
            break
    atomic_json(folder / 'history.json', history)
    return best


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.output.mkdir(parents=True, exist_ok=True)
    data = Development.load(PREPARED)
    train = torch.as_tensor(data.train, device=device)
    labels = torch.as_tensor(data.classes, device=device)
    targets = torch.as_tensor(np.column_stack((data.targets, training_mass(data))), device=device)
    assets = [ASSETS / f'{name}.npy' for name in ('imagenet-crop', 'imagenet-full', 'spatial-texture')]
    visual = {p.stem: torch.as_tensor(np.load(p, allow_pickle=False), device=device).flatten(0, 1) for p in assets}
    if args.dino:
        stamp = read_json(args.dino.with_suffix('.json'))
        if stamp['inputs']['dataset'] != data.fingerprint or stamp['sha256'] != sha256(args.dino):
            raise ValueError('DINOv2 feature cache does not match the source dataset.')
        with np.load(args.dino, allow_pickle=False) as archive:
            visual.update({f'dino_{k}': torch.as_tensor(archive[k], device=device) for k in archive.files})
        assets.append(args.dino)
    outline = torch.as_tensor(foreground_cache(data, OLD), device=device)
    profiles = torch.as_tensor(np.load(PROFILES, allow_pickle=False), device=device)
    shape = torch.cat((outline, profiles), -1)
    canonical = shape[..., :12].median(1).values
    canonical = torch.cat((canonical, shape[..., :12].std(1, unbiased=False)), 1)
    canonical = ((canonical - canonical[train].mean(0)) / canonical[train].std(0).clamp_min(.002)).clamp(-6, 6)
    frozen = torch.cat((*[x.reshape(len(data.objects), VIEWS, -1) for x in visual.values()], shape), -1)
    atomic_json(args.output / 'protocol.json', {'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)),
                'seed': args.seed, 'student_epochs': args.epochs, 'teacher_epochs': args.teacher_epochs,
                'train_objects': len(data.train), 'dev_objects': len(data.val), 'test_evaluations': 0,
                'teachers_fit_only_object_disjoint_training_folds': True, 'images_per_student_prediction': 1,
                'inputs': {p.name: sha256(p) for p in [*assets, PROFILES]}, 'gate': GATE})
    teacher = train_teacher(data, frozen, targets, labels, args.output, args.teacher_epochs, device)
    del frozen
    visual = model_inputs(visual, view_ids(train))
    reference = reference_predictions(data, 'previous_reference')
    historical = reference_predictions(data, 'previous_plus_mesh_delta')
    results = {}
    for name, strength in (('no_teacher', 0.), ('oof_teacher', .38)):
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        results[name] = train_student(data, args, folder, device, visual, shape.flatten(0, 1), targets, labels,
                                      canonical, teacher, reference, historical, strength)
        if min(results.values()) <= GATE:
            break
    atomic_json(args.output / 'results.json', {'development_scores': results, 'passed': min(results.values()) <= GATE})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--dino', type=Path)
    parser.add_argument('--epochs', type=int, default=70)
    parser.add_argument('--teacher-epochs', type=int, default=45)
    parser.add_argument('--seed', type=int, default=7)
    run(parser.parse_args())
