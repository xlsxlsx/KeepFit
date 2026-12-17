"""Compare correct and within-class shuffled 3D supervision on original RGB views."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, read_json, seed_everything, sha256
from .compare_frozen_students import load_backbones
from .compare_subset import save_csv
from .dataset import MergedBatchSampler
from .metafood3d_v2_paper_teacher_data import donors, geometry, image_features, initial_backbone, pixels
from .metafood3d_v2_train import ReproductionNet
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS
from .subset_model import feature_distillation


OUTPUT = Path('research/portionnet/portionnet-deep-teacher-v1')
ARMS = ('rgb-only', 'dual-no-distill', 'dual-correct', 'dual-wrong', 'dual-correct-rgb-every-batch')
SEEDS = (7, 13, 2023)
BATCH = 32
ACCUM = 2
HEAD_LR = 0.001
BACKBONE_LR = 0.0001
BACKBONE_PREFIXES = ('vit.', 'resnet.')


def task_loss(output, labels, expected):
    logits, pred = output[0].float(), output[1].float()
    reg = (F.l1_loss(pred, expected, reduction='none') +
           F.huber_loss(pred, expected, reduction='none', delta=.5)).mean(0)
    return F.cross_entropy(logits, labels, label_smoothing=.05) + .1 * (reg[0] * .4 + reg[1] * .6)


class BatchData:
    def __init__(self, data, device, features, use_pixels):
        self.data, self.device, self.features = data, device, features
        self.source = data.rgb_cache() if use_pixels else None
        self.labels = torch.from_numpy(data.classes).to(device)
        self.y = torch.from_numpy(data.targets).to(device).log1p()
        self.points, self.bounds = geometry(data, device)
        wrong, self.donor_audit = donors(data)
        self.wrong = torch.from_numpy(wrong).to(device)
        self.train = (data.train[:, None] * VIEWS + np.arange(VIEWS)).ravel()
        self.dev = (data.val[:, None] * VIEWS + np.arange(VIEWS)).ravel()
        self.train_objects = torch.from_numpy(data.train).to(device)
        self.means = data.targets[data.train].mean(0, dtype=np.float64)
        self.dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None

    def encode(self, model, rows):
        if self.features is not None:
            return self.features[rows]
        raw_rows = self.data.view_indices.ravel()[rows]
        return model.encode(pixels(self.source, raw_rows, self.device))

    def autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.dtype is not None)


@torch.no_grad()
def teacher_targets(model, data):
    model.eval()
    output = torch.zeros((len(data.data.objects), 256), device=data.device)
    with data.autocast():
        for ids in data.train_objects.split(BATCH):
            output[ids] = model.encode_geometry(data.points[ids], data.bounds[ids]).float()
    return output


def fit_epoch(model, data, arm, optimizer, scheduler, seed, epoch, step):
    has_distillation = arm in ('dual-correct', 'dual-wrong', 'dual-correct-rgb-every-batch')
    targets = teacher_targets(model, data) if has_distillation else None
    model.train()
    batches = list(MergedBatchSampler(len(data.train), BATCH, seed + epoch - 1))
    total_loss = torch.zeros((), device=data.device)
    distilled = both_batches = 0
    for start in range(0, len(batches), ACCUM):
        group = batches[start:start + ACCUM]
        count = sum(map(len, group))
        optimizer.zero_grad(set_to_none=True)
        for inds in group:
            rows = data.train[inds]
            objects = torch.as_tensor(rows // VIEWS, device=data.device)
            truth, labels = data.y[objects], data.labels[objects]
            both = arm != 'rgb-only' and step % 10 < 7
            step += 1
            both_batches += both
            with data.autocast():
                rgb = data.encode(model, rows)
                points, bounds = (data.points[objects], data.bounds[objects]) if both else (None, None)
                result = model.predict_features(rgb, points, both, bounds)
                loss = task_loss(result, labels, truth)
                if both and arm == 'dual-correct-rgb-every-batch':
                    loss = (loss + task_loss(model.predict_features(rgb), labels, truth)) / 2
            if both and targets is not None:
                swapped = data.wrong[objects]
                eligible = swapped != objects
                requested = swapped if arm == 'dual-wrong' else objects
                if eligible.any():
                    loss = loss + .5 * feature_distillation(result[2][eligible].float(), targets[requested[eligible]])
                    distilled += int(eligible.sum().item())
            (loss * (len(inds) / count)).backward()
            total_loss.add_(loss.detach() * len(inds))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    return step, {'loss': total_loss.item() / len(data.train), 'pointcloud_batches': both_batches,
                  'distilled_views': distilled, 'optimizer_updates': len(range(0, len(batches), ACCUM))}


@torch.no_grad()
def evaluate(model, data, use_points):
    model.eval()
    forecasts = []
    categories = []
    for rows in np.array_split(data.dev, math.ceil(len(data.dev) / 64)):
        objects = torch.as_tensor(rows // VIEWS, device=data.device)
        with data.autocast():
            rgb = data.encode(model, rows)
            points, bounds = (data.points[objects], data.bounds[objects]) if use_points else (None, None)
            logits, logs, *_ = model.predict_features(rgb, points, use_points, bounds)
        forecasts.append(logs.float().expm1().cpu().numpy())
        categories.append(logits.argmax(1).cpu().numpy())
    prediction = np.concatenate(forecasts)
    categories = np.concatenate(categories)
    objects = data.dev // VIEWS
    target = data.data.targets[objects].astype(np.float64)
    error = np.abs(prediction - target)
    mae = error.mean(0)
    mape = [float(100 * (error[target[:, i] > 0, i] / target[target[:, i] > 0, i]).mean()) for i in (0, 1)]
    if not np.isfinite(prediction).all() or np.any(prediction < 0):
        raise ValueError('Physical predictions must be finite and nonnegative.')
    return {'mae': mae.tolist(), 'mape_pct': mape, 'normalized_pct': float(100 * (mae / data.means).mean()),
            'accuracy_pct': float(100 * (categories == data.data.classes[objects]).mean())}, prediction, categories


def ledger(data, prediction, categories):
    rows = []
    for index, values, kind in zip(data.dev, prediction, categories, strict=True):
        i, view = divmod(index, VIEWS)
        obj = data.data.objects[i]
        v, e = map(float, data.data.targets[i])
        rows.append({'object_id': obj['object_id'], 'rgb_member': obj['views'][view], 'class_name': obj['class_name'],
                     'predicted_class': data.data.labels[kind], 'true_volume_ml': v, 'volume_ml': float(values[0]),
                     'true_energy_kcal': e, 'energy_kcal': float(values[1])})
    return rows


def train_arm(args, data, seed, arm, protocol, weights):
    output = args.output / f'{arm}-seed{seed}'
    output.mkdir(parents=True, exist_ok=True)
    stamp = fingerprint({**protocol, 'arm': arm, 'seed': seed})
    summary_path = output / 'summary.json'
    if summary_path.exists():
        existing = read_json(summary_path)
        if existing['protocol_fingerprint'] != stamp or sha256(output / 'predictions.csv') != existing['ledger_sha256']:
            raise ValueError(f'Existing arm output does not match the experiment: {output}')
        return
    seed_everything(seed)
    model = ReproductionNet(len(data.data.labels))
    if args.use_pixels:
        load_backbones(model, weights)
        model.resnet.to(memory_format=torch.channels_last)
    else:
        del model.vit, model.resnet
    model.to(data.device)
    base_weights = [p for n, p in model.named_parameters() if n.startswith(BACKBONE_PREFIXES)]
    new_weights = [p for n, p in model.named_parameters() if not n.startswith(BACKBONE_PREFIXES)]
    groups = [{'params': new_weights, 'lr': HEAD_LR}]
    if base_weights:
        groups.insert(0, {'params': base_weights, 'lr': BACKBONE_LR})
    optimizer = torch.optim.AdamW(groups, weight_decay=.01, fused=data.device.type == 'cuda')
    steps = math.ceil(len(MergedBatchSampler(len(data.train), BATCH, seed)) / ACCUM)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, [group['lr'] for group in groups], pct_start=.1,
                                                    epochs=args.epochs, steps_per_epoch=steps)
    history = []
    step = 0
    print(f'Start {arm}, seed {seed}, {args.epochs} epochs, trainable RGB: {args.use_pixels}.', flush=True)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        step, metrics = fit_epoch(model, data, arm, optimizer, scheduler, seed, epoch, step)
        history.append({'epoch': epoch, **metrics, 'seconds': time.perf_counter() - started})
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            rgb, prediction, category = evaluate(model, data, False)
            history[-1]['development_rgb'] = rgb
            atomic_json(output / 'history.json', history)
            print(f'{arm} seed {seed} epoch {epoch}: {rgb["mae"][0]:.2f} mL / {rgb["mae"][1]:.2f} kcal, '
                  f'{history[-1]["seconds"]:.1f}s training.', flush=True)
    save_csv(output / 'predictions.csv', ledger(data, prediction, category))
    pointcloud = None
    if arm != 'rgb-only':
        pointcloud, p, c = evaluate(model, data, True)
        save_csv(output / 'pointcloud-control.csv', ledger(data, p, c))
    atomic_checkpoint(output / 'model.pt', {'model': model.state_dict(), 'protocol_fingerprint': stamp, 'epoch': args.epochs})
    atomic_json(summary_path, {'protocol_fingerprint': stamp, 'arm': arm, 'seed': seed, 'epoch': args.epochs,
                               'rgb': rgb, 'pointcloud_inference_control': pointcloud,
                               'ledger_sha256': sha256(output / 'predictions.csv'),
                               'model_sha256': sha256(output / 'model.pt'), 'historical_test_evaluations': 0})


def run(args):
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(PREPARED)
    features = None if args.use_pixels else image_features(data, device, args.features)
    batches = BatchData(data, device, features, args.use_pixels)
    weights = initial_backbone() if args.use_pixels else None
    protocol = {'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)),
                'training_objects': len(data.train), 'development_objects': len(data.val),
                'training_views': len(batches.train), 'development_views': len(batches.dev),
                'epochs_fixed_before_development': args.epochs, 'batch': BATCH, 'accumulation': ACCUM,
                'backbone_trainable': args.use_pixels, 'rgb_backbone': 'ImageNet ViT-B/16 and ResNet18',
                'geometry': '1024 normalized XYZ, native log standardized dimensions',
                'features_sha256': sha256(args.features) if features is not None else None,
                'distillation_policy': 'epoch-start detached training-only point encoder; wrong permutes eligible targets within class',
                'distillation_weight': .5, 'pointcloud_batches_per_10': 7,
                'arm_order': list(args.arms), 'seeds': list(args.seeds), 'historical_test_evaluations': 0}
    path = args.output / 'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('Training protocol differs from the existing output directory.')
    atomic_json(path, protocol)
    atomic_json(args.output / 'wrong-donors.json', batches.donor_audit)
    for seed in args.seeds:
        for arm in args.arms:
            train_arm(args, batches, seed, arm, protocol, weights)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--features', type=Path, default=OUTPUT / 'imagenet-features.pt')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--use-pixels', action='store_true')
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error('The number of epochs must be positive.')
    run(options)
