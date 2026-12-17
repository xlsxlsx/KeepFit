"""Train and evaluate the native-scale PortionNet reproduction on MetaFood3D v2."""

import argparse
import math
import os
import platform
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, ViT_B_16_Weights

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state
from .common import seed_everything, sha256
from .compare_frozen_students import load_backbones
from .compare_subset import save_csv
from .dataset import MergedBatchSampler
from .epoch_metrics import summarize
from .metafood3d_v2_data import PREPARED, load_index
from .metafood3d_v2_smoke import read_rgb
from .subset_model import SubsetNet, feature_distillation, mlp

BATCH_SIZE = 16
ACCUMULATION = 4
BACKBONE_LR, HEAD_LR = 1e-4, 5e-4
POOL_SIZES = (64, 128, 256, 512)
BACKBONES = {'vit': ViT_B_16_Weights.IMAGENET1K_V1, 'resnet': ResNet18_Weights.IMAGENET1K_V1}
OUTPUT = Path('models/portionnet/runs/metafood3d-v2-repro-seed7-v1')


class ReproductionNet(SubsetNet):
    def __init__(self, classes):
        super().__init__(classes)
        self.vit.requires_grad_(True)
        self.resnet.requires_grad_(True)
        self.bounds = mlp([3, 64], final_relu=True)
        self.geometry = mlp([1024 * len(POOL_SIZES) + 64, 512, 256], batchnorm=True, final_relu=True)

    def train(self, mode=True):
        return nn.Module.train(self, mode)

    def encode(self, images):
        return torch.cat([self.vit(images), self.resnet(images)], dim=1)

    def encode_geometry(self, points, extents=None):
        features = self.points(points.transpose(1, 2))
        pooled = [F.adaptive_max_pool1d(features, size).mean(2) for size in POOL_SIZES]
        return self.geometry(torch.cat([*pooled, self.bounds(extents)], dim=1))


class PairedViews:
    def __init__(self, root, data, device):
        self.device = device
        self.data = data
        self.rgb = torch.from_numpy(np.load(root / 'rgb.npy', mmap_mode='c', allow_pickle=False)).to(device)
        with np.load(root / 'geometry.npz', allow_pickle=False) as geometry:
            self.points = torch.from_numpy(geometry['points']).to(device)
            bounds = torch.from_numpy(geometry['extents']).to(device).log()
        labels = {name: index for index, name in enumerate(data['labels'])}
        objects = data['objects']
        self.labels = torch.tensor([labels[row['class_name']] for row in objects], device=device)
        self.targets = torch.tensor([row['targets'] for row in objects], dtype=torch.float32, device=device)
        self.log_targets = self.targets.log1p()
        image_objects = []
        self.splits = {'train': [], 'val': [], 'test': []}
        for index, row in enumerate(objects):
            start, count = row['first_view'], len(row['views'])
            if start != len(image_objects):
                raise ValueError('Prepared view offsets are inconsistent.')
            image_objects.extend([index] * count)
            self.splits[row['split']].extend(range(start, start + count))
        if len(image_objects) != len(self.rgb) or len(self.points) != len(objects):
            raise ValueError('Cache tensor lengths differ from the manifest.')
        self.image_objects = torch.tensor(image_objects, device=device)
        train = [index for index, row in enumerate(objects) if row['split'] == 'train']
        self.bound_mean = bounds[train].mean(0)
        self.bound_std = bounds[train].std(0, unbiased=False).clamp_min(1e-6)
        self.bounds = (bounds - self.bound_mean) / self.bound_std
        self.target_scale = self.targets[train].mean(0).tolist()
        self.image_mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
        self.image_std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)

    def batch(self, indices, multimodal):
        indices = torch.as_tensor(indices, device=self.device)
        objects = self.image_objects[indices]
        images = self.rgb[indices].permute(0, 3, 1, 2).float().div_(255).sub_(self.image_mean).div_(self.image_std)
        points, bounds = (self.points[objects], self.bounds[objects]) if multimodal else (None, None)
        return images, points, bounds, objects


def train_loss(outputs, labels, log_targets):
    logits, predictions, adapter, teacher = outputs
    logits, predictions = logits.float(), predictions.float()
    classification = F.cross_entropy(logits, labels, label_smoothing=0.05)
    by_task = (F.l1_loss(predictions, log_targets, reduction='none') +
               F.huber_loss(predictions, log_targets, delta=0.5, reduction='none')).mean(0)
    regression = .4 * by_task[0] + .6 * by_task[1]
    distillation = (feature_distillation(adapter.float(), teacher.float()) if teacher is not None
                    else predictions.new_zeros(()))
    return classification + .1 * regression + .5 * distillation, torch.stack([classification, *by_task, distillation])


def forward_batch(model, batch, multimodal, dtype):
    images, points, extents, _ = batch
    with torch.autocast(device_type=images.device.type, dtype=dtype, enabled=dtype is not None):
        return model.predict_features(model.encode(images), points, multimodal, extents)


def train_epoch(model, samples, optimizer, schedule, seed, epoch, micro_step, dtype, gradients):
    model.train()
    start_time = time.perf_counter()
    train_ids = samples.splits['train']
    batches = list(MergedBatchSampler(len(train_ids), BATCH_SIZE, seed + epoch - 1))
    losses, modes = [], Counter()
    for start in range(0, len(batches), ACCUMULATION):
        group = batches[start:start + ACCUMULATION]
        group_size = sum(map(len, group))
        optimizer.zero_grad(set_to_none=True)
        for indices in group:
            multimodal = micro_step % 10 < 7
            micro_step += 1
            modes['rgb_and_point_cloud' if multimodal else 'rgb_only'] += 1
            batch = samples.batch([train_ids[index] for index in indices], multimodal)
            outputs = forward_batch(model, batch, multimodal, dtype)
            objects = batch[-1]
            loss, components = train_loss(outputs, samples.labels[objects], samples.log_targets[objects])
            (loss * (len(indices) / group_size)).backward()
            losses.append(torch.cat([loss.detach().view(1), components.detach()]) * len(indices))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if not gradients:
            for name in ('vit', 'resnet', 'rgb', 'points', 'bounds', 'geometry', 'adapter',
                         'attention', 'fusion', 'classifier', 'volume', 'energy'):
                gradients[name] = any(p.grad is not None and bool(torch.count_nonzero(p.grad))
                                      for p in getattr(model, name).parameters())
            if not all(gradients.values()):
                raise ValueError(f'A model branch received no gradient: {gradients}')
        optimizer.step()
        schedule.step()
        completed = start + len(group)
        if completed % 120 == 0:
            print(f'Epoch {epoch}, batch {completed}/{len(batches)}, '
                  f'{time.perf_counter() - start_time:.1f}s elapsed.', flush=True)
    keys = ('loss', 'classification_ce', 'volume_log_loss', 'energy_log_loss', 'distillation_loss')
    means = (torch.stack(losses).sum(0) / len(train_ids)).tolist()
    return {**dict(zip(keys, means)), 'batches': dict(modes), 'optimizer_updates': math.ceil(len(batches) / ACCUMULATION),
            'last_lr': schedule.get_last_lr(), 'seconds': time.perf_counter() - start_time}, micro_step


@torch.inference_mode()
def evaluate_split(model, samples, split, multimodal, dtype, predictions=False):
    model.eval()
    ids = samples.splits[split]
    logits, logs = [], []
    for start in range(0, len(ids), BATCH_SIZE):
        batch = samples.batch(ids[start:start + BATCH_SIZE], multimodal)
        classification, log_predictions, _, _ = forward_batch(model, batch, multimodal, dtype)
        logits.append(classification.float())
        logs.append(log_predictions.float())
    logits, logs = torch.cat(logits).cpu(), torch.cat(logs).cpu()
    amounts = torch.expm1(logs)
    objects = samples.image_objects[ids]
    labels, targets = samples.labels[objects].cpu(), samples.targets[objects].cpu()
    metrics = summarize(logits, logs, amounts, labels, targets)
    metrics['objects'] = int(objects.unique().numel())
    metrics['selection_score'] = sum(metrics[name] / scale for name, scale in
                                     zip(('volume_mae_ml', 'energy_mae_kcal'), samples.target_scale, strict=True)) / 2
    for i, name in enumerate(('volume', 'energy')):
        target = targets[:, i].double()
        error = amounts[:, i].double() - target
        positive = target > 0
        total_variance = (target - target.mean()).square().sum().item()
        metrics[f'{name}_mape_pct'] = (100 * (error[positive].abs() / target[positive]).mean().item()
                                      if positive.any() else None)
        metrics[f'{name}_mape_count'] = int(positive.sum())
        metrics[f'{name}_r2'] = 1 - error.square().sum().item() / total_variance if total_variance else None
    if not predictions:
        return metrics, []
    names = samples.data['labels']
    rows = []
    for index, obj, label, prediction, y, yhat in zip(ids, objects.tolist(), labels.tolist(), logits.argmax(1).tolist(),
                                                      targets.tolist(), amounts.tolist(), strict=True):
        row = samples.data['objects'][obj]
        rows.append({'object_id': row['object_id'], 'rgb_member': row['views'][index - row['first_view']],
                     'class_name': names[label], 'predicted_class': names[prediction],
                     'true_volume_ml': y[0], 'volume_ml': yhat[0], 'true_energy_kcal': y[1], 'energy_kcal': yhat[1]})
    return metrics, rows


def experiment_config(args, data, device, dtype):
    modules = ('metafood3d_v2_train.py', 'metafood3d_v2_data.py', 'metafood3d_v2_smoke.py', 'subset_model.py',
               'common.py', 'dataset.py', 'epoch_metrics.py', 'geometry.py')
    return {'paper': 'https://arxiv.org/abs/2512.22304', 'dataset_fingerprint': data['fingerprint'],
            'split_policy': data['split_policy'], 'split_seed': data['split_seed'], 'seed': args.seed, 'epochs': args.epochs,
            'objects_per_split': data['objects_per_split'], 'views_per_split': data['views_per_split'],
            'micro_batch': BATCH_SIZE, 'accumulation': ACCUMULATION, 'optimizer': 'AdamW',
            'max_lr': {'backbones': BACKBONE_LR, 'other_modules': HEAD_LR}, 'weight_decay': .01,
            'schedule': 'OneCycleLR, 10% warmup, one step per optimizer update', 'gradient_clip_norm': 1.,
            'backbones': {name: weights.url for name, weights in BACKBONES.items()}, 'pretrained_backbones_trainable': True,
            'multimodal_batches': 'first 7 of every 10 micro-batches',
            'point_cloud': '1024 centered unit-radius XYZ, adaptive max pools reduced by mean',
            'point_pool_sizes': POOL_SIZES, 'bounding_box': 'three native XYZ lengths, log standardized on training objects',
            'images': 'black alpha composite, 224x224 padded RGB, ImageNet normalization, no augmentation',
            'target_source': 'v2 nutrition workbook; Volume uses the project mL convention',
            'loss': {'classification': 1., 'regression': .1, 'distillation': .5, 'label_smoothing': .05,
                     'volume': .4, 'energy': .6, 'huber_delta': .5},
            'selection': 'RGB-only validation mean MAE normalized by corresponding training means',
            'implementation_differences': ['project v2 object-disjoint split with separate validation',
                                           'project log1p regression with fixed task weights and no energy batch normalization',
                                           'jointly optimized geometry encoder and adapter'],
            'device': str(device), 'amp': str(dtype), 'torch': str(torch.__version__),
            'torchvision': str(torchvision.__version__), 'python': platform.python_version(),
            'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
            'source_sha256': {name: sha256(Path(__file__).with_name(name)) for name in modules}}


def verify_cpu(model, samples):
    index = samples.splits['test'][0]
    row = next(row for row in samples.data['objects'] if row['first_view'] == index)
    member = row['views'][0]
    with ZipFile(samples.data['archive']) as archive:
        image = read_rgb(archive, member).unsqueeze(0)
    with torch.inference_mode():
        logits, amounts = model.cpu().eval()(image)
    if not torch.isfinite(logits).all() or not torch.isfinite(amounts).all():
        raise ValueError('Nonfinite CPU RGB-only inference.')
    return {'rgb_member': member, 'class_name': samples.data['labels'][int(logits.argmax(1))],
            'volume_ml': amounts[0, 0].item(), 'energy_kcal': amounts[0, 1].item()}


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    seed_everything(args.seed)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
    data = load_index(args.data)
    config = experiment_config(args, data, device, dtype)
    stamp = fingerprint(config)
    samples = PairedViews(args.data, data, device)
    model = ReproductionNet(len(data['labels']))
    model.resnet.to(memory_format=torch.channels_last)
    model.to(device)
    optimizer = torch.optim.AdamW([{'params': [*model.vit.parameters(), *model.resnet.parameters()]},
                                   {'params': [p for name, p in model.named_parameters()
                                               if not name.startswith(('vit.', 'resnet.'))]}],
                                  lr=BACKBONE_LR, weight_decay=.01, fused=device.type == 'cuda')
    steps_per_epoch = math.ceil(len(MergedBatchSampler(len(samples.splits['train']), BATCH_SIZE, args.seed)) / ACCUMULATION)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [BACKBONE_LR, HEAD_LR], pct_start=.1,
                                                   epochs=args.epochs, steps_per_epoch=steps_per_epoch)
    start, micro_step, best_epoch, best_score, history, gradients = 0, 0, 0, math.inf, [], {}
    if args.resume:
        last = torch.load(output / 'last.pt', map_location='cpu', weights_only=True)
        if last['config_fingerprint'] != stamp:
            raise ValueError('Checkpoint and requested experiment configuration differ.')
        model.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        schedule.load_state_dict(last['schedule'])
        restore_random_state(last['random_state'])
        start, micro_step, best_epoch, best_score = (last[name] for name in ('epoch', 'micro_step', 'best_epoch', 'best_score'))
        history, gradients = last['history'], last['gradient_checks']
        del last
        atomic_json(output / 'history.json', history)
        print(f'Restored epoch {start}; continuing at optimizer step {schedule.last_epoch}.', flush=True)
    else:
        load_backbones(model, {name: weights.get_state_dict(progress=False, check_hash=True)
                               for name, weights in BACKBONES.items()})
        atomic_json(output / 'config.json', config)
        print(f'Seed {args.seed}, {args.epochs} epochs; {device} {dtype}; {steps_per_epoch} optimizer updates per epoch.',
              flush=True)

    for epoch in range(start + 1, (args.stop_after or args.epochs) + 1):
        learning, micro_step = train_epoch(model, samples, optimizer, schedule, args.seed, epoch, micro_step, dtype, gradients)
        validation, _ = evaluate_split(model, samples, 'val', False, dtype)
        history.append({'epoch': epoch, 'training': learning, 'validation_rgb_only': validation})
        previous_best = best_epoch
        if validation['selection_score'] < best_score:
            best_epoch, best_score = epoch, validation['selection_score']
            atomic_checkpoint(output / f'best-epoch-{epoch}.pt', {'model': model.state_dict(), 'epoch': epoch,
                              'labels': data['labels'], 'config_fingerprint': stamp,
                              'bound_log_mean': samples.bound_mean.cpu(), 'bound_log_std': samples.bound_std.cpu()})
        atomic_checkpoint(output / 'last.pt', {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                          'schedule': schedule.state_dict(), 'random_state': random_state(), 'epoch': epoch,
                          'micro_step': micro_step, 'best_epoch': best_epoch, 'best_score': best_score,
                          'config_fingerprint': stamp, 'history': history, 'gradient_checks': gradients})
        atomic_json(output / 'history.json', history)
        if previous_best and previous_best != best_epoch:
            (output / f'best-epoch-{previous_best}.pt').unlink(missing_ok=True)
        print(f'Epoch {epoch}/{args.epochs}: loss={learning["loss"]:.4f}, '
              f'RGB val MAE={validation["volume_mae_ml"]:.2f} mL / {validation["energy_mae_kcal"]:.2f} kcal, '
              f'best epoch {best_epoch}.', flush=True)

    if args.stop_after and args.stop_after < args.epochs:
        return
    if len(history) != args.epochs or schedule.last_epoch != steps_per_epoch * args.epochs:
        raise ValueError('Training did not reach the configured epoch and update count.')
    best_path = output / f'best-epoch-{best_epoch}.pt'
    checkpoint = torch.load(best_path, map_location='cpu', weights_only=True)
    if checkpoint['config_fingerprint'] != stamp:
        raise ValueError('Best checkpoint configuration does not match this experiment.')
    model.load_state_dict(checkpoint['model'])
    rgb, rows = evaluate_split(model, samples, 'test', False, dtype, predictions=True)
    save_csv(output / 'test-rgb-predictions.csv', rows)
    both, rows = evaluate_split(model, samples, 'test', True, dtype, predictions=True)
    save_csv(output / 'test-multimodal-predictions.csv', rows)
    cpu = verify_cpu(model, samples)
    summary = {'status': 'completed', 'config_fingerprint': stamp, 'dataset_fingerprint': data['fingerprint'],
               'seed': args.seed, 'epochs': args.epochs, 'optimizer_updates': schedule.last_epoch,
               'best_epoch': best_epoch, 'best_checkpoint': best_path.name, 'checkpoint_sha256': sha256(best_path),
               'objects_per_split': data['objects_per_split'], 'views_per_split': data['views_per_split'],
               'test_rgb_only': rgb, 'test_multimodal': both, 'cpu_rgb_only_inference': cpu,
               'validation_rgb_only_best': history[best_epoch - 1]['validation_rgb_only'],
               'train_seconds': sum(r['training']['seconds'] for r in history), 'gradient_checks': gradients,
               'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else None}
    atomic_json(output / 'summary.json', summary)
    print(f'Completed: {output / "summary.json"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    options = parser.parse_args()
    if options.epochs < 1 or (options.stop_after is not None and not 1 <= options.stop_after <= options.epochs):
        parser.error('Expected epochs > 0 and 1 <= stop-after <= epochs.')
    os.environ.setdefault('TORCH_HOME', str(Path('.cache/portionnet-weights').resolve()))
    run(options)
