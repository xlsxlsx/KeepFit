"""Reproducible three-epoch real-data training preflight; not full reproduction."""
import argparse
import csv
import json
import os
import platform
import random
import time
from collections import Counter
from pathlib import Path, PurePosixPath

import h5py
import numpy as np
import torch
from PIL import Image
from torchvision.models import ViT_B_16_Weights, ResNet18_Weights

from .common import atomic_json, atomic_checkpoint, fingerprint, random_state, restore_random_state, seed_everything, sha256
from .dataset import image_tensor, MergedBatchSampler
from .subset_model import SubsetNet, objective
from .geometry import separate_shape_scale


def prepare(raw, seed):
    """Keep official test untouched; hold out one train object per class with >=3."""
    rows, excluded = [], []
    for split in ('train', 'test'):
        with h5py.File(raw / f'{split}.h5', 'r') as f:
            for i, path in enumerate(f['image_path'][:]):
                path = PurePosixPath(path.decode())
                volume, energy = float(f['volume'][i]), float(f['energy'][i])
                identity = '/'.join(path.parts[-4:-2])
                if not np.isfinite([volume, energy]).all() or volume <= 0 or energy < 0:
                    excluded.append({'split': split, 'index': i, 'object_id': identity,
                                     'reason': 'invalid volume/energy'})
                    continue
                rows.append({'source': split, 'index': i, 'split': split,
                             'object_id': identity, 'class_name': path.parts[-4],
                             'targets': [volume, energy]})
    rng = random.Random(seed)
    for name in sorted({r['class_name'] for r in rows if r['split'] == 'train'}):
        members = [r for r in rows if r['split'] == 'train' and r['class_name'] == name]
        if len(members) >= 3:
            rng.choice(members)['split'] = 'val'
    labels = sorted({r['class_name'] for r in rows if r['split'] == 'train'})
    seen, groups = {}, {}
    for row in rows:
        row['label'] = labels.index(row['class_name']) if row['class_name'] in labels else -1
        if row['object_id'] in groups:
            raise ValueError('Duplicate physical object identity')
        groups[row['object_id']] = row['split']
        with h5py.File(raw / (row['source'] + '.h5'), 'r') as f:
            image = f['image'][row['index']]
            points = f['data'][row['index']]
        if not np.isfinite(image).all() or not np.isfinite(points).all() or np.any(np.ptp(points, axis=0) <= 0):
            raise ValueError('Invalid visuals')
        digest = fingerprint(image.tolist())
        if digest in seen:
            raise ValueError('Duplicate RGB across physical objects')
        seen[digest] = row['object_id']
    result = {'profile': 'mfp3d-gt-subset-shape-only-preflight', 'split_seed': seed,
              'labels': labels, 'rows': rows, 'excluded': excluded,
              'split_counts': dict(Counter(r['split'] for r in rows)),
              'sources': {s: sha256(raw / f'{s}.h5') for s in ('train', 'test')},
              'geometry': 'center then unit-radius; unknown absolute scale is not used',
              'target_units': ['mL (source convention)', 'kcal (source convention)']}
    result['fingerprint'] = fingerprint(result)
    return result


def load_arrays(raw, data, model, device, batch_size, return_scale=False):
    images, clouds, scales = [], [], []
    handles = {s: h5py.File(raw / f'{s}.h5', 'r') for s in ('train', 'test')}
    try:
        for row in data['rows']:
            f = handles[row['source']]
            a = f['image'][row['index']]
            image = Image.fromarray(np.rint(np.clip(a.transpose(1, 2, 0), 0, 1) * 255).astype('uint8'))
            images.append(image_tensor(image))
            p, scale, _ = separate_shape_scale(f['data'][row['index']])
            clouds.append(torch.from_numpy(p))
            scales.append(torch.from_numpy(scale))
    finally:
        for f in handles.values():
            f.close()
    images = torch.stack(images)
    features = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            features.append(model.encode(images[start:start+batch_size].to(device)).cpu())
    # Clone outside inference_mode so trainable projection can save these tensors.
    result = images, torch.cat(features).clone().to(device), torch.stack(clouds).to(device)
    if return_scale:
        return (*result, torch.stack(scales).to(device))
    return result


def evaluate(model, features, points, data, split, device):
    ids = [i for i, r in enumerate(data['rows']) if r['split'] == split]
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(ids), 16):
            batch = ids[start:start+16]
            logits, logs, _, _ = model.predict_features(features[batch])
            values = torch.expm1(logs).cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite RGB inference')
            for i, value, label in zip(batch, values, logits.argmax(1).tolist()):
                row = data['rows'][i]
                predictions.append({'object_id': row['object_id'], 'known_class': row['label'] >= 0,
                                    'label': row['label'], 'prediction': label,
                                    'true_volume_ml': row['targets'][0], 'true_energy_kcal': row['targets'][1],
                                    'volume_ml': float(value[0]), 'energy_kcal': float(value[1])})
    known = [r for r in predictions if r['known_class']]
    metrics = {'count': len(predictions), 'known_class_count': len(known),
               'top1_known_classes': sum(r['prediction'] == r['label'] for r in known) / len(known),
               'volume_mae_ml': float(np.mean([abs(r['volume_ml']-r['true_volume_ml']) for r in predictions])),
               'energy_mae_kcal': float(np.mean([abs(r['energy_kcal']-r['true_energy_kcal']) for r in predictions]))}
    return metrics, predictions


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed_everything(7)
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = prepare(args.raw, 42)
    atomic_json(output / 'dataset.json', data)
    model = SubsetNet(len(data['labels']))
    model.vit.load_state_dict({k:v for k,v in ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True).items()
                               if not k.startswith('heads.')}, strict=True)
    model.resnet.load_state_dict({k:v for k,v in ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True).items()
                                  if not k.startswith('fc.')}, strict=True)
    model.to(device)
    config = {'epochs': args.epochs, 'batch_size': 16, 'seed': 7, 'split_seed': 42,
              'lr': 0.001, 'rgb_only_probability': 0.3, 'frozen_pretrained_backbones': True,
              'rgb_augmentation': False, 'feature_cache': True,
              'purpose': 'pipeline validation; no accuracy or distillation benefit claim',
              'data_fingerprint': data['fingerprint'],
              'source_hashes': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    atomic_json(output / 'config.json', config)
    atomic_json(output / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
                'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                'device': str(device), 'platform': platform.platform()})
    started = time.perf_counter()
    images, features, points = load_arrays(args.raw, data, model, device, 16)
    print('Prepared data and cached frozen RGB features:', data['split_counts'], flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.001, weight_decay=0.01)
    train_ids = [i for i, r in enumerate(data['rows']) if r['split'] == 'train']
    labels = torch.tensor([r['label'] for r in data['rows']], device=device)
    targets = torch.tensor([r['targets'] for r in data['rows']], device=device)
    best, history, gradient_checks = float('inf'), [], {}
    for epoch in range(args.epochs):
        model.train()
        losses, modes = [], Counter()
        for step, local in enumerate(MergedBatchSampler(len(train_ids), 16, 7+epoch)):
            batch = [train_ids[i] for i in local]
            multimodal = (step % 10) < 7
            modes['multimodal' if multimodal else 'rgb_only'] += 1
            optimizer.zero_grad(set_to_none=True)
            outputs = model.predict_features(features[batch], points[batch] if multimodal else None, multimodal)
            loss = objective(outputs, labels[batch], targets[batch])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            if epoch == 0 and step == 0:
                for name in ('rgb', 'points', 'geometry', 'adapter', 'fusion', 'volume', 'energy', 'classifier'):
                    grads = [p.grad for p in getattr(model, name).parameters() if p.grad is not None]
                    gradient_checks[name] = bool(grads and all(torch.isfinite(g).all() for g in grads)
                                                 and any(g.abs().sum() > 0 for g in grads))
                if not all(gradient_checks.values()):
                    raise ValueError(f'Gradient failure: {gradient_checks}')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        val, _ = evaluate(model, features, points, data, 'val', device)
        score = val['volume_mae_ml'] / np.mean([r['targets'][0] for r in data['rows'] if r['split']=='train'])
        score += val['energy_mae_kcal'] / np.mean([r['targets'][1] for r in data['rows'] if r['split']=='train'])
        record = {'epoch': epoch+1, 'train_loss': float(np.mean(losses)), 'val_rgb_only': val,
                  'selection_score': float(score), 'modes': dict(modes)}
        history.append(record)
        atomic_json(output / 'history.json', history)
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch+1,
                 'random_state': random_state(), 'config': config, 'labels': data['labels'],
                 'best_score': min(best, score)}
        atomic_checkpoint(output / 'last.pt', state)
        if score < best:
            best = score
            atomic_checkpoint(output / 'best.pt', state)
        print(json.dumps(record), flush=True)
    # Explicitly verify optimizer and RNG restoration without changing final evaluation.
    saved = torch.load(output / 'last.pt', map_location=device, weights_only=False)
    optimizer.load_state_dict(saved['optimizer'])
    restore_random_state(saved['random_state'])
    checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    val, _ = evaluate(model, features, points, data, 'val', device)
    test, predictions = evaluate(model, features, points, data, 'test', device)
    with (output / 'test-predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    # Trace the actual RGB-only path; point-cloud weights cannot affect inference.
    model.cpu().eval()
    example = images[:1]
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
        traced.save(str(output / 'rgb-only.ts'))
        runner = torch.jit.load(str(output / 'rgb-only.ts'), map_location='cpu').eval()
        max_error = 0.0
        for i in (0, 1, len(images)-1):
            expected = model(images[i:i+1])
            actual = runner(images[i:i+1])
            for a, b in zip(expected, actual):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
                max_error = max(max_error, float((a-b).abs().max()))
    atomic_json(output / 'summary.json', {'status': 'preflight_passed', 'best_epoch': checkpoint['epoch'],
                'val_rgb_only': val, 'test_rgb_only': test, 'gradient_checks': gradient_checks,
                'checkpoint_optimizer_rng_restored': True, 'torchscript_max_abs_error': max_error,
                'seconds': time.perf_counter()-started,
                'peak_gpu_gib': torch.cuda.max_memory_allocated()/1024**3 if device.type=='cuda' else None,
                'limitations': ['3-epoch pipeline validation', 'frozen pretrained RGB encoders',
                               'shape-only geometry; absolute coordinate unit unverified',
                               'simplified shape aggregation and detached distillation teacher',
                               'test-only classes excluded from closed-set Top1 denominator',
                               'not full PortionNet reproduction or deployment acceptance']})
    print('PREFLIGHT PASSED:', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('data/raw/metafood3d-mfp3d'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    args = parser.parse_args()
    os.environ.setdefault('TORCH_HOME', str(Path('.cache/portionnet-weights').resolve()))
    run(args)
