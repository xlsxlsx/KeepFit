"""Fine-tune MobileNetV3-Small from a prepared, grouped food dataset.

Does not claim nutritional regression or out-of-distribution detection.
"""
import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('models/food-v1'))
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--learning-rate', type=float, default=0.0003)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--weights-path', type=Path)
    p.add_argument('--export-only', action='store_true')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error('epochs and batch-size must be positive')
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from torch import nn
    from torch.utils.data import DataLoader
    from training_data import FoodDataset
    from torchvision import transforms
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    with (args.data / 'samples.csv').open(encoding='utf-8') as samples:
        rows = list(csv.DictReader(samples))
    labels = json.loads((args.data / 'labels.json').read_text(encoding='utf-8'))
    if len(labels) < 2:
        raise ValueError('At least two labels are required.')
    groups = {}
    for r in rows:
        if r['split'] not in ('train', 'val', 'test') or not 0 <= int(r['label']) < len(labels):
            raise ValueError('Invalid split or label.')
        if r['group'] in groups and groups[r['group']] != r['split']:
            raise ValueError('Group leakage between splits.')
        groups[r['group']] = r['split']
    for split in ('train', 'val', 'test'):
        if set(int(r['label']) for r in rows if r['split'] == split) != set(range(len(labels))):
            raise ValueError(f'{split} must contain every class; add data or reduce classes.')
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
    eval_transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaders = {s: DataLoader(FoodDataset(args.data, [r for r in rows if r['split'] == s], train_transform if s == 'train' else eval_transform), batch_size=args.batch_size, shuffle=s == 'train', num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=device.type == 'cuda') for s in ('train', 'val', 'test')}
    if args.weights_path:
        model = mobilenet_v3_small(weights=None)
        model.load_state_dict(torch.load(args.weights_path, map_location='cpu', weights_only=True))
    else:
        model = mobilenet_v3_small(weights=None if args.export_only else MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(labels))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    criterion = nn.CrossEntropyLoss()
    args.output.mkdir(parents=True, exist_ok=True)
    best, history = -1, []
    if args.export_only:
        model.load_state_dict(torch.load(args.output / 'best.pt', map_location=device, weights_only=True))
        if (args.output / 'progress.json').exists():
            progress = json.loads((args.output / 'progress.json').read_text(encoding='utf-8'))
            best, history = progress['best_val_accuracy'], progress['history']
    print(json.dumps({'stage': 'training' if not args.export_only else 'export', 'device': str(device), 'samples': {s: len(l.dataset) for s, l in loaders.items()}, 'classes': labels}), flush=True)

    def evaluate(split):
        model.eval()
        confusion = torch.zeros(len(labels), len(labels), dtype=torch.int64)
        with torch.no_grad():
            for x, y in loaders[split]:
                pred = model(x.to(device)).argmax(1).cpu()
                for truth, guess in zip(y, pred):
                    confusion[truth, guess] += 1
        support = confusion.sum(1)
        return {'accuracy': confusion.diag().sum().item() / support.sum().item(), 'per_class_recall': {name: confusion[i, i].item() / support[i].item() for i, name in enumerate(labels)}, 'confusion': confusion.tolist()}

    for epoch in range(0 if args.export_only else args.epochs):
        model.train()
        loss_sum = 0
        for x, y in loaders['train']:
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                loss = criterion(model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(y)
        metrics = evaluate('val')
        record = {'epoch': epoch + 1, 'loss': loss_sum / len(loaders['train'].dataset), 'val_accuracy': metrics['accuracy']}
        history.append(record)
        print(json.dumps(record), flush=True)
        if metrics['accuracy'] > best:
            best = metrics['accuracy']
            torch.save(model.state_dict(), args.output / 'best.pt')
        (args.output / 'progress.json').write_text(json.dumps({'best_val_accuracy': best, 'history': history}, indent=2), encoding='utf-8')
    model.load_state_dict(torch.load(args.output / 'best.pt', map_location=device, weights_only=True))
    test = evaluate('test')
    # Save evaluation before export so export troubleshooting never loses the training results.
    report = {'device': str(device), 'seed': args.seed, 'best_val_accuracy': best, 'test': test, 'history': history, 'unknown_detection': 'NOT EVALUATED; confidence is not proof of known food', 'nutritional_error': 'NOT EVALUATED; classifier does not predict grams or calories'}
    (args.output / 'evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    model.cpu().eval()
    example = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(model, example, str(args.output / 'model.onnx'), input_names=['image'], output_names=['logits'], opset_version=17, dynamo=False)
    import onnxruntime as ort
    sample = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = model(sample).numpy()
    session = ort.InferenceSession(str(args.output / 'model.onnx'), providers=['CPUExecutionProvider'])
    actual = session.run(None, {'image': sample.numpy()})[0]
    max_diff = float(np.max(np.abs(expected - actual)))
    if not np.allclose(expected, actual, atol=1e-4, rtol=1e-3):
        raise ValueError(f'ONNX parity failed: max absolute difference {max_diff}')
    version = datetime.now(timezone.utc).strftime('food-%Y%m%dT%H%M%SZ')
    manifest = {'version': version, 'architecture': 'mobilenet_v3_small', 'labels': labels, 'input': [1, 3, 224, 224], 'resize': 256, 'crop': 224, 'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225], 'confirmation_required': True, 'unknown_detection': 'not-calibrated'}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    report['onnx_max_absolute_difference'] = max_diff
    (args.output / 'evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Exported {version}. Review evaluation.json before installing.')


if __name__ == '__main__':
    main()
