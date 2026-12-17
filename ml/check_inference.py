"""Compare the deployed PIL/ONNX CLI with torchvision/PyTorch on real crops."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    args = p.parse_args()
    import torch
    from PIL import Image, ImageOps
    from torchvision import transforms
    from torchvision.models import mobilenet_v3_small
    torch.set_num_threads(4)
    manifest = json.loads((args.model / 'manifest.json').read_text(encoding='utf-8'))
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(manifest['labels']))
    model.load_state_dict(torch.load(args.model / 'best.pt', map_location='cpu', weights_only=True))
    model.eval()
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(manifest['mean'], manifest['std'])])
    with (args.data / 'samples.csv').open(encoding='utf-8') as samples:
        rows = [r for r in csv.DictReader(samples) if r['split'] == 'test']
    chosen, seen = [], set()
    for row in rows:
        if row['label'] not in seen:
            seen.add(row['label'])
            chosen.append(row)
        if len(chosen) == 5:
            break
    checks = []
    for row in chosen:
        image_path = args.data / row['path']
        with Image.open(image_path) as raw:
            tensor = transform(ImageOps.exif_transpose(raw).convert('RGB'))[None]
        with torch.no_grad():
            probs = model(tensor).softmax(1)[0]
        expected = manifest['labels'][probs.argmax().item()]
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('infer.py')), '--model-dir', str(args.model), '--image', str(image_path)], check=True, capture_output=True, text=True, encoding='utf-8')
        actual = json.loads(result.stdout)
        error = abs(actual['candidates'][0]['confidence'] - probs.max().item())
        if expected != actual['candidates'][0]['sourceLabel'] or error > 0.001:
            raise ValueError(f'Preprocessing/inference mismatch: {image_path}')
        checks.append({'sample': row['path'], 'predicted': expected, 'probability_difference': error})
    report = {'status': 'passed', 'samples': checks, 'scope': 'deployment parity only, not additional accuracy measurement'}
    (args.model / 'inference-check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
