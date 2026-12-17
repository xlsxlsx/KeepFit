"""Check next-step resume equivalence and ONNX inference on held-out images."""
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from .common import atomic_json, restore_random_state, sha256
from .dataset import image_tensor
from .subset_model import SubsetNet, objective


def source_images(raw, rows):
    values = []
    for row in rows:
        with h5py.File(raw / (row['source'] + '.h5'), 'r') as f:
            a = f['image'][row['index']].transpose(1, 2, 0)
        values.append(Image.fromarray(np.rint(np.clip(a, 0, 1) * 255).astype('uint8')))
    return values


def verify(root, raw):
    torch.set_num_threads(8)
    torch.backends.mha.set_fastpath_enabled(False)
    data = json.loads((root / 'dataset.json').read_text(encoding='utf-8'))
    checkpoint = torch.load(root / 'last.pt', map_location='cpu', weights_only=False)
    model = SubsetNet(len(data['labels']))
    model.load_state_dict(checkpoint['model'])
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.01)
    indices = [i for i, r in enumerate(data['rows']) if r['split'] == 'train'][:4]
    rows = [data['rows'][i] for i in indices]
    images = torch.stack([image_tensor(image) for image in source_images(raw, rows)])
    clouds = []
    with h5py.File(raw / 'train.h5', 'r') as f:
        for row in rows:
            p = f['data'][row['index']].astype('float32')
            p -= p.mean(0)
            p /= np.linalg.norm(p, axis=1).max()
            clouds.append(torch.from_numpy(p))
    clouds = torch.stack(clouds)
    targets = torch.tensor([r['targets'] for r in rows])
    labels = torch.tensor([r['label'] for r in rows])
    results = []
    # Two independent restorations must produce identical optimizer updates.
    for _ in range(2):
        model.load_state_dict(checkpoint['model'])
        # Reload from disk: optimizer.step mutates tensors in its loaded state.
        state = torch.load(root / 'last.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer'])
        restore_random_state(state['random_state'])
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model.predict_features(model.encode(images), clouds, True), labels, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        optimizer.step()
        results.append([p.detach().clone() for p in parameters])
    resume_error = max(float((a-b).abs().max()) for a,b in zip(*results))
    if resume_error != 0:
        raise ValueError(f'Resume step mismatch: {resume_error}')
    best = torch.load(root / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best['model'])
    model.eval()
    export = root / 'rgb-only.onnx'
    torch.onnx.export(model, images[:1], str(export), input_names=['image'],
                      output_names=['class_logits', 'amounts'], opset_version=17,
                      dynamo=False, do_constant_folding=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    session = ort.InferenceSession(str(export), options, providers=['CPUExecutionProvider'])
    tests = [r for r in data['rows'] if r['split'] == 'test']
    selected = [tests[i] for i in (0, len(tests)//2, len(tests)-1)]
    checks = []
    for row, image in zip(selected, source_images(raw, selected)):
        tensor = image_tensor(image).unsqueeze(0)
        with torch.no_grad():
            expected = model(tensor)
        started = time.perf_counter()
        actual = session.run(None, {'image': tensor.numpy()})
        elapsed = (time.perf_counter() - started) * 1000
        for a, b in zip(expected, actual):
            np.testing.assert_allclose(a.numpy(), b, rtol=2e-4, atol=2e-3)
        checks.append({'object_id': row['object_id'], 'cpu_ms': elapsed,
                       'max_abs_error': max(float(np.abs(a.numpy()-b).max()) for a,b in zip(expected,actual))})
        if row is selected[0]:
            image.save(root / 'offline-test-image.png')
    atomic_json(root / 'deployment-check.json', {'resume_next_step_max_error': resume_error,
                'export_code_hashes': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
                'onnx': {'file': export.name, 'bytes': export.stat().st_size, 'sha256': sha256(export),
                         'input_shape': [1, 3, 224, 224], 'provider': 'CPUExecutionProvider',
                         'comparisons': checks},
                'preprocessing': {'size': [224,224], 'resize': 'PIL ImageOps.pad bilinear black',
                    'mean': [0.485,0.456,0.406], 'std': [0.229,0.224,0.225],
                    'output': 'class logits and [volume_ml, energy_kcal]; expm1 already applied'}})
    print(json.dumps({'resume_error': resume_error, 'onnx_checks': checks}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--raw', type=Path, default=Path('data/raw/metafood3d-mfp3d'))
    args = parser.parse_args()
    verify(args.model_dir, args.raw)
