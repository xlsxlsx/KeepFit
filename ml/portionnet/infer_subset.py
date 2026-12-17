"""Offline CPU inference for the isolated preflight artifact."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def infer(model_dir, image_path):
    labels = json.loads((model_dir / 'dataset.json').read_text(encoding='utf-8'))['labels']
    options = ort.SessionOptions()
    options.intra_op_num_threads = 8
    session = ort.InferenceSession(str(model_dir / 'rgb-only.onnx'), options,
                                   providers=['CPUExecutionProvider'])
    with Image.open(image_path) as image:
        image = ImageOps.pad(ImageOps.exif_transpose(image).convert('RGB'), (224, 224),
                             method=Image.Resampling.BILINEAR, color=(0, 0, 0))
        tensor = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255
    tensor = (tensor - np.array([0.485,0.456,0.406], dtype=np.float32)[:,None,None])
    tensor /= np.array([0.229,0.224,0.225], dtype=np.float32)[:,None,None]
    logits, amounts = session.run(None, {'image': tensor[None]})
    if not np.isfinite(logits).all() or not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError('Invalid model output')
    probabilities = np.exp(logits[0] - logits[0].max())
    probabilities /= probabilities.sum()
    ids = np.argsort(probabilities)[::-1][:5]
    return {'profile': 'mfp3d-gt-subset-preflight', 'needs_confirmation': True,
            'volume_ml': float(amounts[0, 0]), 'energy_kcal': float(amounts[0, 1]),
            'candidates': [{'name': labels[i], 'score': float(probabilities[i])} for i in ids],
            'usage': 'pipeline validation only'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(infer(args.model_dir, args.image), ensure_ascii=False, allow_nan=False))
