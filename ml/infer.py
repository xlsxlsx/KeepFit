"""Offline inference. Prints only JSON to stdout for the desktop bridge."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps
    manifest = json.loads((args.model_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('input') != [1, 3, 224, 224] or manifest.get('resize') != 256 or manifest.get('crop') != 224:
        raise ValueError('Unsupported input preprocessing contract.')
    labels = manifest['labels']
    with Image.open(args.image) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
        w, h = image.size
        if w <= h:
            size = (256, int(256 * h / w))
        else:
            size = (int(256 * w / h), 256)
        image = image.resize(size, Image.Resampling.BILINEAR)
        left, top = int(round((size[0] - 224) / 2)), int(round((size[1] - 224) / 2))
        image = image.crop((left, top, left + 224, top + 224))
        array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(manifest['mean'], dtype=np.float32)) / np.asarray(manifest['std'], dtype=np.float32)
    tensor = array.transpose(2, 0, 1)[None].astype(np.float32)
    session = ort.InferenceSession(str(args.model_dir / 'model.onnx'), providers=['CPUExecutionProvider'])
    logits = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
    if len(logits) != len(labels) or not np.isfinite(logits).all():
        raise ValueError('Invalid model outputs.')
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    display = manifest.get('display_labels', {})
    candidates = [{'label': display.get(labels[int(i)], labels[int(i)]), 'sourceLabel': labels[int(i)], 'confidence': float(probs[i])} for i in np.argsort(probs)[::-1][:3]]
    # ASCII JSON keeps the IPC protocol independent of the Windows console code page.
    print(json.dumps({'version': manifest['version'], 'candidates': candidates, 'needsConfirmation': True}, ensure_ascii=True))


if __name__ == '__main__':
    main()
