"""Extract a pinned FPB YOLOv12-S mass channel from independent single RGBs on CPU."""

import argparse
import importlib
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch

from . import metafood3d_v2_phase4_support_fpb_acquire as fpb
from . import metafood3d_v2_phase4_support_fpb_expand as source
from . import metafood3d_v2_seed7_depthpro_compare as depthpro
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


ROOT = Path('.cache/fpb-yolo-research')
OUTPUT = Path('research/portionnet/metafood3d-v2-phase5-fpb-yolo-v1')
WEIGHTS = ROOT / 'YOLOv12S.pt'
WEIGHTS_SHA = '35cde167ab11e4d62a5d87bcf69f88e937972cebaf1a85869b1874e9fbe0eb1c'
COMMIT = '307a903d49ab073ed83f01c527981aafe5da59b3'
SOURCE_SHA = 'cd7e564f1d96302cf20b9a3a5ca92a126dae87af6297abf129857ba66e5f07fa'
VENDOR = ROOT / f'Multitask-Food-Portion-Estimation-{COMMIT}'
GLOBALS = ('torch.nn.modules.batchnorm.BatchNorm2d', 'torch.nn.modules.linear.Identity',
           'torch.nn.modules.container.Sequential', 'torch.nn.modules.conv.Conv2d',
           'torch.nn.modules.activation.SiLU', 'torch.nn.modules.upsampling.Upsample',
           'torch.nn.modules.container.ModuleList', 'ultralytics.nn.modules.block.A2C2f',
           'ultralytics.nn.modules.block.Bottleneck', 'ultralytics.nn.modules.block.ABlock',
           'ultralytics.nn.modules.block.C3k2', 'ultralytics.nn.modules.block.DFL',
           'ultralytics.nn.modules.block.C3k', 'ultralytics.nn.modules.head.Detect',
           'ultralytics.nn.modules.block.AAttn', 'ultralytics.nn.modules.conv.Concat',
           'ultralytics.nn.tasks.DetectionModel', 'ultralytics.nn.modules.conv.Conv')
FIELDS = ('class', 'confidence', 'mass', 'weighted_mass', 'weight_spread', 'cx', 'cy', 'width', 'height')


def load_model():
    if (sha256(WEIGHTS) != WEIGHTS_SHA or sha256(ROOT / 'fpb-yolo-307a903d.zip') != SOURCE_SHA):
        raise ValueError('Pinned official FPB checkpoint or source archive changed.')
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT.resolve())
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    sys.path[:0] = [str(VENDOR.resolve()), str((ROOT / 'deps').resolve())]
    if set(torch.serialization.get_unsafe_globals_in_checkpoint(WEIGHTS)) != set(GLOBALS):
        raise ValueError('Unexpected serialized module in external portion checkpoint.')
    allow = []
    for path in GLOBALS:
        module, name = path.rsplit('.', 1)
        allow.append(getattr(importlib.import_module(module), name))
    with torch.serialization.safe_globals(allow):
        check = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    model = check['model'].float().requires_grad_(False).eval()
    if list(model.names.values()) != fpb.class_names():
        raise ValueError('Official FPB 138-class names changed.')
    return model


@torch.inference_mode()
def predict(model, resized, size):
    pixels = torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2).float() / 255.
    raster, _ = model(pixels)
    if raster.shape[:2] != (len(resized), 143) or not raster.isfinite().all():
        raise ValueError('Expected box, gram and class scores from single RGB.')
    confidence, classify = raster[:, 5:].max(1)
    top_conf, top_ids = confidence.topk(12, dim=1)
    top_classes = classify.gather(1, top_ids)
    weights = raster[:, 4].gather(1, top_ids)
    chosen, selected = top_classes[:, 0], top_conf[:, 0]
    category = top_classes == chosen[:, None]
    valid = category * (weights > 0.) * (top_conf >= .50 * selected[:, None])
    normalized = (top_conf * valid) / (top_conf * valid).sum(1, keepdim=True).clamp_min(1.e-12)
    mean = (normalized * weights).sum(1)
    deviation = (normalized * (weights - mean[:, None]).square()).sum(1).sqrt()
    xywh = raster[:, :4].gather(2, top_ids[:, :1][:, None].expand(-1, 4, -1))[:, :, 0] / size
    result = torch.cat((torch.stack((chosen.float(), selected, weights[:, 0], mean, deviation), dim=1), xywh), dim=1)
    return result.numpy()


def resize(image, size):
    return np.asarray(ImageOps.pad(image.convert('RGB'), (size, size), method=Image.Resampling.BILINEAR, color=(114, 114, 114)))


def diagnostics(model, out):
    manifest = read_json(source.OUTPUT / 'manifest-images.json')
    names = fpb.class_names()
    rows = []
    for image in manifest['rows']:
        path = source.OUTPUT / 'source-images' / Path(image['image_file']['path']).name
        if sha256(path) != image['image_sha256']:
            raise ValueError('External supervised image digest changed.')
        with Image.open(path) as raw:
            a = predict(model, [resize(raw, 640)], 640)[0]
            b = predict(model, [resize(raw, 320)], 320)[0]
        amount, label = float(image['grams']), image['food']
        results = {}
        for size, values in ((640, a), (320, b)):
            results[str(size)] = {'top_label': names[int(values[0])], 'confidence': float(values[1]),
                                  'mass_g': float(values[2]), 'matches_annotated': names[int(values[0])] == label}
        rows.append({'image': str(path), 'label': label, 'grams': amount, 'top1': results})
    metrics = {}
    for size in ('640', '320'):
        found = [r for r in rows if r['top1'][size]['matches_annotated']]
        error = [abs(r['grams'] - r['top1'][size]['mass_g']) for r in found]
        metrics[size] = {'correct_top1': len(found), 'external_training_rows': len(rows),
                         'correctly_named_mae_g': float(np.mean(error)) if error else None}
    atomic_json(out / 'external-54-diagnostics.json', {'photos_sha256': sha256(source.OUTPUT / 'manifest-images.json'),
                'weights_sha256': WEIGHTS_SHA, 'source_commit': COMMIT, 'official_external_train_only': True,
                'rows': rows, 'metrics': metrics})
    print('FPB external training RGB diagnostic:', metrics, flush=True)


def run(args):
    torch.set_num_threads(6)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    if args.stage == 'diagnostics':
        diagnostics(model, OUTPUT)
        return
    data = Development.load(PREPARED)
    ids = data.train if args.stage == 'train' else data.val
    if args.stage == 'development':
        locked = read_json(OUTPUT / 'training-lock.json')
        if not any(row['strength'] for row in locked['choices']):
            print('Training gate selected zero. Skipped development feature extraction.', flush=True)
            return
    slots = depthpro.train_view_slots(data) if args.stage == 'train' else np.tile(np.arange(VIEWS), (len(ids), 1))
    frames = data.view_indices[ids[:, None], slots]
    rgb = data.rgb_cache()
    archive = OUTPUT / f'{args.stage}-head.npz'
    plan = {'dataset': data.fingerprint, 'ids': ids.tolist(), 'frames': frames.tolist(), 'size': args.size,
            'source_sha256': sha256(__file__), 'weights_sha256': WEIGHTS_SHA, 'model_code_commit': COMMIT,
            'model_source_archive_sha256': SOURCE_SHA, 'pixels_sha256': read_json(PREPARED / 'dataset.json')['cache_sha256']['rgb.npy'],
            'fields': list(FIELDS), 'images_per_prediction': 1, 'test_evaluations': 0}
    spec = archive.with_suffix('.json')
    if archive.exists():
        if read_json(spec) != {**plan, 'archive_sha256': sha256(archive)}:
            raise ValueError('Existing official FPB head differs from the pinned model or RGBs.')
        print('Using verified cached FPB single-image head.', flush=True)
        return
    features, sequence = [], frames.ravel()
    start = time.perf_counter()
    for first in range(0, len(sequence), args.batch):
        group = sequence[first:first + args.batch]
        pixels = [resize(Image.fromarray(image), args.size) for image in rgb[group]]
        features.append(predict(model, pixels, args.size))
        end = first + len(group)
        if first == 0 or end % (24 * args.batch) == 0 or end == len(sequence):
            print(f'FPB YOLOv12-S {end}/{len(sequence)} RGBs, elapsed {time.perf_counter() - start:.1f}s.', flush=True)
    np.savez_compressed(archive, ids=ids, frames=frames, slots=slots,
                        features=np.concatenate(features).reshape(*frames.shape, len(FIELDS)))
    atomic_json(spec, {**plan, 'archive_sha256': sha256(archive)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('diagnostics', 'train', 'development'))
    p.add_argument('--size', type=int, default=320)
    p.add_argument('--batch', type=int, default=8)
    run(p.parse_args())
