"""Measure MoGe-3 features on fixed-camera, paired training mesh sizes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_moge3_dense_features import WEIGHTS, WEIGHT_SHA256, load_dense_model
from .metafood3d_v2_moge_features import DEPENDENCIES, FEATURE_NAMES, cache_part, measure
from .metafood3d_v2_under30 import Development


STUDY = Path('research/portionnet/metafood3d-v2-mesh-scale-v1')
RENDERS = Path('data/prepared/metafood3d-v2-mesh-scale-v1')
OUTPUT = Path('research/portionnet/metafood3d-v2-moge3-mesh-pairs-v1')


def checked_items(data):
    source = STUDY / 'render-manifest.json'
    reviewed = STUDY / 'mesh-review.json'
    manifest, review = read_json(source), read_json(reviewed)
    if (review['render_manifest_sha256'] != sha256(source) or manifest['dataset_fingerprint'] != data.fingerprint
            or manifest['seed'] != 7 or review['reviewed_meshes'] != len(manifest['accepted'])):
        raise ValueError('Paired mesh source or eligibility record changed.')
    train = {data.objects[i]['object_id']: int(i) for i in data.train}
    items = []
    for row in manifest['accepted']:
        identity = row['object_id']
        if identity in review['exclusions']:
            continue
        path = RENDERS / row['file']
        if identity not in train or sha256(path) != row['render_sha256']:
            raise ValueError(f'An auxiliary render is not from the original training split: {identity}.')
        items.append((train[identity], path, row['render_sha256']))
    if len(items) != len({i for i, _, _ in items}):
        raise ValueError('Repeated specimen in the paired training meshes.')
    return items, manifest, {'render_manifest_sha256': sha256(source), 'review_sha256': sha256(reviewed)}


@torch.inference_mode()
def extract(args):
    torch.set_num_threads(3)
    if sha256(WEIGHTS) != WEIGHT_SHA256:
        raise ValueError('Official MoGe-3 weight release changed.')
    data = Development.load(PREPARED)
    items, source, provenance = checked_items(data)
    scales = np.asarray(source['linear_scales'], np.float32)
    angles = np.asarray(source['angles'], np.int16)
    rows = [i for i, _, _ in items]
    shape = (len(items), len(scales), len(angles), len(FEATURE_NAMES))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    info = {'seed': 7, 'dataset': data.fingerprint, 'model_sha256': WEIGHT_SHA256, 'num_tokens': 1225,
            'refine_steps': 0, 'test_evaluations': 0, 'development_evaluations': 0, 'training_only': True,
            'source_sha256': sha256(Path(__file__)), 'source_identities': rows,
            'source_render_sha256': [digest for _, _, digest in items], 'features': list(FEATURE_NAMES), **provenance}
    protocol = out / 'protocol.json'
    if protocol.exists() and read_json(protocol) != info:
        raise ValueError('The render extraction was prepared with a different protocol.')
    atomic_json(protocol, info)
    archive, summary = out / 'features.npz', out / 'summary.json'
    if archive.exists() and summary.exists() and read_json(summary)['archive_sha256'] == sha256(archive):
        return
    partial = out / 'partial.npy'
    previous = np.load(partial, allow_pickle=False) if partial.exists() else np.empty((0, *shape[1:]), np.float32)
    if previous.ndim != 4 or previous.shape[1:] != shape[1:] or len(previous) > len(items):
        raise ValueError('Rendered mesh feature staging has a different shape.')
    table = np.empty(shape, np.float32)
    table[:len(previous)] = previous
    device = torch.device('cuda')
    model = load_dense_model(WEIGHTS, DEPENDENCIES, device)
    for start in range(len(previous), len(items), 8):
        stop = min(start + 8, len(items))
        frames = []
        for _, path, _ in items[start:stop]:
            with np.load(path, allow_pickle=False) as store:
                rgb = store['rgb']
            if rgb.shape != (len(scales), len(angles), 224, 224, 3) or rgb.dtype != np.uint8:
                raise ValueError('Expected the reviewed RGB at every fixed scale and angle.')
            frames.append(rgb.reshape(-1, 224, 224, 3))
        values = []
        stacked = np.concatenate(frames)
        for rgb in np.split(stacked, np.arange(args.batch, len(stacked), args.batch)):
            pixels = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float().div_(255.)
            pred = model.infer(pixels, num_tokens=1225, use_fp16=True, apply_mask=False)
            geometry = {name: array.cpu().numpy() for name, array in pred.items()}
            values.extend(measure(frame, geometry, i) for i, frame in enumerate(rgb))
        table[start:stop] = np.asarray(values).reshape(stop - start, *shape[1:])
        cache_part(partial, table[:stop])
        print(f'MoGe-3 training mesh pairs {stop}/{len(items)} specimens.', flush=True)
    if not np.isfinite(table).all():
        raise ValueError('Nonfinite descriptor in the paired auxiliary meshes.')
    staged = archive.with_suffix('.tmp.npz')
    np.savez(staged, object_ids=np.asarray(rows), scales=scales, angles=angles, features=table)
    staged.replace(archive)
    atomic_json(summary, {**info, 'archive_sha256': sha256(archive), 'protocol_sha256': sha256(protocol), 'shape': list(shape)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=16)
    extract(parser.parse_args())
