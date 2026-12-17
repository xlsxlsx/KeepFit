"""Extract MoGe-3 descriptors from the actual 1.32x training renders."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_mesh_wide_render as renders
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_moge3_dense_features import WEIGHTS, WEIGHT_SHA256, load_dense_model
from .metafood3d_v2_moge_features import DEPENDENCIES, FEATURE_NAMES, cache_part, measure
from .metafood3d_v2_under30 import Development


OUTPUT = Path('research/portionnet/metafood3d-v2-moge3-mesh-wide-v1')
TOKENS = 1225


def checked_renders(data, study=renders.OUTPUT, directory=renders.RENDERS):
    previous, original, provenance = renders.prior_sources(data)
    manifest_path = study / 'render-manifest.json'
    protocol_path = study / 'protocol.json'
    manifest, protocol = read_json(manifest_path), read_json(protocol_path)
    if (protocol != {key: manifest[key] for key in protocol} or manifest['protocol_sha256'] != sha256(protocol_path)
            or protocol['source_sha256'] != sha256(Path(renders.__file__)) or protocol['seed'] != 7
            or not protocol['training_only'] or protocol['test_evaluations'] or protocol['development_evaluations']
            or protocol['dataset'] != data.fingerprint or protocol['added_scale'] != renders.SCALE
            or protocol['renderer'] != original['renderer'] or protocol['fov_deg'] != original['fov_deg']
            or protocol['angles'] != original['angles'] or protocol['raster_source_sha256'] != original['raster_source_sha256']
            or any(protocol[k] != v for k, v in provenance.items())):
        raise ValueError('The larger-scale raster cache does not match the signed reviewed render protocol.')
    accepted, rejected = manifest['accepted'], manifest['rejected']
    rows = {row['local_index']: row for row in accepted + rejected}
    expected = [local for local, _, _ in previous]
    if (len(rows) != len(accepted) + len(rejected) or set(rows) != set(expected)
            or protocol['attempted_object_indices'] != expected or len(accepted) * 8 != manifest['rendered_rgb_count']):
        raise ValueError('Larger renders include an unknown object or omit a reviewed object without a rejection.')
    items = []
    for local, _, prior in previous:
        record = rows[local]
        if (any(record[key] != prior[key] for key in ('object_id', 'mesh', 'texture', 'mesh_crc32', 'texture_crc32',
                'camera_distance_in_source_lengths', 'original_obj_extents', 'triangles'))
                or record['prior_render_sha256'] != prior['render_sha256']):
            raise ValueError(f'Rendered specimen {prior["object_id"]} has mismatched camera, texture or geometry.')
        if 'rejection' in record:
            continue
        path = directory / record['file']
        if record['file'] != prior['file'] or sha256(path) != record['render_sha256'] or record['clipped_angle_indices']:
            raise ValueError(f'Rendered specimen {prior["object_id"]} does not match its accepted raster.')
        items.append((local, path, record['render_sha256']))
    if [row[0] for row in items] != [row['local_index'] for row in accepted]:
        raise ValueError('Accepted raster records are out of source order.')
    return items, manifest, {'wide_manifest_sha256': sha256(manifest_path), 'wide_protocol_sha256': sha256(protocol_path), **provenance}


def feature_protocol(data, items, provenance):
    return {'dataset': data.fingerprint, 'seed': 7, 'training_only': True, 'test_evaluations': 0,
            'development_evaluations': 0, 'model_sha256': WEIGHT_SHA256, 'num_tokens': TOKENS, 'refine_steps': 0,
            'feature_source_sha256': sha256(Path(__file__)), 'source_indices': [local for local, _, _ in items],
            'render_sha256': [digest for _, _, digest in items], 'added_scale': renders.SCALE,
            'features': list(FEATURE_NAMES), **provenance}


@torch.inference_mode()
def extract(args):
    torch.set_num_threads(3)
    if sha256(WEIGHTS) != WEIGHT_SHA256 or args.batch < 1:
        raise ValueError('Expected the exact original MoGe-3 release and a positive batch size.')
    data = Development.load(PREPARED)
    items, render, provenance = checked_renders(data, args.study, args.renders)
    angles = np.asarray(render['angles'], np.int16)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    spec, summary, target = out / 'protocol.json', out / 'summary.json', out / 'features.npz'
    protocol = feature_protocol(data, items, provenance)
    if spec.exists() and read_json(spec) != protocol:
        raise ValueError('The existing MoGe-3 working directory has different inputs.')
    atomic_json(spec, protocol)
    if target.exists() and summary.exists() and read_json(summary)['archive_sha256'] == sha256(target):
        return
    partial = out / 'partial.npy'
    height = renders.rendering.SIZE
    tail = (len(angles), len(FEATURE_NAMES))
    previous = np.load(partial, allow_pickle=False) if partial.exists() else np.empty((0, *tail), dtype=np.float32)
    if previous.ndim != 3 or previous.shape[1:] != tail or len(previous) > len(items) or not np.isfinite(previous).all():
        raise ValueError('Staged MoGe-3 feature file has a different shape.')
    table = np.empty((len(items), *tail), dtype=np.float32)
    table[:len(previous)] = previous
    device = torch.device('cuda')
    model = load_dense_model(WEIGHTS, DEPENDENCIES, device)
    for start in range(len(previous), len(items), 8):
        stop = min(start + 8, len(items))
        frames = []
        for _, path, _ in items[start:stop]:
            with np.load(path, allow_pickle=False) as store:
                rgb = store['rgb']
            if rgb.shape != (len(angles), height, height, 3) or rgb.dtype != np.uint8:
                raise ValueError('Larger-scale raster contains a malformed RGB row.')
            frames.append(rgb)
        values = []
        stacked = np.concatenate(frames)
        for rgb in np.split(stacked, np.arange(args.batch, len(stacked), args.batch)):
            pixels = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float().div_(255.)
            pred = model.infer(pixels, num_tokens=TOKENS, use_fp16=True, apply_mask=False)
            geometry = {key: field.cpu().numpy() for key, field in pred.items()}
            values.extend(measure(frame, geometry, i) for i, frame in enumerate(rgb))
        table[start:stop] = np.asarray(values).reshape(stop - start, *tail)
        cache_part(partial, table[:stop])
        print(f'MoGe-3 real 1.32× training meshes {stop}/{len(items)}.', flush=True)
    if not np.isfinite(table).all():
        raise ValueError('The real larger-scale feature pack contains nonfinite geometry.')
    temporary = target.with_suffix('.tmp.npz')
    np.savez(temporary, object_ids=np.asarray(protocol['source_indices']), angles=angles, features=table)
    temporary.replace(target)
    atomic_json(summary, {**protocol, 'archive_sha256': sha256(target), 'protocol_sha256': sha256(spec), 'shape': list(table.shape)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, default=renders.OUTPUT)
    p.add_argument('--renders', type=Path, default=renders.RENDERS)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--batch', type=int, default=16)
    extract(p.parse_args())
