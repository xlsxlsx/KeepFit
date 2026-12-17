"""Check official metric Depth Anything V2 on seed-7 training images only."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import metafood3d_v2_moge3_mesh_pairs as mesh
from . import metafood3d_v2_moge3_mesh_wide as wide
from . import metafood3d_v2_seed7_mesh_virtual as prior
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-metric-depth-pilot-v1'
CACHE = Path('.cache/depth-anything-metric-pilot')
SOURCE_REVISION = 'a561b849ebae10a6f5ef49e26c83cbbcd36c71bf'
CHECKPOINT_REVISION = '3bc65d4e14a6786a61acec16453c50e12bf5f338'
CHECKPOINT_SHA = 'b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545'
CHECKPOINT_SIZE = 99222290
INPUT_SIZE = 518
RENDER_SCALES = (.82, 1., 1.18, 1.32)
ANGLES = np.array([0, 2, 5])
PAIR_OBJECTS = 48
MASK_NAMES = ('log_area_fraction', 'log_bbox_width_fraction', 'log_bbox_height_fraction', 'log_bbox_fill')
DEPTH_NAMES = ('log_depth_med', 'log_robust_depth_span', 'log_robust_depth_span_relative', 'log_projected_size',
               'log_depth_relief_proxy')


def source_protocol():
    weights = CACHE / 'depth_anything_v2_metric_hypersim_vits.pth'
    package = CACHE / 'source'
    provenance = read_json(CACHE / 'verified-source.json')
    if provenance['revision'] != SOURCE_REVISION or any(sha256(package / row['path']) != row['sha256'] for row in provenance['files']):
        raise ValueError('A pinned Depth Anything source file changed.')
    if weights.stat().st_size != CHECKPOINT_SIZE or sha256(weights) != CHECKPOINT_SHA:
        raise ValueError('A pinned Depth Anything checkpoint changed.')
    cv2_path = Path('.cache/official-moge2/deps')
    sys.path[:0] = [str((package / 'metric_depth').resolve()), str(cv2_path.resolve())]
    import cv2

    if not Path(cv2.__file__).is_relative_to(cv2_path.resolve()):
        raise ValueError('The isolated OpenCV dependency was not selected.')
    return weights, {'name': 'Depth Anything V2 metric Hypersim Small', 'source_revision': SOURCE_REVISION,
                     'source_bundle_sha256': sha256(CACHE / 'verified-source.json'), 'checkpoint_revision': CHECKPOINT_REVISION,
                     'checkpoint_sha256': CHECKPOINT_SHA, 'author_input_size': INPUT_SIZE, 'author_max_depth_m': 20,
                     'depth_prediction_dtype': 'float32', 'opencv_version': cv2.__version__,
                     'opencv_binary_sha256': sha256(cv2_path / 'cv2/cv2.pyd')}


def pair_inputs(data):
    old, _, orig_provenance = mesh.checked_items(data)
    wide_files, wide_render, wide_provenance = wide.checked_renders(data)
    eligible = {row[0]: row[1] for row in wide_files}
    originals = {row[0]: row[1] for row in old}
    valid = np.array(sorted(set(eligible) & set(originals)))
    if len(valid) != 135 or not np.isin(valid, data.train).all():
        raise ValueError('Expected the signed fixed-camera, train-only 135 render pairs.')
    rng = np.random.default_rng(7)
    selected = np.sort(rng.choice(valid, PAIR_OBJECTS, replace=False))
    inputs = [(int(row), originals[row], eligible[row]) for row in selected]
    physical = np.asarray(wide_render['angles'])[ANGLES].tolist()
    return selected, inputs, {'angle_degrees': physical, 'old': orig_provenance, 'large': wide_provenance}


def rgb_measure(image, depth):
    mask = image.max(-1) > 2
    y, x = np.nonzero(mask)
    if len(y) < 12 or not np.isfinite(depth[mask]).all() or (depth[mask] <= 0).any():
        raise ValueError('Invalid metric depth or missing visual foreground.')
    width, height = (x.max() - x.min() + 1), (y.max() - y.min() + 1)
    fraction = mask.mean()
    outline = np.log([fraction, width / mask.shape[1], height / mask.shape[0], len(y) / (width * height)])
    q05, q50, q95 = np.quantile(depth[mask].astype(np.float64), [.05, .5, .95])
    span = max(q95 - q05, 1.e-8)
    geometry = np.log([q50, span, span / q50, np.sqrt(fraction) * q50, fraction * q50 * q50 * span])
    return outline, geometry


@torch.inference_mode()
def features(model, batch, device):
    crops = [model.image2tensor(np.ascontiguousarray(rgb[..., ::-1]), INPUT_SIZE)[0] for rgb in batch]
    depth = model(torch.cat(crops).to(device, dtype=torch.float32))
    maps = F.interpolate(depth[:, None], (224, 224), mode='bilinear', align_corners=True)[:, 0].cpu().numpy()
    measured = [rgb_measure(image, pred) for image, pred in zip(batch, maps, strict=True)]
    return np.concatenate(tuple(np.stack(x) for x in zip(*measured, strict=True)), axis=-1)


def signed_mesh_geometry(data, selected):
    _, _, _, small = prior.load(data, mesh.OUTPUT)
    root = wide.OUTPUT
    newer = read_json(root / 'summary.json')
    path = root / 'features.npz'
    spec = read_json(root / 'protocol.json')
    if (newer['archive_sha256'] != sha256(path) or newer['protocol_sha256'] != sha256(root / 'protocol.json')
            or spec['model_sha256'] != small['model_sha256'] or spec['num_tokens'] != small['num_tokens']
            or spec['dataset'] != data.fingerprint or not spec['training_only']):
        raise ValueError('Incompatible MoGe-3 render descriptors.')
    with np.load(mesh.OUTPUT/'features.npz',allow_pickle=False) as base, np.load(path,allow_pickle=False) as extra:
        indexes = [{int(i): j for j, i in enumerate(src['object_ids'])} for src in (base, extra)]
        large = extra['features'][[indexes[1][int(id)] for id in selected], None]
        original = base['features'][[indexes[0][int(id)] for id in selected]]
        scale_proxy = .5 * np.concatenate((original, large), axis=1)[:, :, ANGLES, 19]
    return scale_proxy, {'mesh_pairs': small['archive_sha256'], 'wide_pairs': newer['archive_sha256']}


def paired_scale(outline, depth, moge):
    true = np.log(np.array(RENDER_SCALES))[[0, 2, 3]][None, :, None]
    signals = {'foreground': .5 * outline[..., 0], 'moge3_projected_size': moge,
               'depth_anything_v2_projected_size': depth[..., 3], 'depth_anything_v2_depth_only': depth[..., 0]}
    results, differences = {}, {}
    for name, signal in signals.items():
        change = signal[:, [0, 2, 3]] - signal[:, [1]]
        delta = np.abs(change - true).mean((1, 2))
        differences[name] = delta
        results[name] = {'log_linear_scale_mae': float(delta.mean()),
                         'scale_sign_accuracy': float((np.sign(change) == np.sign(true)).mean()),
                         'median_linear_elasticity': float(np.median(change/true)),
                         'log_linear_scale_mae_by_scale': np.abs(change-true).mean((0, 2)).tolist()}
    rng = np.random.default_rng(7)
    repl = rng.integers(0, PAIR_OBJECTS, size=(10000, PAIR_OBJECTS))
    for control in ('foreground', 'moge3_projected_size'):
        change = differences['depth_anything_v2_projected_size'] - differences[control]
        results[f'depth_anything_vs_{control}'] = {'change_in_log_linear_scale_mae': float(change.mean()),
                                               'paired_object_ci95': np.quantile(change[repl].mean(1), [.025,.975]).tolist()}
    return results


def standard_kernel(raw, fit, held):
    q = np.quantile(raw[fit], [.05, .5, .95], axis=0)
    x = ((raw - q[1]) / ((q[2] - q[0]) / 3.2897).clip(.025)).clip(-5.,5.)
    return prior.geometry_kernel(x[fit], x[fit]), prior.geometry_kernel(x[held], x[fit])


def rgb_kernel(rgb, fit, held):
    trained, query = 0., 0.
    for values, weight in zip(rgb, (.5,.25,.25),strict=True):
        center = values[fit].mean(0)
        x, q = common.unit(values[fit]-center), common.unit(values[held]-center)
        a,b = x @ x.T, q @ x.T
        trained += weight * (a + np.exp(3.*(a-1.)))
        query += weight * (b + np.exp(3.*(b-1.)))
    return trained, query


def volume_oof(data, views, silhouette, geometry, moge, rgb):
    target = data.targets[data.train, 0].astype(np.float64)
    recipes = {'rgb_foreground': (0.,0.), 'rgb_foreground_moge3': (.3,0.),
               'rgb_foreground_depth_anything_v2': (0.,.3), 'rgb_foreground_moge3_and_depth_anything_v2': (.3,.3)}
    table = {name: np.full(len(views),np.nan) for name in recipes}
    scopes=[]
    for fit, held in data.folds(7):
        f,h=np.searchsorted(data.train,fit),np.searchsorted(data.train,held)
        kval, cross = rgb_kernel(rgb, f, h)
        m, mq = standard_kernel(silhouette, f, h)
        b, bq = standard_kernel(moge, f, h)
        d, dq = standard_kernel(geometry, f, h)
        for name, (a,z) in recipes.items():
            log, _ = common.readout(kval + .4*m + a*b + z*d, cross + .4*mq + a*bq + z*dq, np.log1p(target[f]))
            table[name][h] = np.expm1(log.clip(0.,9.3))
        scopes.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
    report = {name: {'volume_mae_ml': float(np.abs(pred-target).mean()), 'fold_volume_mae_ml':
              [float(np.abs(pred[slots]-target[slots]).mean()) for slots in
               (np.searchsorted(data.train,row['held_ids']) for row in scopes)]} for name,pred in table.items()}
    compare = np.abs(table['rgb_foreground_moge3_and_depth_anything_v2'] - target) - np.abs(table['rgb_foreground_moge3'] - target)
    rng = np.random.default_rng(7)
    reps = rng.integers(0,len(compare),(10000,len(compare)))
    effect = {'change_ml': float(compare.mean()), 'paired_object_ci95_ml': np.quantile(compare[reps].mean(1), [.025,.975]).tolist(),
              'fold_change_ml': [float(compare[np.searchsorted(data.train,row['held_ids'])].mean()) for row in scopes]}
    return report, effect, table, scopes


def run(args):
    torch.set_num_threads(3)
    weights, model_stamp = source_protocol()
    from depth_anything_v2.dpt import DepthAnythingV2

    data = Development.load(common.PREPARED)
    selected, renders, mesh_stamp = pair_inputs(data)
    rgb_cache = data.rgb_cache()
    view_number = np.random.default_rng(7).integers(0, VIEWS, size=len(data.train))
    original_ids = data.view_indices[data.train, view_number]
    chosen_moge, mesh_features = signed_mesh_geometry(data, selected)
    moge, dense_stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    rgb, _, dino_digest = common.rgb_inputs(data)
    original_rgb = [key[data.train, view_number] for key in rgb]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    protocol = out / 'protocol.json'
    atomic_json(protocol, {'dataset': data.fingerprint, 'seed': 7, 'script_sha256': sha256(Path(__file__)), 'training_only': True,
                'development_images': 0, 'test_images': 0, 'images_per_prediction': 1, 'pair_object_ids': selected.tolist(),
                'pair_scales': list(RENDER_SCALES), 'paired_angle_slots': ANGLES.tolist(), 'original_object_ids': data.train.tolist(),
                'original_view_slots': view_number.tolist(), 'original_view_storage_ids': original_ids.tolist(),
                'original_rgb_cache_sha256': dense_stamp['input_rgb_sha256'], 'depth': model_stamp,
                'mesh_sources': mesh_stamp, 'moge3_pair_features_sha256': mesh_features,
                'moge3_original_features_sha256': dense_stamp['features_sha256'], 'dino_sha256': dino_digest,
                'inputs_for_model': ['original single RGB', 'same camera synthetic RGB'], 'original_mask_features': list(MASK_NAMES),
                'depth_features': list(DEPTH_NAMES), 'fit_target': 'only original training volume',
                'pair_reference': 'ground-truth applied synthetic linear scale, same angle relative to 1.00',
                'fit_criteria': 'frozen train-only grouped OOF, same fixed kernels', 'data_devices': 'cuda model, CPU analysis'})
    device = torch.device('cuda')
    model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48,96,192,384], max_depth=20.)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    model = model.to(device).eval().requires_grad_(False)
    torch.cuda.reset_peak_memory_stats(device)
    paired = []
    for start in range(0,len(renders),8):
        batch=[]
        for _, small, big in renders[start:start+8]:
            with np.load(small,allow_pickle=False) as original, np.load(big,allow_pickle=False) as newer:
                batch.append(np.concatenate((original['rgb'][:,ANGLES], newer['rgb'][None,ANGLES]),axis=0))
        frames = np.concatenate(batch).reshape(-1,224,224,3)
        paired.extend(features(model, frames[i:i+args.batch], device) for i in range(0,len(frames),args.batch))
        print(f'Official depth paired train meshes {min(start+8,len(renders))}/{len(renders)}.', flush=True)
    ordinary=[]
    for i in range(0,len(original_ids),args.batch):
        ordinary.append(features(model, rgb_cache[original_ids[i:i+args.batch]], device))
        if i % 96 == 0 or i+args.batch >= len(original_ids):
            print(f'Official depth one RGB per train object {min(i+args.batch,len(original_ids))}/{len(original_ids)}.',flush=True)
    peak = float(torch.cuda.max_memory_allocated(device) / 2**20)
    del model
    paired_raw = np.concatenate(paired).reshape(len(selected),len(RENDER_SCALES),len(ANGLES),-1)
    original_raw = np.concatenate(ordinary)
    k=len(MASK_NAMES)
    replay=out/'raw-probes.npz'
    np.savez(replay, pair_ids=selected, pair=paired_raw, moge_pair_size=chosen_moge, original_ids=data.train,
             original_view_slots=view_number, original=original_raw)
    scale = paired_scale(paired_raw[...,:k], paired_raw[...,k:], chosen_moge)
    volume, effect, ledger, folds = volume_oof(data, view_number, original_raw[:,:k], original_raw[:,k:],
                                             moge[data.train,view_number], original_rgb)
    oof=out/'training-oof.npz'
    np.savez(oof, ids=data.train, view_slots=view_number, **ledger)
    atomic_json(out/'results.json',{'protocol_sha256':sha256(protocol),'raw_probes_sha256':sha256(replay),
                'training_oof_sha256':sha256(oof),'paired_linear_scale':scale,'training_oof_volume':volume,
                'augment_moge3_training_oof_effect':effect,'folds':folds,'cuda_peak_mib':peak,
                'development_images':0,'test_images':0})
    print('Scale:',scale,flush=True)
    print('Original volume OOF:',volume,effect,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--batch',type=int,default=8)
    run(p.parse_args())
