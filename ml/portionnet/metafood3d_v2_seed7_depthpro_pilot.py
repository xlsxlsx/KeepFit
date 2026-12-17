"""Probe official Apple Depth Pro on a locked subset of original training RGB only."""

import argparse
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import metafood3d_v2_moge3_mesh_pairs as pairs
from . import metafood3d_v2_seed7_mesh_virtual as mesh
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_under30 import Development
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-depthpro-pilot-v1'
SUPPORT = Path('.cache/apple-depthpro-research')
SOURCE_COMMIT = '9e65e4dbe9568d23c546fcec53302b10445e109e'
SOURCE = SUPPORT / f'ml-depth-pro-{SOURCE_COMMIT}'
WEIGHTS = SUPPORT / 'depth_pro.pt'
WEIGHT_SHA = '3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce'
WEIGHT_BYTES = 1904446787
WEIGHT_URL = 'https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt'
MODEL_URL = 'https://huggingface.co/apple/DepthPro/blob/main/depth_pro.pt'
LARGE = 187.
PER_FOLD = 12
PER_PAIR = 12
PENALTY = .18
SEED = 7
MIN_FOLD_WINS = 4
MIN_REL_GAIN = .05
DESC = ['log_depth_median_m', 'log_focal_px', 'log_projected_area_m2', 'log_pca_box_ml',
        'log_relief_ml', 'log_depth_span_m', 'valid_foreground_fraction']
MOGE = (6, 19, 18, 20)


def sample(data):
    ids, _, _, geometry = mesh.load(data, pairs.OUTPUT)
    items, manifest, proof = pairs.checked_items(data)
    if not np.array_equal(ids, [row[0] for row in items]) or not np.allclose(manifest['linear_scales'], (.82, 1., 1.18)):
        raise ValueError('The reviewed fixed camera pair archive must retain its original objects and scale order.')
    mass = training_mass(data)
    rng = np.random.default_rng(SEED)
    original = []
    for no, (_, held) in enumerate(data.folds(SEED), 1):
        for eligible in (held[mass[held] < LARGE], held[mass[held] >= LARGE]):
            for idx in sorted(rng.choice(eligible, PER_FOLD, replace=False).tolist()):
                original.append({'id': idx, 'view': int(rng.integers(data.view_indices.shape[1])), 'fold': no})
    paired = []
    for eligible in (ids[mass[ids] < LARGE], ids[mass[ids] >= LARGE]):
        for idx in sorted(rng.choice(eligible, PER_PAIR, replace=False).tolist()):
            angles = sorted(rng.choice(len(manifest['angles']), 2, replace=False).tolist())
            paired.append({'id': idx, 'angles': angles})
    used = {row['id'] for row in (*original, *paired)}
    if not used <= set(data.train):
        raise ValueError('A development or reserve object entered the pilot.')
    rendered = {idx: {'path': str(path), 'sha256': value} for idx, path, value in items}
    plan = {'dataset': data.fingerprint, 'seed': SEED, 'train_only': True, 'development_rows': 0, 'test_rows': 0,
            'source_sha256': sha256(Path(__file__)), 'official_source_commit': SOURCE_COMMIT,
            'official_source_zip_sha256': sha256(SUPPORT / 'apple-source-9e65e4db.zip'),
            'official_code_license_sha256': sha256(SOURCE / 'LICENSE'), 'official_checkpoint_sha256': WEIGHT_SHA,
            'author_model_page': MODEL_URL, 'author_weight_url': WEIGHT_URL,
            'model_license': 'Apple AMLR model license, non-commercial research only', 'geometry_sha256': geometry['archive_sha256'],
            'scales': manifest['linear_scales'], 'camera_angles': manifest['angles'], 'pixel_threshold': 2,
            'ridge_penalty': PENALTY, 'promotion_criteria': {'volume_mae_relative_gain': MIN_REL_GAIN, 'min_fold_wins': MIN_FOLD_WINS},
            'real': original, 'pairs': paired, 'paired_render_sources': {str(p['id']): rendered[p['id']] for p in paired}, **proof}
    return plan, mass


def load_model(device):
    if WEIGHTS.stat().st_size != WEIGHT_BYTES or sha256(WEIGHTS) != WEIGHT_SHA:
        raise ValueError('The weight file does not match the published Apple model pointer.')
    paths = (SUPPORT / 'deps', SOURCE / 'src', Path('.cache/official-moge2/hub-deps'))
    sys.path[:0] = [str(path.resolve()) for path in paths]
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT, create_model_and_transforms

    with torch.device('meta'):
        model, _ = create_model_and_transforms(replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None), device=torch.device('meta'))
    state = torch.load(WEIGHTS, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device, dtype=torch.half), len(state)


def analyze_frame(rgb, depth, f_px):
    foreground = rgb.max(-1) > 2
    valid = foreground & np.isfinite(depth) & (depth > 0.)
    if valid.sum() < 48 or not np.isfinite(f_px) or f_px <= 0.:
        raise ValueError('Model gave unusable focal length or masked metric depth.')
    h, w = depth.shape
    y, x = np.nonzero(valid)
    z = depth[valid].astype(np.float64)
    d05, d50, d95 = np.quantile(z, (.05, .50, .95))
    xyz = np.column_stack(((x - (w - 1) * .5) / f_px * z, (y - (h - 1) * .5) / f_px * z, z))
    xyz = xyz[::max(1, len(xyz) // 2048)]
    centered = xyz - xyz.mean(0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    widths = np.subtract(*np.quantile(centered @ axes, (.95, .05), axis=0))
    area_pixel = z ** 2 / f_px ** 2
    relief = (area_pixel * np.clip(d95 - z, 0., max(d95 - d05, 0.))).sum() * 1.e6
    dims = np.log(np.clip([d50, f_px, area_pixel.sum(), widths.prod() * 1.e6, relief, d95 - d05], 1.e-8, 1.e8))
    return np.r_[dims, valid.sum() / foreground.sum()]


@torch.inference_mode()
def infer(data, plan, output):
    torch.set_num_threads(4)
    seed_everything(SEED)
    device = torch.device('cuda')
    started = time.perf_counter()
    model, weights = load_model(device)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    torch.cuda.reset_peak_memory_stats()
    pixel_cache = data.rgb_cache()
    timings, descriptors, paired_values, pixel_counts = [], [], [], []

    def evaluate(rgb):
        t0 = time.perf_counter()
        raw = torch.from_numpy(np.array(rgb, copy=True)).to(device=device).permute(2, 0, 1)
        image = ((raw.float() / 255. - .5) / .5).half()
        prediction = model.infer(image)
        depth = prediction['depth'].float().cpu().numpy()
        focal = float(prediction['focallength_px'].float().cpu().item())
        metrics = analyze_frame(rgb, depth, focal)
        timings.append(time.perf_counter() - t0)
        return metrics

    for record in plan['real']:
        descriptors.append(evaluate(pixel_cache[data.view_indices[record['id'], record['view']]]))
        if len(descriptors) % 20 == 0:
            print(f'Apple Depth Pro original training RGB: {len(descriptors)}/{len(plan["real"])}.', flush=True)
    for record in plan['pairs']:
        origin = plan['paired_render_sources'][str(record['id'])]
        if sha256(origin['path']) != origin['sha256']:
            raise ValueError('An auxiliary mesh changed after the selection was signed.')
        with np.load(origin['path'], allow_pickle=False) as npz:
            views = npz['rgb'][:, record['angles']]
        group = [[evaluate(rgb) for rgb in volume] for volume in views]
        paired_values.append(group)
        pixel_counts.append((views.max(-1) > 2).sum((-2, -1)))
        if len(paired_values) % 6 == 0:
            print(f'Apple Depth Pro true training scales: {len(paired_values)}/{len(plan["pairs"])} objects.', flush=True)
    stage = output / 'geometry.npz'
    np.savez(stage, real_ids=[x['id'] for x in plan['real']], real_views=[x['view'] for x in plan['real']],
             paired_ids=[x['id'] for x in plan['pairs']], paired_angles=[x['angles'] for x in plan['pairs']],
             real=np.stack(descriptors), paired=np.asarray(paired_values), paired_mask_pixels=np.stack(pixel_counts), seconds=timings)
    atomic_json(output / 'geometry.json', {'archive_sha256': sha256(stage), 'training_only': True,
                'weight_sha256': WEIGHT_SHA, 'plan_sha256': sha256(output / 'plan.json'), 'fields': DESC,
                'loaded_weight_entries': weights, 'network_size': model.img_size, 'precision': 'torch.float16',
                'pinned_runtime': {'torch': torch.__version__, 'numpy': np.__version__, 'timm': version('timm'),
                                   'pillow-heif': version('pillow-heif'), 'safetensors': version('safetensors')},
                'model_load_seconds': load_seconds, 'peak_cuda_mib': torch.cuda.max_memory_allocated() / (1024 ** 2),
                'num_images': len(timings), 'seconds_per_image_p50_p95': np.quantile(timings, (.5, .95)).tolist(),
                'mean_seconds_per_image_after_first': float(np.mean(timings[1:]))})


def fit_volume(fit, held, label):
    center, std = fit.mean(0), fit.std(0).clip(.04)
    train, check = [((value - center) / std).clip(-5, 5) for value in (fit, held)]
    y = np.log1p(label)
    middle = y.mean()
    weight = np.linalg.solve(train.T @ train + PENALTY * len(fit) * np.eye(train.shape[1]), train.T @ (y - middle))
    return np.expm1((middle + check @ weight).clip(0., 9.3))


def response(values, target):
    change = values[:, 2] - values[:, 0]
    return {'median_log_change': float(np.median(change)), 'mean_absolute_log_error': float(np.abs(change - target).mean()),
            'positive_pair_fraction': float((change > 0.).mean()), 'target_log_change': float(target)}


def score(data, plan, mass, output):
    npz = output / 'geometry.npz'
    signed = read_json(output / 'geometry.json')
    if signed['archive_sha256'] != sha256(npz) or signed['plan_sha256'] != sha256(output / 'plan.json') or signed['fields'] != DESC:
        raise ValueError('The pilot values no longer correspond to the exact prospective plan.')
    with np.load(npz, allow_pickle=False) as archive:
        original, views, pair, angles = [archive[k] for k in ('real_ids', 'real_views', 'paired_ids', 'paired_angles')]
        depth, rescaled, pixels = [archive[k] for k in ('real', 'paired', 'paired_mask_pixels')]
    if (not np.array_equal(original, [x['id'] for x in plan['real']]) or not np.array_equal(views, [x['view'] for x in plan['real']])
            or not np.array_equal(pair, [x['id'] for x in plan['pairs']]) or not np.array_equal(angles, [x['angles'] for x in plan['pairs']])
            or not np.isin(np.r_[original, pair], data.train).all() or not np.isfinite(depth).all() or not np.isfinite(rescaled).all()):
        raise ValueError('The archive has invalid training image identities or metric depth.')
    _, outline, _ = common.rgb_inputs(data)
    moge_cache, moge_signed = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    mo = moge_cache[original, views][:, MOGE].astype(np.float64)
    shape = outline[original, views, :16].astype(np.float64)
    arm = {'foreground': shape, 'moge3': np.column_stack((shape, mo)),
           'depthpro': np.column_stack((shape, depth[:, :6])),
           'moge3-plus-depthpro-distance': np.column_stack((shape, mo, depth[:, 0])),
           'moge3-plus-depthpro': np.column_stack((shape, mo, depth[:, :6]))}
    groups = np.asarray([x['fold'] for x in plan['real']])
    targets = data.targets[original, 0]
    prediction, results = {}, {}
    for key, value in arm.items():
        est = np.empty(len(original))
        for fold, (fit, check) in enumerate(data.folds(SEED), 1):
            held = groups == fold
            if not np.isin(original[held], check).all() or not np.isin(original[~held], fit).all():
                raise ValueError('A training specimen is misaligned with the original object-disjoint fold.')
            est[held] = fit_volume(value[~held], value[held], targets[~held])
        error = np.abs(est - targets)
        prediction[key] = est
        results[key] = {'volume_mae_ml': float(error.mean()), 'tail_volume_mae_ml': float(error[mass[original] >= LARGE].mean()),
                        'fold_volume_mae_ml': [float(error[groups == i].mean()) for i in range(1, 6)]}
    ref = results['moge3']
    best = min((key for key in results if key.startswith('moge3-plus')), key=lambda k: results[k]['volume_mae_ml'])
    gain = 1. - results[best]['volume_mae_ml'] / ref['volume_mae_ml']
    wins = int((np.asarray(results[best]['fold_volume_mae_ml']) < ref['fold_volume_mae_ml']).sum())
    checkpoints = {}
    for key, col in (('depthpro_depth', depth[:, 0]), ('depthpro_area', depth[:, 2]), ('depthpro_box', depth[:, 3]),
                     ('moge3_depth', mo[:, 0]), ('moge3_area', mo[:, 1]), ('moge3_box', mo[:, 2]), ('foreground_area', shape[:, 0])):
        checkpoints[key] = float(np.corrcoef(col, np.log1p(targets))[0, 1])
    with np.load(pairs.OUTPUT / 'features.npz', allow_pickle=False) as stored:
        slot = {int(idx): pos for pos, idx in enumerate(stored['object_ids'])}
        mo = np.stack([stored['features'][slot[int(idx)]][:, index, :] for idx, index in zip(pair, angles, strict=True)])
    exp_area, exp_vol = 2. * np.log(1.18 / .82), 3. * np.log(1.18 / .82)
    scores = {'foreground_area': response(np.log(pixels), exp_area), 'moge3_area': response(mo[..., 19], exp_area),
              'depthpro_area': response(rescaled[..., 2], exp_area), 'moge3_box': response(mo[..., 18], exp_vol),
              'depthpro_box': response(rescaled[..., 3], exp_vol), 'depthpro_relief': response(rescaled[..., 4], exp_vol),
              'depthpro_median_depth': response(rescaled[..., 0], 0.), 'moge3_median_depth': response(mo[..., 6], 0.)}
    np.savez(output / 'volume-oof.npz', ids=original, views=views, folds=groups, **prediction)
    summary = {'seed': SEED, 'dataset': data.fingerprint, 'training_only': True, 'development_evaluations': 0, 'test_evaluations': 0,
               'real_predicted_objects': len(original), 'paired_objects': len(pair), 'paired_angles_per_object': int(angles.shape[1]),
               'geometry_archive_sha256': signed['archive_sha256'], 'original_moge3_sha256': moge_signed['features_sha256'],
               'training_oof_sha256': sha256(output / 'volume-oof.npz'), 'volume_oof': results, 'log_volume_correlations': checkpoints,
               'paired_scale_response': scores, 'promote': gain >= MIN_REL_GAIN and wins >= MIN_FOLD_WINS,
               'best_addition': best, 'relative_gain': gain, 'fold_wins': wins, 'runtime': signed}
    atomic_json(output / 'results.json', summary)
    print(summary['volume_oof'], summary['promote'], flush=True)


def run(args):
    data = Development.load(common.PREPARED)
    plan, mass = sample(data)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / 'plan.json'
    if args.stage == 'register':
        if lock.exists() and read_json(lock) != plan:
            raise ValueError('A different study is already registered in this path.')
        atomic_json(lock, plan)
        print(f'Locked Apple Depth Pro pilot {sha256(lock)}.', flush=True)
    elif read_json(lock) != plan:
        raise ValueError('The code or input sources differ from the prospectively registered pilot.')
    elif args.stage == 'infer':
        infer(data, plan, args.output)
    else:
        score(data, plan, mass, args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('register', 'infer', 'score'), required=True)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
