"""Measure a volume-matched change in training mesh height instead of uniform scaling."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from . import metafood3d_v2_mesh_wide_render as renders
from . import metafood3d_v2_seed7_mesh_virtual as mesh
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as compare
from . import metafood3d_v2_seed7_paired_rgb_features as encoder
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_dense_features import WEIGHTS, WEIGHT_SHA256, load_dense_model
from .metafood3d_v2_moge_features import DEPENDENCIES, FEATURE_NAMES, measure
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_rgb import native_crop


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-mesh-thickness-v1'
RASTERS = Path('data/prepared/metafood3d-v2-mesh-thickness-v1')
ANCHOR = compare.OUTPUT / 'locked-rgb-geometry.csv'
POSITIVE_SCALE = renders.original.SCALES[-1]
VOLUME_MULTIPLIER = POSITIVE_SCALE ** 3
STRENGTHS = (0., .0625, .125, .25, .5)
THICKNESS_CATEGORIES = frozenset((
    'Biscuits', 'Breaded_Fish', 'Brownies', 'Burger', 'Cereal bars', 'Chicken_breast', 'Chicken_Nugget',
    'Chicken_tender', 'Cookies', 'Crab cake', 'Falafel', 'French_toast', 'Gyoza', 'Hashbrown',
    'Nutrition bars', 'Peanut butter and jelly sandwiches', 'Pizza', 'Quesadilla', 'Quickbread',
    'Salmon_Grill', 'Sandwich', 'Steak', 'Tofu', 'Tomato_slice', 'Waffle', 'Yeast_bread',
))


def contract(data):
    previous, original, origins = renders.prior_sources(data)
    sources = [row for row in previous if data.objects[row[0]]['class_name'] in THICKNESS_CATEGORIES]
    stamp = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
             'source_sha256': sha256(Path(__file__)), 'anchor_sha256': sha256(ANCHOR), 'train_only': True,
             'source_ids': [local for local, _, _ in sources], 'class_names': sorted(THICKNESS_CATEGORIES),
             'world_axis_scale': [1., VOLUME_MULTIPLIER, 1.], 'matched_isotropic_scale': POSITIVE_SCALE,
             'angles': original['angles'], 'locked_energy': True, 'strengths': list(STRENGTHS),
             'minimum_fold_improvements_per_reference': 4, 'renderer': original['renderer'], **origins}
    return sources, stamp


def render(data):
    sources, stamp = contract(data)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    RASTERS.mkdir(parents=True, exist_ok=False)
    plan = OUTPUT / 'preflight.json'
    atomic_json(plan, stamp)
    index = read_json(common.PREPARED / 'dataset.json')
    checked, discarded = [], []
    with ZipFile(renders.original.verify_archive(index)) as archive, renders.rendering.Raster() as raster, ThreadPoolExecutor(4) as pool:
        if raster.renderer != stamp['renderer']:
            raise ValueError('The reviewed source used another raster context.')
        inputs = pool.map(lambda entry: renders.source_mesh(archive, entry), sources, buffersize=4)
        for count, ((local, _, row), (corners, texture, material, material_crc)) in enumerate(zip(sources, inputs, strict=True), 1):
            corners[:, 1] *= VOLUME_MULTIPLIER
            raster.load(corners, texture)
            frames, bad = [], []
            for angle, (yaw, elevation) in enumerate(stamp['angles']):
                frames.append(raster.render(row['camera_distance_in_source_lengths'], yaw, elevation, 1.))
                pixels = raster.canvas
                if any(np.any(edge > 2) for edge in (pixels[:1], pixels[-1:], pixels[:, :1], pixels[:, -1:])):
                    bad.append(angle)
            rgb = np.stack(frames)
            area = (rgb.max(-1) > 2).sum((1, 2))
            item = {'id': local, 'file': row['file'], 'same_camera_render_sha256': row['render_sha256'], 'area_pixels': area.tolist(),
                    'material': material, 'material_crc32': material_crc, 'clipped_angles': bad}
            if bad or area.min() < 48:
                discarded.append(item)
            else:
                path = RASTERS / row['file']
                np.save(path.with_suffix('.npy'), rgb, allow_pickle=False)
                checked.append({**item, 'raster_sha256': sha256(path.with_suffix('.npy'))})
            if count % 12 == 0 or count == len(sources):
                print(f'Volume-matched height renders {count}/{len(sources)}; {len(checked)} accepted.', flush=True)
    if not checked:
        raise ValueError('No deformation passed the fixed-camera checks.')
    atomic_json(OUTPUT / 'render-manifest.json', {'preflight_sha256': sha256(plan), 'accepted': checked, 'rejected': discarded})


@torch.inference_mode()
def extract(data):
    sources, stamp = contract(data)
    if stamp != read_json(OUTPUT / 'preflight.json') or sha256(WEIGHTS) != WEIGHT_SHA256:
        raise ValueError('The shape intervention or frozen depth weights changed.')
    plan = OUTPUT / 'render-manifest.json'
    info = read_json(plan)
    if (info['preflight_sha256'] != sha256(OUTPUT / 'preflight.json')
            or sorted(item['id'] for item in info['accepted'] + info['rejected']) != sorted(x[0] for x in sources)):
        raise ValueError('Rendered inputs do not match the predeclared training scope.')
    expected = {i: row for i, _, row in sources}
    frames = []
    for item in info['accepted']:
        path = (RASTERS / item['file']).with_suffix('.npy')
        if sha256(path) != item['raster_sha256'] or expected[item['id']]['render_sha256'] != item['same_camera_render_sha256'] or item['clipped_angles']:
            raise ValueError('A deformed mesh rendering differs from the reviewed source.')
        rgb = np.load(path, allow_pickle=False)
        if rgb.shape != (len(stamp['angles']), 224, 224, 3) or rgb.dtype != np.uint8:
            raise ValueError('Invalid fixed-angle deformed image bank.')
        frames.append(rgb)
    images = np.concatenate(frames)
    number = len(frames)
    device = torch.device('cuda')
    geometry = load_dense_model(WEIGHTS, DEPENDENCIES, device)
    measured = []
    for start in range(0, len(images), 16):
        rgb = images[start:start + 16]
        tensor = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float().div_(255.)
        field = {k: v.cpu().numpy() for k, v in geometry.infer(tensor, num_tokens=1225, use_fp16=True, apply_mask=False).items()}
        measured.extend(measure(frame, field, k) for k, frame in enumerate(rgb))
    del geometry
    torch.cuda.empty_cache()
    precision = torch.bfloat16
    encoder_source = encoder.original.DEPENDENCIES / 'src' / f'MoGe-{encoder.original.MOGE_REVISION}'
    cache, visual_stamp = encoder.encoder_protocol(data, encoder.WEIGHTS, encoder_source, precision)
    model = encoder.original.load_model(encoder.WEIGHTS, encoder_source, device, precision)
    center = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    replay = encoder.replay_train(data, cache, model, device, center, spread, precision)
    visual = {key: [] for key in compare.GROUPS}
    for start in range(0, len(images), 32):
        full = images[start:start + 32]
        crop = np.stack([native_crop(Image.fromarray(frame)) for frame in full])
        for group, inputs in (('full', full), ('crop', crop)):
            output = encoder.features(model, inputs, group, device, center, spread, precision)
            for key, values in output.items():
                visual[key].append(values)
    path = OUTPUT / 'features.npz'
    np.savez(path, ids=[item['id'] for item in info['accepted']],
             geometry=np.asarray(measured).reshape(number, len(stamp['angles']), len(FEATURE_NAMES)),
             **{key: np.concatenate(values).reshape(number, len(stamp['angles']), -1) for key, values in visual.items()})
    atomic_json(OUTPUT / 'features.json', {'sha256': sha256(path), 'render_manifest_sha256': sha256(plan),
                'moGe3_weights_sha256': WEIGHT_SHA256, 'num_tokens': 1225, 'original_training_replay': replay, **visual_stamp})
    print(f'Encoded {len(images)} height-only training images.', flush=True)


def fit(data):
    _, stamp = contract(data)
    if stamp != read_json(OUTPUT / 'preflight.json'):
        raise ValueError('The prospectively locked experiment changed.')
    rgb, outline, rgb_sha = common.rgb_inputs(data)
    geometry, geometry_spec = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    ids, scales, movement, geometry_protocol = mesh.load(data, mesh.mesh.OUTPUT)
    rotations, _ = compare.load_movements(data, encoder.OUTPUT, ids, scales, geometry_protocol, rgb_sha)
    geometry_raw = mesh.mesh.OUTPUT / 'features.npz'
    rgb_path = encoder.OUTPUT / 'paired-rgb.npz'
    source = OUTPUT / 'features.npz'
    features = read_json(OUTPUT / 'features.json')
    winner = read_json(compare.OUTPUT / 'results.json')
    prior_lock = compare.OUTPUT / 'training-lock.json'
    prior_oof = compare.OUTPUT / 'training-oof.npz'
    if (features['sha256'] != sha256(source) or features['original_embeddings_sha256'] != rgb_sha
            or features['render_manifest_sha256'] != sha256(OUTPUT / 'render-manifest.json')
            or winner['candidates'][ANCHOR.stem]['ledger_sha256'] != stamp['anchor_sha256']
            or winner['training_lock_sha256'] != sha256(prior_lock)
            or read_json(prior_lock)['training_oof_sha256'] != sha256(prior_oof)):
        raise ValueError('The matched original or height-shift evidence changed.')
    adjusted, rotated = movement.copy(), [array.copy() for array in rotations]
    with np.load(source, allow_pickle=False) as new, np.load(geometry_raw, allow_pickle=False) as geo, np.load(rgb_path, allow_pickle=False) as image:
        actual = new['ids']
        positions = np.asarray([np.flatnonzero(ids == i).item() for i in actual])
        if not np.array_equal(actual, [item['id'] for item in read_json(OUTPUT / 'render-manifest.json')['accepted']]):
            raise ValueError('Height features must follow the accepted original object IDs.')
        adjusted[positions, 1] = np.median(new['geometry'] - geo['features'][positions, 1], axis=1)
        for key, values in zip(compare.GROUPS, rotated, strict=True):
            values[positions, 1] = np.median(new[key] - image[key][positions, 1], axis=1)
    truth = np.zeros_like(data.targets, dtype=np.float64)
    truth[data.train] = data.targets[data.train]
    inp = (data, rgb, outline, geometry, ids, scales)
    oof = np.full((len(data.train), VIEWS, 2), np.nan)
    with np.load(prior_oof, allow_pickle=False) as saved:
        if not np.array_equal(saved['ids'], data.train):
            raise ValueError('Source train OOF rows are not aligned.')
        control = saved['rgb-full']
        strong = common.transfer(saved['strong_anchor'], saved['virtual-scale'], control,
                                 [choice['strength'] for choice in winner['choices']])
    folds = []
    for training, held in data.folds(common.SEED):
        rows = np.searchsorted(data.train, held)
        result, proof = compare.predict(*inp, adjusted, rotated, training, held, truth)
        oof[rows] = result['rgb-full']
        if np.intersect1d(np.intersect1d(actual, training), held).size:
            raise ValueError('A held specimen contributed a deformed training image.')
        folds.append({**proof, 'deformed_fit_ids': np.intersect1d(actual, training).tolist()})
        print(f'Volume-matched height fold {len(folds)}/5.', flush=True)
    tests = []
    for weight in STRENGTHS:
        risks, eligible = [], True
        for baseline in (control, strong):
            candidate = common.transfer(baseline, control, oof, (weight, 0.))
            error = (np.abs(candidate[..., 0] - truth[data.train, 0, None]) - np.abs(baseline[..., 0] - truth[data.train, 0, None])).mean(1)
            changes = np.asarray([error[np.searchsorted(data.train, held)].mean() for _, held in data.folds(common.SEED)])
            eligible &= weight == 0. or (changes < 0.).sum() >= 4
            risks.append({'fold_changes_ml': changes.tolist(), 'mae_change_ml': float(error.mean()),
                          'penalized_change_ml': float(error.mean() + .4 * changes.std())})
        tests.append({'weight': weight, 'eligible': bool(eligible), 'risk': max(r['penalized_change_ml'] for r in risks), 'references': risks})
    choice = min((trial for trial in tests if trial['eligible']), key=lambda trial: trial['risk'])
    np.savez_compressed(OUTPUT / 'training-oof.npz', ids=data.train, wider=oof)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {**stamp, 'features_sha256': features['sha256'], 'matched_oof_sha256': sha256(prior_oof),
                'oof_sha256': sha256(OUTPUT / 'training-oof.npz'), 'original_geometry_sha256': geometry_spec['features_sha256'],
                'folds': folds, 'selected': choice, 'tests': tests})
    anchor = open_ledger(ANCHOR, data)
    reference, _ = compare.predict(*inp, movement, rotations, data.train, data.val, truth)
    if not np.allclose(reference['rgb-full'], open_ledger(compare.OUTPUT / 'rgb-full.csv', data), atol=1.e-8, rtol=0.):
        raise ValueError('The volume-matched isotropic controls did not replay.')
    new, _ = compare.predict(*inp, adjusted, rotated, data.train, data.val, truth)
    candidate = common.transfer(anchor, reference['rgb-full'], new['rgb-full'], (choice['weight'], 0.))
    candidate[..., 1] = anchor[..., 1]
    path = OUTPUT / 'locked-thickness-volume.csv'
    save_predictions(path, data, candidate, data.val)
    replay = open_ledger(path, data)
    if not np.allclose(replay, candidate, atol=1.e-8, rtol=0.) or not np.array_equal(anchor[..., 1], replay[..., 1]):
        raise ValueError('A replayed original RGB identity or the frozen heat prediction changed.')
    score = metrics(data, replay, data.val)
    atomic_json(OUTPUT / 'results.json', {**{key: stamp[key] for key in ('dataset', 'seed', 'images_per_prediction', 'test_evaluations')},
                'training_lock_sha256': sha256(lock), 'replayed_rgb_rows': len(data.val) * VIEWS, 'selected': choice,
                'candidates': {path.stem: {'metrics': score, 'ledger_sha256': sha256(path), 'paired': paired(data, anchor, replay)}}})
    print(f'Volume-matched height result: {score["selection_score"]:.6%}; strength {choice["weight"]}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('render', 'extract', 'fit'))
    stage = parser.parse_args().stage
    torch.set_num_threads(3)
    {'render': render, 'extract': extract, 'fit': fit}[stage](Development.load(common.PREPARED))
