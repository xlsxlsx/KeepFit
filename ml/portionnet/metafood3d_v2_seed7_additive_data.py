"""Build and encode physically separated, same-category pairs of reviewed training meshes."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from . import metafood3d_v2_mesh_wide_render as source
from . import metafood3d_v2_moge3_dense_features as moge3
from . import metafood3d_v2_moge_features as measure
from . import metafood3d_v2_seed7_paired_rgb_features as encoder
from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, VIEWS, foreground_features


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-additive-mesh-v1')
SEED = 7
ANGLES = ((17, 14), (197, 14), (17, 49), (197, 49))
MIN_EXTENT_RATIO = .60
MAX_OBJ_PLY_RATIO = 1.12
MIN_OBJ_PLY_RATIO = .96
MIN_PIXELS = 96
EDGE = 4
MIN_GAP = .055
SAFE_RADIUS_FRACTION = .80
LAYERS = ('first', 'second', 'additive')
WEIGHT = .4
CLASSES = ('Apple', 'Asparagus', 'Bagel', 'Baked_Potato', 'Banana', 'Biscuits', 'Breaded_Fish', 'Broccoli',
           'Brownies', 'Carrot', 'Chicken_Nugget', 'Chicken_tender', 'Chocolate', 'Cinnamon_Roll', 'Cookies',
           'Corn_Stick', 'Crab cake', 'Croissant', 'Doughnut', 'Falafel', 'French_toast', 'Gyoza', 'Hashbrown',
           'Kiwi', 'Muffin', 'Nutrition bars', 'Peach', 'Quickbread', 'Sausages', 'Strawberry', 'Sweet Potato',
           'Tofu', 'Tomato_slice', 'Tortilla', 'Waffle', 'Yeast_bread')


def prospective(data):
    prior, _, hashes = source.prior_sources(data)
    manifest = read_json(data.root / 'dataset.json')
    geometry = data.root / 'geometry.npz'
    if sha256(geometry) != manifest['cache_sha256']['geometry.npz']:
        raise ValueError('The original measured native PLY extent archive changed.')
    ids = np.asarray([row[0] for row in prior])
    with np.load(geometry, allow_pickle=False) as record:
        extents = record['extents'][data.view_indices[ids, 0] // VIEWS]
    length = extents.max(1)
    obj_length = np.asarray([max(row[2]['original_obj_extents']) for row in prior])
    ratio = obj_length / length
    acceptable = (ratio >= MIN_OBJ_PLY_RATIO) & (ratio <= MAX_OBJ_PLY_RATIO)
    rng = np.random.default_rng(SEED)
    pairs = []
    for category in CLASSES:
        pool = [pos for pos, idx in enumerate(ids) if acceptable[pos] and data.objects[idx]['class_name'] == category]
        pool = rng.permutation(pool).tolist()
        candidates = [(a, b) for rank, a in enumerate(pool) for b in pool[rank + 1:]
                      if min(length[a], length[b]) / max(length[a], length[b]) >= MIN_EXTENT_RATIO]
        if not candidates:
            continue
        a, b = sorted(candidates[0], key=lambda index: int(ids[index]))
        pairs.append({'parents': [int(ids[a]), int(ids[b])], 'category': category, 'max_ply_extents_native': length[[a, b]].tolist(),
                      'obj_ply_ratio': ratio[[a, b]].tolist(), 'source_hashes': [prior[i][2]['render_sha256'] for i in (a, b)]})
    if not 20 <= len(pairs) <= 40 or len({x for p in pairs for x in p['parents']}) != 2 * len(pairs):
        raise ValueError('The vetted native extent filter failed to yield a bounded disjoint pair pilot.')
    stamp = {'seed': SEED, 'dataset': data.fingerprint, 'training_only_renders': True, 'test_evaluations': 0,
             'development_fit': False, 'source_sha256': sha256(Path(__file__)), 'raster_sha256': sha256(Path(source.rendering.__file__)),
             'ply_extent_sha256': sha256(geometry), 'outline_source_sha256': sha256(Path(foreground_features.__code__.co_filename)),
             'raw_dataset_archive_sha256_of_workbook': manifest['audit']['workbook_sha256'], 'dino_checkpoint_sha256': encoder.original.HF_SHA,
             'moge3_checkpoint_sha256': moge3.WEIGHT_SHA256, 'moge3_tokens': 1225, 'angles_deg': [list(x) for x in ANGLES],
             'render_size': 224, 'layers': list(LAYERS), 'pairs': pairs,
             'fold_rule': 'both parent specimen IDs must be within the fitting fold; pair barred if either is held',
             'labelling': 'combined measured native-volume and energy labels equal the sums of two spatially separate original train objects',
             'range_control': 'preserve existing matched ordinary 0.82x/1.18x RGB and geometry support; equal-weight extra support as matched control',
             'pair_weight': WEIGHT, 'edge_margin_px': EDGE, 'min_pixels': MIN_PIXELS, 'max_overlap': 0,
             'distance_rule': 'visible scene bounding sphere / sin(0.8*FOV/2) + .15 under the same fixed per-pair camera', **hashes}
    return stamp, {item[0]: item for item in prior}


def scene(meshes, extents):
    yaw = np.deg2rad(ANGLES[0][0])
    right = np.array((np.cos(yaw), 0., -np.sin(yaw)), dtype=np.float32)
    scales = np.asarray(extents, dtype=np.float32) / max(extents)
    positioned = [np.array(record[0], copy=True) for record in meshes]
    for packed, scale in zip(positioned, scales, strict=True):
        packed[:, :3] *= scale
    ground = -.5 * max(float(np.ptp(x[:, 1])) for x in positioned)
    for index, packed in enumerate(positioned):
        axis = packed[:, :3] @ right
        shift = -MIN_GAP * .5 - float(axis.max()) if index == 0 else MIN_GAP * .5 - float(axis.min())
        packed[:, :3] += np.array((shift * right[0], ground - packed[:, 1].min(), shift * right[2]), dtype=np.float32)
    radius = max(float(np.linalg.norm(packed[:, :3], axis=1).max()) for packed in positioned)
    distance = .15 + radius / np.sin(np.deg2rad(SAFE_RADIUS_FRACTION * source.rendering.FOV * .5))
    return positioned, scales, distance


def inspect_layers(a, b):
    m1, m2 = (x.max(-1) > 2 for x in (a, b))
    overlaps = (m1 & m2).sum((1, 2))
    totals = np.stack([x.sum((1, 2)) for x in (m1, m2)])
    touches = any(np.any(mask[:, :EDGE]) or np.any(mask[:, -EDGE:]) or np.any(mask[:, :, :EDGE]) or np.any(mask[:, :, -EDGE:])
                  for mask in (m1, m2))
    if np.any(overlaps) or np.any(totals < MIN_PIXELS) or touches:
        raise ValueError(f'Overlap or insufficient unclipped separation at paired camera: overlaps={overlaps.tolist()}, edges={touches}, counts={totals.tolist()}')
    union = np.maximum(a, b)
    if not np.array_equal(union.max(-1) > 2, m1 | m2):
        raise ValueError('Composite changed visible support of a parent.')
    return union, totals, overlaps


def pack_render(data, output, plan, known):
    index = read_json(data.root / 'dataset.json')
    views, accepted, rejected = [], [], []
    with ZipFile(source.original.verify_archive(index)) as archive, source.rendering.Raster() as renderer:
        renderer_name = renderer.renderer
        for choice in plan['pairs']:
            meshes = [source.source_mesh(archive, known[identity]) for identity in choice['parents']]
            packed, extents, distance = scene(meshes, choice['max_ply_extents_native'])
            layers = []
            for vertices, mesh in zip(packed, meshes, strict=True):
                renderer.load(vertices, mesh[1])
                layers.append(np.stack([renderer.render(distance, yaw, elevation, 1.) for yaw, elevation in ANGLES]))
            try:
                combined, areas, overlap = inspect_layers(*layers)
            except ValueError as diagnosis:
                rejected.append({**choice, 'reason': str(diagnosis)})
                continue
            label = data.targets[choice['parents']].astype(np.float64)
            rgb = np.stack((*layers, combined))
            views.append(rgb)
            accepted.append({**choice, 'relative_lengths': extents.tolist(), 'fixed_camera_distance': distance,
                             'masks': areas.tolist(), 'overlapping_pixels': overlap.tolist(), 'targets': label.tolist(),
                             'sum_volume_energy': label.sum(0).tolist(), 'material_crc32': [mesh[3] for mesh in meshes]})
            print(f'Rendered signed foreground union {len(accepted)}/{len(plan["pairs"])}: {choice["category"]}.', flush=True)
    if len(views) < 20:
        raise ValueError(f'Physically disjoint pilot has only {len(views)} rendered pairs after review.')
    path = output / 'paired-renders.npz'
    np.savez_compressed(path, parents=np.asarray([x['parents'] for x in accepted]), angles=np.asarray(ANGLES), rgb=np.stack(views))
    atomic_json(output / 'render-manifest.json', {'plan_sha256': sha256(output / 'plan.json'), 'dataset': data.fingerprint,
                'seed': SEED, 'sha256': sha256(path), 'renderer': renderer_name, 'pair_count': len(views),
                'accepted': accepted, 'rejected': rejected, 'test_evaluations': 0, 'development_inference': 0})


@torch.inference_mode()
def extract(data, output, plan):
    manifest = read_json(output / 'render-manifest.json')
    path = output / 'paired-renders.npz'
    if manifest['plan_sha256'] != sha256(output / 'plan.json') or manifest['sha256'] != sha256(path):
        raise ValueError('Render and pair identities must match the signed prospective scope.')
    with np.load(path, allow_pickle=False) as source_archive:
        owners, angles, original = (source_archive[key] for key in ('parents', 'angles', 'rgb'))
    if (not np.array_equal(owners, [pair['parents'] for pair in manifest['accepted']]) or not np.isin(owners, data.train).all()
            or original.shape != (len(owners), 3, 4, 224, 224, 3) or not np.array_equal(angles, ANGLES)):
        raise ValueError('Training-render identities do not match their published order.')
    for views in original:
        np.testing.assert_array_equal(inspect_layers(*views[:2])[0], views[2])
    torch.set_num_threads(3)
    seed_everything(SEED)
    device = torch.device('cuda')
    precision = torch.bfloat16
    locations = encoder.original.DEPENDENCIES / 'src' / f'MoGe-{encoder.original.MOGE_REVISION}'
    cache, dino = encoder.encoder_protocol(data, encoder.WEIGHTS, locations, precision)
    model = encoder.original.load_model(encoder.WEIGHTS, locations, device, precision)
    center = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    drift = encoder.replay_train(data, cache, model, device, center, spread, precision)
    rgb = original.reshape(-1, 224, 224, 3)
    crop = np.stack([encoder.native_crop(Image.fromarray(image)) for image in rgb])
    fields = {name: [] for name in encoder.FEATURES}
    for group, stream in (('crop', crop), ('full', rgb)):
        for start in range(0, len(stream), 32):
            for name, values in encoder.features(model, stream[start:start + 32], group, device, center, spread, precision).items():
                fields[name].append(values)
    del model
    torch.cuda.empty_cache()
    if sha256(moge3.WEIGHTS) != moge3.WEIGHT_SHA256:
        raise ValueError('MoGe-3 release differs before matched geometry extraction.')
    model = moge3.load_dense_model(moge3.WEIGHTS, measure.DEPENDENCIES, device)
    geometry = []
    for start in range(0, len(rgb), 16):
        group = rgb[start:start + 16]
        tensor = torch.from_numpy(group.copy()).to(device).permute(0, 3, 1, 2).float().div_(255.)
        output_values = model.infer(tensor, num_tokens=1225, use_fp16=True, apply_mask=False)
        result = {name: value.cpu().numpy() for name, value in output_values.items()}
        geometry.extend(measure.measure(frame, result, i) for i, frame in enumerate(group))
        if start % 96 == 0:
            print(f'Encoded additive training rasters {min(start + 16, len(rgb))}/{len(rgb)}.', flush=True)
    outlined = np.stack([foreground_features(frame) for frame in rgb])
    template = (len(owners), len(LAYERS), len(ANGLES))
    spec = {'parents': owners, 'angles': angles, 'geometry': np.stack(geometry).reshape(*template, -1),
            'outline': outlined.reshape(*template, -1), **{key: np.concatenate(v).reshape(*template, 1024) for key, v in fields.items()}}
    if any(not np.isfinite(value).all() for value in spec.values()):
        raise ValueError('Nonfinite observation in an additive-render feature group.')
    feature_archive = output / 'paired-features.npz'
    np.savez(feature_archive, **spec)
    atomic_json(output / 'feature-summary.json', {'seed': SEED, 'dataset': data.fingerprint, 'training_only': True,
                'render_manifest_sha256': sha256(output / 'render-manifest.json'), 'render_archive_sha256': manifest['sha256'],
                'source_sha256': plan['source_sha256'], 'moge_weight_sha256': moge3.WEIGHT_SHA256, 'moge_tokens': 1225,
                'moge_refine_steps': 0, 'dino_weight_sha256': encoder.original.HF_SHA, 'dino_original_image_replay': drift, 'dino': dino,
                'archive_sha256': sha256(feature_archive), 'field_shapes': {k: list(v.shape) for k, v in spec.items()},
                'images_per_prediction': 1, 'test_evaluations': 0, 'development_inference': 0})


def run(args):
    data = Development.load(PREPARED)
    plan, assets = prospective(data)
    args.output.mkdir(parents=True, exist_ok=True)
    stamp = args.output / 'plan.json'
    if stamp.exists() and read_json(stamp) != plan:
        raise ValueError('A prospective pair review already locked different data or inference choices.')
    if not stamp.exists():
        atomic_json(stamp, plan)
    if args.stage == 'render':
        pack_render(data, args.output, plan, assets)
    else:
        extract(data, args.output, plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('render', 'extract'), required=True)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
