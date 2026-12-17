"""Render same-projection size/distance pairs and test a known reference length."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_mesh_raster import FOV, SIZE, Raster
from .metafood3d_v2_mesh_scale_data import ANGLES, SCALES, verify_archive
from .metafood3d_v2_mesh_wide_render import prior_sources, source_mesh
from .metafood3d_v2_under30 import Development


OUTPUT = Path('research/portionnet/portionnet-camera-render-v1')
SCALE_SLOTS = (0, 2)
FOCAL_PX = SIZE / (2 * math.tan(math.radians(FOV / 2)))
MARKER_SIDE = .085


def pinhole_projection(points, distance, scale, yaw, elevation):
    yaw, elevation = map(math.radians, (yaw, elevation))
    back = np.array((math.cos(elevation) * math.sin(yaw), math.sin(elevation),
                     math.cos(elevation) * math.cos(yaw)))
    right = np.cross((0, 1, 0), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    rotated = points @ np.array((right, up, back)).T
    return FOCAL_PX * scale * rotated[:, :2] / (distance - scale * rotated[:, 2, None])


def foreground(rgb):
    return rgb.max(-1) > 2


def compare_pixels(left, right):
    a, b = foreground(left), foreground(right)
    either = a | b
    if not either.any():
        raise ValueError('Paired foreground masks cannot both be empty.')
    per_pixel = np.any(left != right, axis=-1)
    delta = np.abs(left[either].astype(np.int16) - right[either].astype(np.int16))
    return {'byte_identical': bool(not per_pixel.any()), 'changed_pixel_fraction': float(per_pixel.mean()),
            'changed_foreground_fraction': float(per_pixel[either].mean()), 'rgb_mae_foreground_u8': float(delta.mean()),
            'foreground_iou': float((a & b).sum() / either.sum())}


def reference_width(distance):
    return FOCAL_PX * MARKER_SIDE / distance


def rasterized_width(distance):
    """Read a frontal known square on a 2x raster, preserving half-pixel quantization."""
    half = reference_width(distance) / 2
    # The fractional position prevents assuming a specially aligned integer outline.
    center = SIZE / 2 + .375
    grid = (np.arange(SIZE * 2) + .5) / 2
    first, last = center - half, center + half
    return np.count_nonzero((grid >= first) & (grid < last)) / 2


def volume_ratios(image, baseline, distance, baseline_distance):
    projected = math.sqrt(foreground(image).sum() / foreground(baseline).sum())
    ideal_marker = reference_width(baseline_distance) / reference_width(distance)
    quantized_marker = rasterized_width(baseline_distance) / rasterized_width(distance)
    return projected ** 3, (projected * ideal_marker) ** 3, (projected * quantized_marker) ** 3


def run_object(source, corners, raster, angles, prior_rgb, target):
    local, _, row = source
    distance = float(row['camera_distance_in_source_lengths'])
    sampled_vertices = corners[::max(1, len(corners) // 512), :3].astype(np.float64)
    output, pictures = [], []
    for scale_slot in SCALE_SLOTS:
        scale = SCALES[scale_slot]
        for view_id in angles:
            yaw, elevation = ANGLES[view_id]
            fixed = raster.render(distance, yaw, elevation, scale)
            dolly = raster.render(distance / scale, yaw, elevation, 1.)
            original = prior_rgb[1, view_id]
            archived = compare_pixels(fixed, prior_rgb[scale_slot, view_id])
            pair = compare_pixels(fixed, dolly)
            ray_a = pinhole_projection(sampled_vertices, distance, scale, yaw, elevation)
            ray_b = pinhole_projection(sampled_vertices, distance / scale, 1., yaw, elevation)
            true_physical = scale ** 3
            uncalibrated, calibrated, quantized = volume_ratios(fixed, original, distance, distance)
            still_naive, still_ref, still_quantized = volume_ratios(dolly, original, distance / scale, distance)
            output.append({'specimen': row['object_id'], 'local_id': local, 'angle_slot': view_id, 'scale_factor': scale,
                           'original_volume_ml': target, 'physical_volume_ratio': true_physical, 'dolly_volume_ratio': 1.,
                           'exact_pinhole_fractional_pixel_error_max': float(np.abs(ray_a - ray_b).max()),
                           **pair, 'cached_fixed_rgb_mae': archived['rgb_mae_foreground_u8'],
                           'cached_fixed_iou': archived['foreground_iou'],
                           'area_only_physical_ratio': uncalibrated, 'area_only_dolly_ratio': still_naive,
                           'known_reference_physical_ratio': calibrated, 'known_reference_dolly_ratio': still_ref,
                           'quantized_reference_physical_ratio': quantized, 'quantized_reference_dolly_ratio': still_quantized,
                           'reference_baseline_width_px': reference_width(distance),
                           'reference_dolly_width_px': reference_width(distance / scale),
                           'physical_area_pixels': int(foreground(fixed).sum()), 'dolly_area_pixels': int(foreground(dolly).sum())})
            if view_id == angles[0]:
                pictures.append((original, fixed, dolly, true_physical))
    return output, pictures


def summary(rows):
    result = {'specimens': len({row['specimen'] for row in rows}), 'matched_pairs': len(rows),
              'original_volume_median_ml': float(np.median([row['original_volume_ml'] for row in rows]))}
    for name in ('byte_identical', 'changed_pixel_fraction', 'changed_foreground_fraction', 'rgb_mae_foreground_u8',
                 'foreground_iou', 'cached_fixed_rgb_mae', 'exact_pinhole_fractional_pixel_error_max'):
        values = np.array([row[name] for row in rows])
        result[name] = {'mean': float(values.mean()), 'median': float(np.median(values)),
                        'min': float(values.min()), 'max': float(values.max())}
    amounts = np.array([row['original_volume_ml'] for row in rows])
    truths = np.column_stack(([row['physical_volume_ratio'] for row in rows], np.ones(len(rows))))
    separation = np.abs(truths[:, 0] - 1)
    floor = amounts * separation / 2
    result['ideal_projective_ambiguity'] = {
        'mean_paired_volume_MAE_lower_bound_ml': float(floor.mean()),
        'median_paired_volume_MAE_lower_bound_ml': float(np.median(floor)),
        'mean_paired_MAPE_lower_bound_pct': float(100 * np.mean(separation / (2 * truths.max(1)))),
        'byte_identical_pairs_only_mean_volume_MAE_lower_bound_ml': float(np.mean(floor[[r['byte_identical'] for r in rows]]))
        if any(r['byte_identical'] for r in rows) else None}
    estimates = {}
    for key in ('area_only', 'known_reference', 'quantized_reference'):
        predicted = np.column_stack([[r[f'{key}_{condition}_ratio'] for r in rows] for condition in ('physical', 'dolly')])
        absolute = np.abs(predicted - truths)
        positive = truths[:, 0] > 1.
        recognized = np.where(positive, predicted[:, 0] > predicted[:, 1], predicted[:, 0] < predicted[:, 1])
        tie = predicted[:, 0] == predicted[:, 1]
        estimates[key] = {'ratio_mae_pp': (100 * absolute.mean(0)).tolist(),
                          'ratio_median': np.median(predicted, axis=0).tolist(),
                          'pairwise_volume_mae_ml': float((absolute * amounts[:, None]).mean()),
                          'correct_rank_pct_with_half_credit_for_ties': float(100 * (recognized.mean() + .5 * tie.mean()))}
    result['paired_relative_diagnostic_giving_baseline_volume'] = estimates
    return result


def make_sheet(pictures, path):
    width, height = 206, 185
    page = Image.new('RGB', (width * 3, height * len(pictures) + 28), 'white')
    ink = ImageDraw.Draw(page)
    for i, text in enumerate(('Original size and camera', 'Physical size changed', 'Only camera distance changed')):
        ink.text((i * width + 8, 7), text, fill='black')
    for i, (name, example) in enumerate(pictures):
        original, fixed, dolly, ratio = example
        y = 28 + i * height
        for j, (frame, number) in enumerate(zip((original, fixed, dolly), (1., ratio, 1.), strict=True)):
            thumbnail = Image.fromarray(frame).resize((158, 158), Image.Resampling.LANCZOS)
            page.paste(thumbnail, (j * width + 22, y))
            ink.text((j * width + 8, y + 161), f'{name}  {100 * number:.1f}% volume', fill='black')
    page.save(path)


def run(args):
    data = Development.load(PREPARED)
    sources, prior, provenance = prior_sources(data)
    angles = (0, 1, 4, 5)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / 'protocol.json'
    specification = {'dataset': data.fingerprint, **provenance, 'source_file_sha256': sha256(__file__),
                     'renderer_sha256': prior['raster_source_sha256'], 'angles': list(angles), 'source_count': len(sources),
                     'scales': [SCALES[i] for i in SCALE_SLOTS], 'camera_policy': 'physical (s,D); dolly (1,D/s)',
                     'screen': 'all 138 previously reviewed training meshes', 'known_reference_source_normalized_lengths': MARKER_SIDE,
                     'historical_test_evaluations': 0, 'development_evaluations': 0}
    if lock.exists() and read_json(lock) != specification:
        raise ValueError('Existing camera protocol differs.')
    atomic_json(lock, specification)
    index = read_json(PREPARED / 'dataset.json')
    archive_path = verify_archive(index)
    output, examples = [], []
    with ZipFile(archive_path) as archive, Raster() as raster, ThreadPoolExecutor(max_workers=args.workers) as pool:
        if raster.renderer != prior['renderer']:
            raise ValueError('The cached raster source used another rendering device.')
        loaded = pool.map(lambda source: source_mesh(archive, source), sources, buffersize=args.workers)
        for ordinal, (source, (corners, texture, _, _)) in enumerate(zip(sources, loaded, strict=True), 1):
            local, cached, _ = source
            raster.load(corners, texture)
            with np.load(cached, allow_pickle=False) as previous:
                result, pictures = run_object(source, corners, raster, angles, previous['rgb'], float(data.targets[local, 0]))
            output.extend(result)
            if ordinal in (2, 44, 96):
                examples.append((data.objects[local]['class_name'][:20], pictures[ordinal == 44]))
            if ordinal % 15 == 0 or ordinal == len(sources):
                print(f'Camera controls {ordinal}/{len(sources)} specimens, {len(output)} pairs.', flush=True)
    if len(output) != len(sources) * len(SCALE_SLOTS) * len(angles):
        raise ValueError('Incomplete crossed render observations.')
    ledger = args.output / 'paired-render-observations.csv'
    save_csv(ledger, output)
    make_sheet(examples, args.output / 'same-projection-examples.png')
    result = summary(output)
    by_size = {str(SCALES[i]): summary([r for r in output if r['scale_factor'] == SCALES[i]]) for i in SCALE_SLOTS}
    atomic_json(args.output / 'results.json', {**specification, 'protocol_sha256': sha256(lock),
                'ledger_sha256': sha256(ledger), 'all': result, 'by_physical_linear_scale': by_size})
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=3)
    run(parser.parse_args())
