"""Independently check camera pair evidence and sensitivity to reference depth."""

import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_camera_render import OUTPUT
from .metafood3d_v2_mesh_raster import Raster
from .metafood3d_v2_mesh_scale_data import ANGLES, OUTPUT as SOURCE, RENDERED, verify_archive
from .metafood3d_v2_mesh_wide_render import source_mesh
from .metafood3d_v2_under30 import PREPARED


def physical_sensitivity(apparent_ratio, true_ratio, linear_scale, amount, offsets):
    rows = []
    for offset in offsets:
        # A frontal marker ahead of or behind the object center by a signed part
        # of the original distance undergoes a different distance ratio on dolly.
        marker_correction = (1. / linear_scale + offset) / (1. + offset)
        ratios = apparent_ratio.copy()
        ratios[:, 1] *= marker_correction ** 3
        relative_error = np.abs(ratios - true_ratio)
        row = {'marker_depth_offset_fraction_of_base_distance': offset,
               'ratio_mae_physical_dolly_pp': (100 * relative_error.mean(0)).tolist(),
               'pairwise_volume_mae_ml': float((relative_error * amount[:, None]).mean())}
        rows.append(row)
    return rows


def export_exact_example(output, observations):
    identifier = 'Salmon_Grill/salmon_grill_3'
    match = next(row for row in observations if row['specimen'] == identifier
                 and int(row['angle_slot']) == 0 and float(row['scale_factor']) == .82)
    source = next(row for row in read_json(SOURCE / 'render-manifest.json')['accepted']
                  if row['object_id'] == identifier)
    path = verify_archive(read_json(PREPARED / 'dataset.json'))
    distance = float(source['camera_distance_in_source_lengths'])
    scale, volume = float(match['scale_factor']), float(match['original_volume_ml'])
    with ZipFile(path) as archive, Raster() as raster:
        corners, pixels, _, _ = source_mesh(archive, (int(match['local_id']), RENDERED / source['file'], source))
        raster.load(corners, pixels)
        yaw, elevation = ANGLES[int(match['angle_slot'])]
        frames = (raster.render(distance, yaw, elevation, 1.), raster.render(distance, yaw, elevation, scale),
                  raster.render(distance / scale, yaw, elevation, 1.))
    if match['byte_identical'] != 'True' or not np.array_equal(frames[1], frames[2]):
        raise ValueError('The representative example no longer matches exactly.')
    canvas = Image.new('RGB', (864, 369), '#f5f5f4')
    ink = ImageDraw.Draw(canvas)
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font = ImageFont.truetype(str(font_path), 19)
    small = ImageFont.truetype(str(font_path), 17)
    for i, (label, frame, target, relative) in enumerate(zip(
            ('原始渲染', '食物各轴缩小 18%', '相机后移 22%'), frames, (volume, volume * scale ** 3, volume),
            (1., 1., 1. / scale), strict=True)):
        left = 288 * i + 32
        ink.text((left, 15), label, font=font, fill='#18181b')
        canvas.paste(Image.fromarray(frame), (left, 50))
        ink.text((left, 287), f'实验体积 {target:.2f} mL', font=small, fill='#18181b')
        ink.text((left, 317), f'相机距离 {relative:.3f} × 原距离', font=small, fill='#18181b')
    gallery = output / 'exact-pair-salmon.png'
    canvas.save(gallery)
    return {'image_sha256': sha256(gallery), 'original_volume_ml': volume, 'volume_scale': scale ** 3,
            'original_distance_source_lengths': distance, 'dolly_distance_source_lengths': distance / scale,
            'specimen': identifier, 'angle_slot': int(match['angle_slot']), 'independent_render_check': 'byte identical'}


def run(output):
    result = read_json(output / 'results.json')
    protocol_path = output / 'protocol.json'
    ledger = output / 'paired-render-observations.csv'
    source_path = Path(__file__).with_name('metafood3d_v2_camera_render.py')
    if (result['protocol_sha256'] != sha256(protocol_path) or result['ledger_sha256'] != sha256(ledger)
            or result['source_file_sha256'] != sha256(source_path)):
        raise ValueError('A render protocol, source file or paired ledger digest changed.')
    with ledger.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    specimen, indices, counts = np.unique([row['specimen'] for row in rows], return_inverse=True, return_counts=True)
    observations = [(row['specimen'], row['angle_slot'], row['scale_factor']) for row in rows]
    expected_count = len(result['angles']) * len(result['scales'])
    if (len(specimen) != result['source_count'] or not np.all(counts == expected_count)
            or len(observations) != len(set(observations)) or result['historical_test_evaluations']):
        raise ValueError('Expected a complete unique grid on training specimens only.')

    scale = np.array([float(row['scale_factor']) for row in rows])
    same_rgb = np.array([row['byte_identical'] == 'True' for row in rows])
    volume = np.array([float(row['original_volume_ml']) for row in rows])
    truth = np.column_stack((scale ** 3, np.ones(len(rows))))
    bounds = np.abs(truth[:, 0] - 1.) * volume / 2.
    scores = result['all']['ideal_projective_ambiguity']
    if not np.isclose(bounds.mean(), scores['mean_paired_volume_MAE_lower_bound_ml'], rtol=1e-12):
        raise ValueError('Independent ambiguity bound does not match.')
    per_method = {}
    values = {}
    for key in ('area_only', 'known_reference', 'quantized_reference'):
        prediction = np.array([(float(r[f'{key}_physical_ratio']), float(r[f'{key}_dolly_ratio'])) for r in rows])
        error = np.abs(prediction - truth)
        reference = result['all']['paired_relative_diagnostic_giving_baseline_volume'][key]
        if not np.allclose(100 * error.mean(0), reference['ratio_mae_pp'], rtol=1e-12):
            raise ValueError('Independent ratio scoring does not match.')
        values[key] = prediction
        cumulative = np.bincount(indices, weights=(error * volume[:, None]).mean(1))
        per_method[key] = cumulative / counts
    sampled = np.random.default_rng(7).integers(len(specimen), size=(10000, len(specimen)))
    margins = {}
    for alternative in ('known_reference', 'quantized_reference'):
        improvement = per_method[alternative] - per_method['area_only']
        margins[alternative] = {'paired_volume_mae_delta_ml': float(improvement.mean()),
                                'paired_ci95_ml': np.quantile(improvement[sampled].mean(1), [.025, .975]).tolist()}
    bound_by_specimen = np.bincount(indices, weights=bounds) / counts
    specimen_volume = np.bincount(indices, weights=volume) / counts
    q75 = float(np.quantile(specimen_volume, .75))
    large = specimen_volume >= q75
    size = np.array([float(row['reference_baseline_width_px']) for row in rows])
    marker = physical_sensitivity(values['area_only'], truth, scale, volume, (-.2, -.1, -.05, 0., .05, .1, .2))
    record = {'result_sha256': sha256(output / 'results.json'), 'ledger_sha256': sha256(ledger),
              'verified_complete_observations': len(rows), 'verified_specimens': len(specimen), 'exact_byte_pairs': int(same_rgb.sum()),
              'projective_impossibility_bound_cluster_ci95_ml': np.quantile(bound_by_specimen[sampled].mean(1), [.025, .975]).tolist(),
              'reviewed_mesh_upper_quartile': {'cutoff_volume_ml': q75, 'specimens': int(large.sum()),
                    'ambiguity_mae_floor_ml': float(bound_by_specimen[large].mean()),
                    'area_only_mae_ml': float(per_method['area_only'][large].mean()),
                    'quantized_reference_mae_ml': float(per_method['quantized_reference'][large].mean())},
              'paired_reference_benefit': margins, 'reference_width_quantiles_px': np.quantile(size, [.05, .5, .95]).tolist(),
              'reference_depth_stress': marker, 'historical_test_evaluations': 0}
    record['exact_example'] = export_exact_example(output, rows)
    atomic_json(output / 'verification.json', record)
    print(record, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
