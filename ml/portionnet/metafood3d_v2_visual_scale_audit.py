"""Audit similar-looking held food pairs using signed native scan dimensions."""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr

from . import metafood3d_v2_single_error_budget as budget
from . import metafood3d_v2_seed7_moge_capacity as visual
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-visual-scale-audit-v1')
SIMILAR_AREA_MAX_RATIO = 1.15


def hull_volumes(data):
    source = data.root / 'geometry.npz'
    manifest = read_json(data.root / 'dataset.json')
    digest = sha256(source)
    if digest != manifest['cache_sha256'][source.name]:
        raise ValueError('Native size archive has changed.')
    rows = data.view_indices[:, 0] // VIEWS
    with np.load(source, allow_pickle=False) as cache:
        scans = cache['points'][rows].astype(np.float64)
        native = cache['extents'][rows]
    radii = np.median(native / np.ptp(scans, axis=1), axis=1)
    rebuilt = scans * radii[:, None, None]
    np.testing.assert_allclose(np.ptp(rebuilt, axis=1), native, rtol=1.e-5)
    return np.array([ConvexHull(x).volume for x in rebuilt]), digest


def sample_metrics(data, selected, donors, ratios, similarity):
    records = []
    which = np.where(selected)
    if len(which[0]) == 0:
        return {'views': 0}
    r = ratios[which]
    for row, val in zip(np.column_stack(which), r, strict=True):
        i, j = row
        donor = donors[i, j]
        subject = data.val[i]
        records.append({'food': data.objects[subject]['object_id'], 'neighbor': data.objects[donor]['object_id'],
                        'true_volume_ml': float(data.targets[subject, 0]), 'neighbor_volume_ml': float(data.targets[donor, 0]),
                        'ratios': np.exp(val).tolist(), 'similarity': float(similarity[i,j]), 'view': int(j)})
    largest = sorted(records, key=lambda x: abs(np.log(x['ratios'][0])), reverse=True)
    unique = {}
    for row in largest:
        unique.setdefault((row['food'], row['neighbor']), row)
    return {'images': int(selected.sum()), 'food_count': int(np.count_nonzero(selected.any(1))),
            'food_pairs': len(unique), 'median_volume_ratio_larger_over_smaller': float(np.exp(np.median(abs(r[:, 0])))),
            'volume_differs_by_at_least_two': int((abs(r[:, 0])>=np.log(2.)).sum()),
            'scan_differs_by_at_least_two': int((abs(r[:, 1])>=np.log(2.)).sum()),
            'same_direction_actual_and_native': float(np.mean(np.sign(r[:, 0]) == np.sign(r[:, 1]))),
            'food_volume_vs_scan_volume_ratio_rank_correlation': float(spearmanr(r[:, 0], r[:, 1]).statistic),
            'food_volume_vs_image_area_proxy_rank_correlation': float(spearmanr(r[:, 0], r[:, 2]).statistic),
            'largest_differences': list(unique.values())[:10]}


def run():
    data = Development.load(PREPARED)
    predictors, outline, rgb_hash = visual.rgb_inputs(data)
    scan, geometry = hull_volumes(data)
    config = read_json(budget.OUTPUT / 'results.json')['visual_neighbors']
    donor, similarity = budget.nearest(predictors, data.train, data.val)
    true = data.targets[:, 0].astype(np.float64)
    # Compare image area to a typical view of the reference from the training lookup.
    area_offset = outline[data.val, :, 0] - np.median(outline[data.train, :, 0], axis=1)[
        np.searchsorted(data.train, donor)]
    log_volume = np.log(true[data.val, None] / true[donor])
    log_mesh = np.log(scan[data.val, None] / scan[donor])
    ratios = np.stack((log_volume, log_mesh, 1.5 * area_offset), axis=-1)
    eligible = (data.classes[data.val, None] == data.classes[donor]) & (
        similarity >= config['high_similarity_training_cutoff'])
    choices = {'similar_class_and_appearance': eligible,
               'also_within_15_percent_image_area': eligible & (abs(area_offset) <= np.log(SIMILAR_AREA_MAX_RATIO))}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {'source_sha256': sha256(__file__), 'dataset': data.fingerprint,
              'geometry_sha256': geometry, 'rgb_sha256': rgb_hash,
              'native_volume_is_not_calibrated_in_ml': True, 'area_ratio_limit': SIMILAR_AREA_MAX_RATIO,
              'group_results': {name: sample_metrics(data, m, donor, ratios, similarity) for name,m in choices.items()},
              'historical_test_evaluations': 0, 'truth_used_only_for_diagnostic': True}
    atomic_json(OUTPUT/'results.json', result)
    print({k: {j:v for j,v in x.items() if j!='largest_differences'} for k,x in result['group_results'].items()}, flush=True)


if __name__ == '__main__':
    run()
