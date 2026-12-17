"""Derive projected item geometry from the frozen Nutrition5k RGB-D pilot."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .common import atomic_json, read_json, sha256
from .nutrition5k_item_regions import OUT as REGIONS, RAW, RGB_AUDIT


OUT = Path('research/portionnet/item-geometry-v1')
REGION_MANIFEST = REGIONS / 'manifest.json'
COLOR_MASKS = Path('models/portionnet/diagnostics/nutrition5k-auto-foreground-v1/food-candidates')
SAM_MASKS = Path('models/portionnet/diagnostics/nutrition5k-weight-foreground-v1/model-masks')
GEOMETRY_NAMES = (
    'relative_depth_q10_mm', 'relative_depth_q25_mm', 'relative_depth_q50_mm',
    'relative_depth_q75_mm', 'relative_depth_q90_mm', 'positive_mean_mm_winsorized',
    'core_above_reference_2mm_fraction', 'log1p_visible_pixel_area_times_positive_mean_mm',
)
RGB_CONTROL_NAMES = (
    'visible_image_fraction', 'visible_estimated_plate_fraction', 'bbox_width_fraction',
    'bbox_height_fraction', 'bbox_fill_fraction', 'centroid_x_fraction', 'centroid_y_fraction',
    'log1p_visible_pixels',
)
RAW_DEPTH_NAMES = (
    'axial_depth_q10_mm', 'axial_depth_q25_mm', 'axial_depth_q50_mm', 'axial_depth_q75_mm',
    'axial_depth_q90_mm', 'axial_depth_interquartile_mm', 'axial_depth_q90_minus_q10_mm',
    'valid_target_core_fraction',
)
QUANTILES = (.10, .25, .50, .75, .90)
RAW_PER_MM = 10.
TILE = 20
PLATE_MARGIN = 12
FOOD_MARGIN = 8
TARGET_MARGIN = 3
MIN_TARGET_PIXELS = 256
MIN_VALID_CORE = .70
MIN_TILE_PIXELS = 40
MAX_TILE_IQR_RAW = 25.
PLANE_INLIER_RAW = 30.
MIN_PLANE_TILES = 24
MIN_PLANE_INLIERS = 16
MIN_PLANE_INLIER_FRACTION = .35
MIN_PLANE_INLIER_SPAN = .18
MAX_PLANE_MEDIAN_RESIDUAL_MM = 1.8
MAX_HALF_FIT_DIFFERENCE_MM = 5.
PROPOSALS = 256


def mask_counts(mask, radius):
    """Square-neighborhood population for binary erosion and dilation."""
    width = 2 * radius + 1
    padded = np.pad(mask.astype(np.int32), radius, mode='constant')
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return integral[width:, width:] - integral[width:, :-width] - integral[:-width, width:] + integral[:-width, :-width]


def erode(mask, radius):
    return mask_counts(mask, radius) == (2 * radius + 1) ** 2


def open_mask(path, shape):
    with Image.open(path) as im:
        mask = np.asarray(im.convert('L')) > 0
    if mask.shape != shape:
        raise ValueError(f'Mask is not in the original depth/RGB pixel grid: {path}')
    return mask


def norm_design(x, y, shape):
    height, width = shape
    return np.stack((np.ones_like(x, dtype=float), x / width - .5, y / height - .5), axis=-1)


def flat_tile_samples(raw, candidate):
    height, width = raw.shape
    pixels = []
    positions = []
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            tile = (slice(top, top + TILE), slice(left, left + TILE))
            valid = candidate[tile]
            if np.count_nonzero(valid) < MIN_TILE_PIXELS:
                continue
            values = raw[tile][valid]
            q25, median, q75 = np.quantile(values, (.25, .50, .75))
            if q75 - q25 > MAX_TILE_IQR_RAW:
                continue
            y, x = valid.nonzero()
            pixels.append((left + float(np.median(x)), top + float(np.median(y)), median))
            positions.append(((left // TILE) + (top // TILE)) % 2)
    return np.asarray(pixels, dtype=float).reshape((-1, 3)), np.asarray(positions, dtype=int)


def project_raw(coefficients, design):
    inv_depth = design @ coefficients
    return np.divide(1000., inv_depth, out=np.full(inv_depth.shape, np.inf), where=inv_depth > 0)


def estimate_inverse_plane(pixels, image_shape, seed):
    if len(pixels) < 8:
        return None
    design = norm_design(pixels[:, 0], pixels[:, 1], image_shape)
    depths = pixels[:, 2]
    inverse = 1000. / depths
    rng = np.random.default_rng(seed)
    triples = rng.integers(0, len(pixels), size=(PROPOSALS, 3))
    points = design[triples]
    non_collinear = np.abs(np.linalg.det(points)) > .012
    if not non_collinear.any():
        return None
    coefficients = np.linalg.solve(points[non_collinear], inverse[triples[non_collinear], None]).squeeze(-1)
    projected = project_raw(coefficients.T, design)
    residuals = np.abs(projected - depths[:, None])
    close = residuals <= PLANE_INLIER_RAW
    scores = close.sum(axis=0)
    # Choose the largest consensus and break ties by smaller truncated residuals.
    rank = np.lexsort((np.minimum(residuals, PLANE_INLIER_RAW).sum(axis=0), -scores))
    if scores[rank[0]] < 6:
        return None
    supported = close[:, rank[0]]
    for _ in range(2):
        if supported.sum() < 6 or np.linalg.matrix_rank(design[supported]) != 3:
            return None
        fitted, *_ = np.linalg.lstsq(design[supported], inverse[supported], rcond=None)
        residual = project_raw(fitted, design) - depths
        supported = np.abs(residual) <= PLANE_INLIER_RAW
    if supported.sum() < 6:
        return None
    return fitted, supported, residual


def plate_fit(raw, plate, removed_food, seed):
    valid = (raw > 0) & (raw < 65535)
    candidate = erode(plate, PLATE_MARGIN) & ~(mask_counts(removed_food, FOOD_MARGIN) > 0) & valid
    pixels, parity = flat_tile_samples(raw, candidate)
    main = estimate_inverse_plane(pixels, raw.shape, seed)
    result = {
        'candidate_pixel_count': int(candidate.sum()), 'candidate_flat_tile_count': len(pixels),
        'fit': None, 'inlier_xy_pixels': [], 'plate_flags': [],
    }
    if main is None:
        result['plate_flags'].append('plate_plane_unfit')
        return result, ()
    coeff, inlier, residual = main
    good = pixels[inlier]
    span = np.ptp(good[:, :2], axis=0) / np.asarray((raw.shape[1], raw.shape[0]))
    median_residual = np.median(np.abs(residual[inlier])) / RAW_PER_MM
    result.update({
        'fit': coeff.tolist(),
        'inlier_tile_count': int(inlier.sum()), 'inlier_tile_fraction': float(inlier.mean()),
        'inlier_span_x_fraction': float(span[0]), 'inlier_span_y_fraction': float(span[1]),
        'median_inlier_abs_residual_mm': float(median_residual),
        'inlier_xy_pixels': good[:, :2].tolist(),
        'median_inlier_depth_mm': float(np.median(good[:, 2]) / RAW_PER_MM),
    })
    if len(pixels) < MIN_PLANE_TILES:
        result['plate_flags'].append('too_few_flat_plate_tiles')
    if inlier.sum() < MIN_PLANE_INLIERS or inlier.mean() < MIN_PLANE_INLIER_FRACTION:
        result['plate_flags'].append('insufficient_plate_plane_consensus')
    if span.min() < MIN_PLANE_INLIER_SPAN:
        result['plate_flags'].append('insufficient_plate_spatial_support')
    if median_residual > MAX_PLANE_MEDIAN_RESIDUAL_MM:
        result['plate_flags'].append('large_plate_fit_residual')
    halves = []
    for group in (0, 1):
        half = estimate_inverse_plane(pixels[parity == group], raw.shape, seed + 1 + group)
        if half is not None:
            halves.append(half[0])
    if len(halves) != 2:
        result['plate_flags'].append('independent_plate_halves_unfit')
    return result, tuple(halves)


def item_features(raw, mask, plate, fit, halves):
    height, width = mask.shape
    all_y, all_x = mask.nonzero()
    image_area = len(all_x)
    control = np.asarray((
        image_area / mask.size, (mask & plate).sum() / plate.sum(),
        (all_x.max() - all_x.min() + 1) / width, (all_y.max() - all_y.min() + 1) / height,
        image_area / ((all_x.max() - all_x.min() + 1) * (all_y.max() - all_y.min() + 1)),
        all_x.mean() / width, all_y.mean() / height, np.log1p(image_area),
    ), dtype=np.float32)
    core = erode(mask, TARGET_MARGIN)
    valid = (raw > 0) & (raw < 65535)
    interior = core & valid
    y, x = interior.nonzero()
    region_raw = raw[interior]
    core_count = int(core.sum())
    fraction = len(region_raw) / max(core_count, 1)
    row = {
        'region_pixels': image_area, 'eroded_region_pixels': core_count,
        'region_valid_depth_fraction': float(valid[mask].mean()),
        'core_valid_depth_fraction': fraction,
        'core_above_1m_fraction': float((region_raw > 10000).mean()) if len(region_raw) else None,
        'eligible_flags': list(fit['plate_flags']),
    }
    if len(region_raw) < MIN_TARGET_PIXELS or fraction < MIN_VALID_CORE:
        row['eligible_flags'].append('insufficient_valid_target_core_depth')
    fallback = np.full(len(RAW_DEPTH_NAMES), np.nan, dtype=np.float32)
    if len(region_raw) >= MIN_TARGET_PIXELS and fraction >= MIN_VALID_CORE:
        raw_q = np.quantile(region_raw / RAW_PER_MM, QUANTILES)
        fallback = np.asarray([*raw_q, raw_q[3] - raw_q[1], raw_q[4] - raw_q[0], fraction], dtype=np.float32)
    geometry = np.full(len(GEOMETRY_NAMES), np.nan, dtype=np.float32)
    if fit['fit'] is None or not len(region_raw):
        return geometry, control, fallback, row

    design = norm_design(x, y, mask.shape)
    reference = project_raw(np.asarray(fit['fit']), design)
    if not np.isfinite(reference).all():
        row['eligible_flags'].append('nonpositive_projected_inverse_depth')
        return geometry, control, fallback, row
    if len(halves) == 2:
        projections = [project_raw(half, design) for half in halves]
        if all(np.isfinite(v).all() for v in projections):
            disagreement = np.abs(projections[0] - projections[1]) / RAW_PER_MM
            row['independent_half_fits_median_difference_mm'] = float(np.median(disagreement))
            row['independent_half_fits_q95_difference_mm'] = float(np.quantile(disagreement, .95))
            if row['independent_half_fits_q95_difference_mm'] > MAX_HALF_FIT_DIFFERENCE_MM:
                row['eligible_flags'].append('unstable_local_plate_reference')
        else:
            row['eligible_flags'].append('unstable_local_plate_reference')

    relative = (reference - region_raw) / RAW_PER_MM
    quantiles = np.quantile(relative, QUANTILES)
    trim_high = max(0., float(np.quantile(relative, .98)))
    positive_mean = float(np.clip(relative, 0., trim_high).mean())
    proxy = image_area * positive_mean
    row.update({
        'relative_depth_quantiles_mm': quantiles.tolist(),
        'raw_reference_depth_median_mm': float(np.median(reference) / RAW_PER_MM),
        'below_reference_by_more_than_5mm_fraction': float((relative < -5.).mean()),
        'projected_volume_proxy_pixel2_mm': proxy,
    })
    if not row['eligible_flags']:
        geometry[:] = (*quantiles, positive_mean, float((relative > 2.).mean()), np.log1p(proxy))
    return geometry, control, fallback, row


def verify_file(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'Frozen source file differs: {path}')


def main():
    source = read_json(REGION_MANIFEST)
    audit_source = {r['dish_id']: r for r in read_json(RGB_AUDIT)}
    rows = source['rows']
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        if not row['reviewed']:
            raise ValueError(f"Non-reviewed item in manifest: {row['sample_id']}")
        grouped[row['dish_id']].append((i, row))
    features = [None] * len(rows)
    plates = {}
    source_hashes = {}
    for dish, items in grouped.items():
        row0 = items[0][1]
        rgb = Path(row0['rgb_path'])
        depth = RAW / 'imagery' / dish / 'depth_raw.png'
        plate_path = Path(row0['plate_mask_path'])
        verify_file(rgb, audit_source[dish]['rgb_sha256'])
        verify_file(depth, audit_source[dish]['depth_sha256'])
        verify_file(plate_path, row0['plate_mask_sha256'])
        with Image.open(depth) as im:
            raw = np.asarray(im)
        if raw.shape != (row0['height'], row0['width']) or raw.dtype != np.uint16:
            raise ValueError(f'Unexpected registered-grid depth shape or raw format: {dish}')
        plate = open_mask(plate_path, raw.shape)
        masks = []
        for _, row in items:
            verify_file(row['mask_path'], row['mask_sha256'])
            if row['rgb_path'] != row0['rgb_path'] or row['plate_mask_path'] != row0['plate_mask_path']:
                raise ValueError(f'Mixed dish image sources: {dish}')
            masks.append(open_mask(Path(row['mask_path']), raw.shape))
        color_path = COLOR_MASKS / f'{dish}.png'
        sam_path = SAM_MASKS / f'{dish}.png'
        removed = np.logical_or.reduce((*masks, open_mask(color_path, raw.shape), open_mask(sam_path, raw.shape)))
        seed = int(hashlib.sha256(dish.encode()).hexdigest()[:8], 16)
        fit, halves = plate_fit(raw, plate, removed, seed)
        plates[dish] = fit
        source_hashes[dish] = {
            'depth_raw_sha256': audit_source[dish]['depth_sha256'],
            'rgb_sha256': audit_source[dish]['rgb_sha256'],
            'auto_plate_sha256': row0['plate_mask_sha256'],
            'color_food_mask_sha256': sha256(color_path), 'sam_food_mask_sha256': sha256(sam_path),
        }
        for (i, row), mask in zip(items, masks, strict=True):
            g, control, fallback, audit = item_features(raw, mask, plate, fit, halves)
            audit.update({key: row[key] for key in ('sample_id', 'dish_id', 'class_key', 'split', 'date_group')})
            audit['eligible'] = bool(np.isfinite(g).all())
            audit['raw_depth_eligible'] = bool(np.isfinite(fallback).all())
            features[i] = g, control, fallback, audit
    geometry, controls, fallback, diagnostics = zip(*features, strict=True)
    eligibility = np.asarray([r['eligible'] for r in diagnostics], dtype=bool)
    fallback_ok = np.asarray([r['raw_depth_eligible'] for r in diagnostics], dtype=bool)
    ids = np.asarray([r['sample_id'] for r in diagnostics])
    if len(set(ids)) != len(rows):
        raise ValueError('Geometry sample IDs are not unique')
    OUT.mkdir(parents=True, exist_ok=True)
    descriptor_path = OUT / 'geometry-descriptors.npz'
    np.savez(
        descriptor_path, sample_ids=ids, geometry=np.stack(geometry), rgb_control=np.stack(controls),
        raw_depth_fallback=np.stack(fallback), eligible=eligibility, raw_depth_eligible=fallback_ok,
        geometry_names=np.asarray(GEOMETRY_NAMES), rgb_control_names=np.asarray(RGB_CONTROL_NAMES),
        raw_depth_names=np.asarray(RAW_DEPTH_NAMES),
    )
    coverage = {}
    for split in ('train', 'val'):
        split_rows = [r for r in diagnostics if r['split'] == split]
        coverage[split] = {
            'targets_total': len(split_rows), 'targets_eligible': sum(r['eligible'] for r in split_rows),
            'raw_depth_targets_eligible': sum(r['raw_depth_eligible'] for r in split_rows),
            'dates_eligible': sorted({r['date_group'] for r in split_rows if r['eligible']}),
            'classes_total': dict(Counter(r['class_key'] for r in split_rows)),
            'classes_eligible': dict(Counter(r['class_key'] for r in split_rows if r['eligible'])),
            'classes_raw_depth_eligible': dict(Counter(r['class_key'] for r in split_rows if r['raw_depth_eligible'])),
            'excluded_by_flag': dict(Counter(flag for r in split_rows for flag in r['eligible_flags'])),
        }
    atomic_json(OUT / 'geometry-audit.json', {
        'source_region_fingerprint': source['fingerprint'],
        'source_region_manifest_sha256': sha256(REGION_MANIFEST),
        'source_rgb_depth_audit_sha256': sha256(RGB_AUDIT),
        'extractor_sha256': sha256(Path(__file__)),
        'geometry_descriptors_sha256': sha256(descriptor_path),
        'geometry_names': GEOMETRY_NAMES, 'rgb_control_names': RGB_CONTROL_NAMES,
        'raw_depth_names': RAW_DEPTH_NAMES,
        'depth_convention': '0 < uint16 raw < 65535; nominal depth millimetres = raw values / 10; no known metric lateral calibration',
        'plane_convention': (
            '1000/raw = a + b*(x/width-.5) + c*(y/height-.5), robust fit from flat tile medians '
            'in estimated RGB plate interior excluding reviewed and automatic food proposals'
        ),
        'proxy_convention': (
            'Visible projected pixel area times positive mean axial offset, upper-winsorised at item p98. '
            'No conversion to physical volume or correction for occluded food, unknown intrinsics, or plate geometry.'
        ),
        'fallback_limit': 'Absolute raw depth quantiles include camera-to-plate variation and are secondary diagnostics',
        'eligibility_thresholds': {
            'plate_margin_px': PLATE_MARGIN, 'food_exclusion_margin_px': FOOD_MARGIN,
            'target_inner_margin_px': TARGET_MARGIN, 'tile_side_px': TILE,
            'minimum_candidate_valid_pixels_per_tile': MIN_TILE_PIXELS, 'maximum_tile_iqr_mm': MAX_TILE_IQR_RAW / RAW_PER_MM,
            'plate_inlier_tolerance_mm': PLANE_INLIER_RAW / RAW_PER_MM,
            'minimum_candidate_flat_tiles': MIN_PLANE_TILES, 'minimum_inlier_tiles': MIN_PLANE_INLIERS,
            'minimum_inlier_fraction': MIN_PLANE_INLIER_FRACTION, 'minimum_inlier_axis_span_fraction': MIN_PLANE_INLIER_SPAN,
            'maximum_median_inlier_abs_residual_mm': MAX_PLANE_MEDIAN_RESIDUAL_MM,
            'maximum_local_half_fit_q95_difference_mm': MAX_HALF_FIT_DIFFERENCE_MM,
            'minimum_valid_target_core_pixels': MIN_TARGET_PIXELS, 'minimum_valid_target_core_fraction': MIN_VALID_CORE,
        },
        'depth_translation_px': [0, 0], 'pixel_registration_independently_verified': False,
        'intrinsics_independently_verified': False, 'weight_labels_used_to_estimate_or_screen': False,
        'coverage': coverage, 'plates': plates, 'rows': diagnostics, 'asset_hashes_by_dish': source_hashes,
    })
    print(f"Paired geometry eligibility: {[(split, row['targets_eligible'], row['targets_total']) for split, row in coverage.items()]}")


if __name__ == '__main__':
    main()
