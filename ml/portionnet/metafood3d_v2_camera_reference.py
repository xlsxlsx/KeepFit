"""Check one-image physical scale references under digital zoom on signed ECUSTFD food photos."""

import csv
from pathlib import Path

import cv2
import numpy as np

from . import metafood3d_v2_phase3_reference as original
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-camera-reference-v1')
ZOOMS = (.7, .85, 1., 1.15, 1.30)
PENALTY = .10
MARKER_ERRORS = (-.20, -.10, -.05, .05, .10, .20)
METHODS = ('frame', 'coin-box', 'coin-ellipse', 'coin-auto', 'coin-auto-guarded')


def geometry(box):
    widths = np.asarray(box[2:]) - np.asarray(box[:2])
    return widths, float(np.sqrt(np.prod(widths)))


def transformed_box(box, scale, width, height):
    center = np.tile((width / 2, height / 2), 2)
    raw = (box - center) * scale + center
    bounding = np.r_[raw[:2].round(), raw[2:].round()].astype(int)
    valid = np.all(raw[:2] >= 0) and np.all(raw[2:] <= (width, height))
    return bounding, bool(valid)


def coin_pixel_measurement(image, marker, strict):
    if not strict:
        return np.nan, False
    major, _, _, fallback = original.coin_size(image, marker)
    return major, not fallback


def measure(row):
    binary = (original.DATASET / row['image_path']).read_bytes()
    if original.git_hash(binary) != row['image_blob_sha1']:
        raise ValueError(f'Food photo changed: {row["specimen_id"]}')
    image = cv2.imdecode(np.frombuffer(binary, dtype=np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    if (height, width) != (int(row['image_height']), int(row['image_width'])):
        raise ValueError(f'Visible dimensions differ from the author annotation: {row["specimen_id"]}')
    food, coin = [original.box(row, name) for name in ('food', 'coin')]
    _, food_scale = geometry(food)
    _, coin_scale = geometry(coin)
    feature, visible, coin_recovered = [], [], []
    for factor in ZOOMS:
        affine = cv2.getRotationMatrix2D((width / 2, height / 2), 0, factor)
        resized = cv2.warpAffine(image, affine, (width, height), flags=cv2.INTER_LINEAR)
        new_food, food_visible = transformed_box(food, factor, width, height)
        new_coin, coin_visible = transformed_box(coin, factor, width, height)
        coin_visible &= min(new_coin[2:] - new_coin[:2]) >= 10
        major, recovered = coin_pixel_measurement(resized, new_coin, coin_visible)
        # Retain fractional author-box sizes under the exact affine warp. The pixel-based
        # ellipse instead uses independently remeasured boundaries in each transformed image.
        frame = np.log(food_scale * factor / np.sqrt(width * height))
        coin_box = np.log(25. * food_scale / coin_scale) if coin_visible else np.nan
        ellipse = np.log(25. * food_scale * factor / major) if coin_visible else np.nan
        feature.append((frame, coin_box, ellipse))
        visible.append((food_visible, coin_visible))
        coin_recovered.append(recovered)
    return np.asarray(feature), np.asarray(visible, bool), np.asarray(coin_recovered, bool)


def predict(fit_features, query_features, fit_truth, fit_class_view, query_class_view):
    center = fit_features.mean()
    spread = max(fit_features.std(), .05)
    fit_col = ((fit_features - center) / spread).clip(-5., 5.)
    query_col = ((query_features - center) / spread).clip(-5., 5.)
    x = np.column_stack((fit_class_view, fit_col))
    y = np.column_stack((query_class_view, query_col))
    ridge = np.zeros((1, x.shape[1]))
    ridge[0, -1] = np.sqrt(PENALTY * len(x))
    weights, *_ = np.linalg.lstsq(np.vstack((x, ridge)), np.vstack((np.log1p(fit_truth), np.zeros((1, 2)))), rcond=None)
    return np.expm1((y @ weights).clip(0.))


def features_to_math(features, errors):
    return features - np.log1p(errors)


def evaluated_rows(fit, held, x, y, names, classes, available_marker, auto_visible, marker_bias=0.):
    views = x.shape[1]
    initial = ZOOMS.index(1.)
    group = np.repeat(classes[held], views, axis=0)
    frame = predict(x[fit, initial, 0], x[held, :, 0].reshape(-1), y[fit], classes[fit], group)
    frame = frame.reshape(len(held), views, 2)
    methods = {'frame': frame}
    for name, k in (('coin-box', 1), ('coin-ellipse', 2), ('coin-auto', 2)):
        matrix = x[held, :, k]
        visibility = available_marker[held] if name != 'coin-auto' else auto_visible[held]
        values = frame.copy()
        if visibility.any():
            indexed = np.broadcast_to(np.arange(len(held))[:, None], visibility.shape)[visibility]
            values[visibility] = predict(x[fit, initial, k], features_to_math(matrix[visibility], marker_bias), y[fit],
                                         classes[fit], classes[held[indexed]])
        methods[name] = values
    baseline = np.array([np.median(y[fit[names[fit] == label]], axis=0) for label in names[held]])
    methods['class-median'] = np.broadcast_to(baseline[:, None, :], frame.shape).copy()
    return methods


def trained_choices(folds, fit, x, y, names, classes, marker, auto):
    """Require a majority of inner group folds and both absolute and relative volume gains."""
    initial = ZOOMS.index(1.)
    baselines, estimates = [], []
    for inner in np.unique(folds[fit]):
        train, held = fit[folds[fit] != inner], fit[folds[fit] == inner]
        if set(names[held]) - set(names[train]):
            raise ValueError('A known class has no reference specimens in an inner training fold.')
        scored = evaluated_rows(train, held, x, y, names, classes, marker, auto)
        baselines.append(scored['class-median'][:, initial])
        estimates.append((scored['coin-auto'][:, initial], y[held], auto[held, initial]))
    trials = []
    for fraction in (0., .15, .30, .50, .75, 1.):
        change = []
        for base, (forecast, expected, visible) in zip(baselines, estimates, strict=True):
            guess = np.where(visible[:, None], (1. - fraction) * base + fraction * forecast, base)
            change.append(np.abs(guess - expected) - np.abs(base - expected))
        combined = np.vstack(change)
        target = np.vstack([fit_out[1] for fit_out in estimates])
        wins = sum(float(delta[:, 0].mean()) < 0. for delta in change)
        gain = combined.mean(0)
        relative = 100 * (combined / target).mean(0)
        trials.append({'fraction': fraction, 'mae_change': gain.tolist(), 'mape_change_pp': relative.tolist(),
                       'volume_inner_fold_wins': wins, 'eligible': bool(fraction == 0. or
                           (wins >= 2 and gain[0] < 0 and gain[1] <= 0 and relative[0] <= 0))})
    return min((rule for rule in trials if rule['eligible']), key=lambda rule: rule['mae_change'][0]), trials


def statistics(predicted, truth, visible, sizes, folds, names):
    base = ZOOMS.index(1.)
    truth = truth[:, None, :]
    error = np.abs(predicted - truth)
    offset = np.abs(predicted - predicted[:, base:base+1])
    volume = error[..., 0]
    res = {}
    for i, zoom in enumerate(ZOOMS):
        chosen = visible[:, i]
        res[f'{zoom:.2f}'] = {'food_visible': int(chosen.sum()), 'mae_ml_g': error[chosen, i].mean(0).tolist(),
                             'mape_ml_g_pct': (100 * (error / truth)[chosen, i].mean(0)).tolist(),
                             'absolute_drift_from_original_ml_g': offset[chosen, i].mean(0).tolist()}
    ordinary = sizes == 0
    large = sizes == 1
    return {'by_zoom': res, 'original_volume_mae_above_own_class_q75_ml': float(volume[large, base].mean()),
            'original_volume_mae_at_or_below_own_class_q75_ml': float(volume[ordinary, base].mean()),
            'original_volume_mae_per_fold_ml': [float(volume[folds == i, base].mean()) for i in np.unique(folds)],
            'original_volume_mae_per_class_ml': {name: float(volume[names == name, base].mean()) for name in np.unique(names)}}


def scratch_guard(base, pred, fraction, visibility):
    return np.where(visibility[..., None], (1. - fraction) * base + fraction * pred, base)


def run():
    cv2.setNumThreads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, _, hashes = original.read_manifest()
    parent_path = original.OUTPUT / 'protocol.json'
    provenance = read_json(parent_path)
    folds = original.splits(rows)
    if folds.tolist() != provenance['folds'] or [row['specimen_id'] for row in rows] != provenance['objects']:
        raise ValueError('Expected the previously locked specimens and folds.')
    names = np.array([row['food_class'] for row in rows])
    _, group_ids = np.unique(names, return_inverse=True)
    classes = np.column_stack((np.eye(group_ids.max() + 1)[group_ids], [row['view'] == 'top' for row in rows]))
    expected = np.asarray([[float(row['volume_ml']), float(row['mass_g'])] for row in rows])
    protocol = {**hashes, 'source_sha256': sha256(__file__), 'parent_protocol_sha256': sha256(parent_path),
                'photo_zoom': list(ZOOMS), 'marker_multiplicative_errors': list(MARKER_ERRORS), 'folds': folds.tolist(),
                'specimens': provenance['objects'], 'zoom_isotropic_center': True, 'coin_diameter_mm': 25.,
                'annotated_food_box': True, 'annotated_coin_location': True, 'uses_metafood_labels_or_test': False,
                'model': 'unpenalized class and view plus a learned penalized log food width scale; original training images only',
                'methods': list(METHODS), 'training_only_inner_preservation': 'three inner folds, require two reassuring volume folds, '
                   'pooled volume and mass MAE and volume MAPE improve or stay unchanged; fallback to class median'}
    lock = OUTPUT / 'protocol.json'
    if lock.exists() and read_json(lock) != protocol:
        raise ValueError('The protocol changed after locking.')
    atomic_json(lock, protocol)
    x, counts, contour = [np.stack(v) for v in zip(*(measure(row) for row in rows), strict=True)]
    seen, coin = np.moveaxis(counts, -1, 0)
    if not seen[:, ZOOMS.index(1.)].all() or not coin[:, ZOOMS.index(1.)].all():
        raise ValueError('Original photos must include complete author boxes.')
    res = {name: np.full((len(rows), len(ZOOMS), 2), np.nan) for name in ('class-median', *METHODS)}
    noisy = {power: {name: np.full_like(res[name], np.nan) for name in ('coin-box', 'coin-auto-guarded')} for power in MARKER_ERRORS}
    size = np.zeros(len(rows), dtype=int)
    choices = []
    for fold in np.unique(folds):
        fit, held = [np.flatnonzero(mask) for mask in (folds != fold, folds == fold)]
        chosen, trials = trained_choices(folds, fit, x, expected, names, classes, coin, contour)
        fraction = chosen['fraction']
        choices.append({'fold': int(fold), 'choice': chosen, 'trials': trials})
        result = evaluated_rows(fit, held, x, expected, names, classes, coin, contour)
        result['coin-auto-guarded'] = scratch_guard(result['class-median'], result['coin-auto'], fraction, contour[held])
        for method, values in result.items():
            res[method][held] = values
        for power in MARKER_ERRORS:
            variant = evaluated_rows(fit, held, x, expected, names, classes, coin, contour, power)
            noisy[power]['coin-box'][held] = variant['coin-box']
            noisy[power]['coin-auto-guarded'][held] = scratch_guard(variant['class-median'], variant['coin-auto'], fraction, contour[held])
        cutoff = np.array([np.quantile(expected[fit[names[fit] == name], 0], .75) for name in names[held]])
        size[held] = expected[held, 0] > cutoff
    if not all(np.isfinite(values).all() for values in res.values()):
        raise ValueError('All images need numerical predictions including clipped or missing-marker fallbacks.')
    scoring = {name: statistics(values, expected, seen, size, folds, names) for name, values in res.items()}
    original_view = ZOOMS.index(1.)
    relative = original.class_bootstrap(rows)
    def compare(left, right):
        first = np.abs(res[left][:, original_view] - expected)
        second = np.abs(res[right][:, original_view] - expected)
        return original.differences(first, second, folds, relative)

    paired = {f'{left}__{right}': compare(left, right) for left, right in (('frame', 'coin-box'), ('frame', 'coin-ellipse'),
                ('frame', 'coin-auto'), ('class-median', 'coin-auto-guarded'))}
    perturbations = {str(error): {name: np.abs(values[:, original_view] - expected).mean(0).tolist()
                                  for name, values in guess.items()} for error, guess in noisy.items()}
    masked = np.abs(res['frame'][:, original_view] - expected)
    fallback = res['coin-box'][:, original_view].copy()
    drop_results = {}
    for unavailable in (.25, .50, 1.):
        random = np.random.default_rng(7).random((2000, len(rows))) < unavailable
        by_view = np.abs(fallback - expected)
        value = np.where(random[..., None], masked[None], by_view[None]).mean(1)
        drop_results[str(unavailable)] = {'mean_mae_ml_g': value.mean(0).tolist(),
                                          'p05_p95_ml_g': np.quantile(value, [.05, .95], axis=0).T.tolist()}
    ledger = OUTPUT / 'predictions.csv'
    with ledger.open('w', encoding='utf-8', newline='') as handle:
        fields = ['specimen_id', 'fold', 'zoom', 'food_visible', 'coin_visible', 'ellipse_detected', 'truth_ml', 'truth_g']
        writer = csv.writer(handle)
        writer.writerow([*fields, *(f'{key}_{unit}' for key in res for unit in ('ml', 'g'))])
        for i, row in enumerate(rows):
            for j, factor in enumerate(ZOOMS):
                writer.writerow([row['specimen_id'], folds[i], factor, bool(seen[i, j]), bool(coin[i, j]), bool(contour[i, j]),
                                 *expected[i], *(quantity for guess in res.values() for quantity in guess[i, j])])
    atomic_json(OUTPUT / 'results.json', {'protocol_sha256': sha256(lock), 'ledger_sha256': sha256(ledger),
                'specimens': len(rows), 'views_per_specimen': 1, 'historic_metafood_test_evaluations': 0,
                'initial_marker_shape_fallbacks': int((~contour[:, original_view]).sum()),
                'coverage_by_zoom': {f'{factor:.2f}': {'food_inside': int(seen[:, i].sum()),
                        'coin_and_food_inside': int((seen[:, i] & coin[:, i]).sum()),
                        'ellipse_detected_with_food_inside': int((seen[:, i] & contour[:, i]).sum())} for i, factor in enumerate(ZOOMS)},
                'locked_nested_blend': choices, 'study': scoring, 'paired_original': paired,
                'systematic_marker_size_error': perturbations, 'random_marker_unavailable': drop_results})
    print({name: value['by_zoom']['1.00']['mae_ml_g'] for name, value in scoring.items()}, flush=True)
    print({name: value['by_zoom']['1.30']['absolute_drift_from_original_ml_g'] for name, value in scoring.items()}, flush=True)


if __name__ == '__main__':
    run()
