"""Compare image-only and same-image coin scale on real independent ECUSTFD foods."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from .common import atomic_json, read_json, sha256
from .prepare_ecustfd_portions import git_hash


DATASET = Path('data/prepared/ecustfd-resized-author-v1')
OUTPUT = Path('research/portionnet/metafood3d-v2-phase3-reference-v1')
SEED = 7
FOLDS = 4
PENALTY = .10
BOOTS = 10000
ARMS = {'class_view': ('class', 'image'), 'bbox_frame': ('bbox', 'image'), 'bbox_coin_box': ('bbox', 'coin_box'),
        'bbox_coin_ellipse': ('bbox', 'coin_ellipse'), 'mask_frame': ('mask', 'image'),
        'mask_coin_box': ('mask', 'coin_box'), 'mask_coin_ellipse': ('mask', 'coin_ellipse')}
PRIMARY = ('bbox_frame', 'bbox_coin_ellipse')
COMPARISONS = (PRIMARY, ('bbox_frame', 'bbox_coin_box'), ('bbox_coin_box', 'bbox_coin_ellipse'),
               ('bbox_frame', 'mask_frame'), ('mask_frame', 'mask_coin_ellipse'),
               ('mask_frame', 'mask_coin_box'), ('mask_coin_box', 'mask_coin_ellipse'))


def read_manifest():
    manifest = DATASET / 'selected-single-view.csv'
    provenance = DATASET / 'provenance.json'
    metadata = read_json(provenance)
    hashes = {'manifest_sha256': sha256(manifest), 'provenance_sha256': sha256(provenance)}
    if hashes['manifest_sha256'] != metadata['manifest_sha256'][manifest.name] or metadata['coin_diameter_mm'] != 25:
        raise ValueError('The author measurements or physical reference diameter changed.')
    with manifest.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != 77 or len({r['specimen_id'] for r in rows}) != len(rows)
            or len({r['image_blob_sha1'] for r in rows}) != len(rows)):
        raise ValueError('Require the 77 distinct physical objects and their selected source photographs.')
    return rows, metadata, hashes


def splits(rows):
    rng = np.random.default_rng(SEED)
    names = sorted({row['food_class'] for row in rows})
    folds = np.full(len(rows), -1)
    position = 0
    for label in names:
        members = [i for i, r in enumerate(rows) if r['food_class'] == label]
        ordered = [i for view in ('top', 'side') for i in rng.permutation([j for j in members if rows[j]['view'] == view])]
        for offset, index in enumerate(ordered):
            folds[index] = (position + offset) % FOLDS
        position += len(ordered)
        if len(set(folds[members])) != FOLDS:
            raise ValueError(f'Insufficient class coverage in the frozen folds: {label}')
    if (folds < 0).any():
        raise ValueError('Some specimens have no evaluation fold.')
    return folds


def make_lock(rows, metadata, hashes):
    folds = splits(rows)
    return {**hashes, 'source_sha256': sha256(Path(__file__)), 'opencv_version': cv2.__version__,
            'author_commit': metadata['author_commit'], 'seed': SEED, 'coin_diameter_mm': metadata['coin_diameter_mm'],
            'input_images_per_prediction': 1, 'metafood_evaluations': 0, 'folds': folds.tolist(),
            'objects': [r['specimen_id'] for r in rows], 'git_blob_ids': [r['image_blob_sha1'] for r in rows],
            'ridge_penalty': PENALTY, 'methods': {name: list(mode) for name, mode in ARMS.items()},
            'primary_comparison': list(PRIMARY), 'planned_comparisons': [list(pair) for pair in COMPARISONS],
            'resampling': '10,000 paired bootstrap draws of held-out specimens, stratified by class',
            'notes': 'Food classes, food rectangles and capture orientation are from author annotations, shared across arms. '
                     'ECUSTFD images are independent of MetaFood3D. This is within-ECUSTFD cross-validation.'}


def box(row, key):
    return np.asarray([int(row[f'{key}_{label}']) for label in ('x0', 'y0', 'x1', 'y1')])


def crop(image, extent, padding):
    sizes = extent[2:] - extent[:2]
    delta = np.maximum(3, np.ceil(sizes * padding).astype(int))
    start = np.maximum(0, extent[:2] - delta)
    stop = np.minimum(image.shape[1::-1], extent[2:] + delta)
    return image[start[1]:stop[1], start[0]:stop[0]], extent - np.tile(start, 2)


def coin_size(image, coin):
    size = coin[2:] - coin[:2]
    window, relative = crop(image, coin, .15)
    center = (relative[:2] + relative[2:]) / 2
    blurred = cv2.GaussianBlur(cv2.cvtColor(window, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    candidates = []
    for low, high in ((20, 60), (35, 95), (55, 140)):
        mask = cv2.Canny(blurred, low, high)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        distance = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
        for contour in contours:
            if len(contour) < 12:
                continue
            (x, y), (a, b), angle = cv2.fitEllipse(contour)
            if min(a, b) < 6 or min(a, b) / max(a, b) < .30 or not np.isfinite([x, y, a, b, angle]).all():
                continue
            theta = np.deg2rad(angle)
            rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            phi = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            border = (rotation @ np.vstack((a / 2 * np.cos(phi), b / 2 * np.sin(phi)))).T + [x, y]
            ratio = np.ptp(border, axis=0) / size
            offset = np.linalg.norm((np.array([x, y]) - center) / size)
            if (ratio < .65).any() or (ratio > 1.18).any() or offset > .20:
                continue
            px, py = np.round(border).astype(int).T
            if (px < 0).any() or (py < 0).any() or (px >= mask.shape[1]).any() or (py >= mask.shape[0]).any():
                continue
            coverage = float(np.mean(distance[py, px] <= 1.6))
            if coverage >= .60:
                score = coverage - .35 * np.abs(np.log(ratio)).sum() - 1.5 * offset
                candidates.append((score, max(a, b), min(a, b), coverage))
    if not candidates:
        return float(size.max()), float(size.min()), 0., True
    _, major, minor, coverage = max(candidates)
    return major, minor, coverage, False


def food_shape(image, food):
    window, relative = crop(image, food, .12)
    x, y, end_x, end_y = relative
    width, height = end_x - x, end_y - y
    if x == 0 or y == 0 or end_x == window.shape[1] or end_y == window.shape[0]:
        return float(width), float(height), float(width * height), True
    state = np.zeros(window.shape[:2], np.uint8)
    models = np.zeros((2, 65), dtype=np.float64)
    cv2.grabCut(window, state, (x, y, width, height), models[0], models[1], 3, cv2.GC_INIT_WITH_RECT)
    mask = np.uint8((state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD))
    count, _, properties, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        component = properties[1 + np.argmax(properties[1:, cv2.CC_STAT_AREA])]
        w, h, area = component[2:5]
        if w >= .5 * width and h >= .5 * height and area >= .20 * width * height:
            return float(w), float(h), float(area), False
    return float(width), float(height), float(width * height), True


def measure(row):
    payload = (DATASET / row['image_path']).read_bytes()
    if git_hash(payload) != row['image_blob_sha1']:
        raise ValueError(f'The source photograph differs from the author blob: {row["image_path"]}')
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    width, height = (int(row[name]) for name in ('image_width', 'image_height'))
    if image.shape[:2] != (height, width):
        raise ValueError('Image and annotation size differ.')
    food, coin = (box(row, label) for label in ('food', 'coin'))
    for rectangle in (food, coin):
        if (rectangle[:2] < 0).any() or (rectangle[2:] > [width, height]).any() or (rectangle[2:] <= rectangle[:2]).any():
            raise ValueError('Author rectangle outside image bounds.')
    food_w, food_h = food[2:] - food[:2]
    coin_w, coin_h = coin[2:] - coin[:2]
    projected_scale, projected_minor, support, coin_fallback = coin_size(image, coin)
    mask_w, mask_h, mask_area, mask_fallback = food_shape(image, food)
    intersection = np.minimum(food[2:], coin[2:]) - np.maximum(food[:2], coin[:2])
    return {'frame_scale_px': float(np.sqrt(width * height)), 'food_w_px': float(food_w), 'food_h_px': float(food_h),
            'coin_box_gmean_px': float(np.sqrt(coin_w * coin_h)), 'coin_ellipse_major_px': projected_scale,
            'coin_ellipse_minor_px': projected_minor, 'coin_ellipse_support': support, 'coin_fallback': coin_fallback,
            'food_mask_width_px': mask_w, 'food_mask_height_px': mask_h, 'food_mask_area_px': mask_area,
            'food_mask_fallback': mask_fallback, 'coin_food_boxes_overlap': bool((intersection > 0).all())}


def design(rows, measures, shape, scale, diameter):
    classes, codes = np.unique([row['food_class'] for row in rows], return_inverse=True)
    view = np.asarray([row['view'] == 'top' for row in rows], dtype=float)[:, None]
    class_view = np.column_stack((np.eye(len(classes))[codes], view))
    keys = {'image': 'frame_scale_px', 'coin_box': 'coin_box_gmean_px', 'coin_ellipse': 'coin_ellipse_major_px'}
    if shape == 'class':
        return class_view, np.empty((len(rows), 0))
    dimensions = ('food_w_px', 'food_h_px') if shape == 'bbox' else ('food_mask_width_px', 'food_mask_height_px', 'food_mask_area_px')
    values = np.asarray([[r[name] for name in dimensions] for r in measures])
    if shape == 'mask':
        values[:, -1] = np.sqrt(values[:, -1])
    divisor = np.asarray([r[keys[scale]] for r in measures])
    units = 1 if scale == 'image' else diameter
    return class_view, np.log(values * units / divisor[:, None])


def crossfit(group, values, truth, folds):
    prediction = np.full_like(truth, np.nan)
    for fold in range(FOLDS):
        fit, held = folds != fold, folds == fold
        center = values[fit].mean(axis=0)
        scale = values[fit].std(axis=0).clip(.05)
        features = np.column_stack((group, ((values - center) / scale).clip(-5., 5.)))
        left = features[fit]
        right = features[held]
        xbar = left.mean(axis=0)
        y = np.log1p(truth[fit])
        ybar = y.mean(axis=0)
        centered = left - xbar
        w = np.linalg.solve(centered.T @ centered + PENALTY * len(left) * np.eye(centered.shape[-1]),
                            centered.T @ (y - ybar))
        prediction[held] = np.expm1((ybar + (right - xbar) @ w).clip(0.))
    if not np.isfinite(prediction).all():
        raise ValueError('Some held-out objects were missing predictions.')
    return prediction


def class_bootstrap(rows):
    classes = np.asarray([row['food_class'] for row in rows])
    rng = np.random.default_rng(SEED)
    by_class = [np.flatnonzero(classes == name) for name in np.unique(classes)]
    return np.concatenate([rng.choice(indices, size=(BOOTS, len(indices)), replace=True) for indices in by_class], axis=1)


def differences(before, after, folds, draw):
    changes = after - before
    return {'mean_mae_delta_ml_g': changes.mean(axis=0).tolist(),
            'bootstrap_ci95_ml_g': np.quantile(changes[draw].mean(axis=1), [.025, .975], axis=0).T.tolist(),
            'fold_mae_delta_ml_g': [changes[folds == i].mean(axis=0).tolist() for i in range(FOLDS)],
            'specimens_improved_volume_and_mass': (changes < 0).sum(axis=0).tolist()}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(rows, lock):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    measures = [measure(row) for row in rows]
    truth = np.asarray([[float(r['volume_ml']), float(r['mass_g'])] for r in rows])
    folds = np.asarray(lock['folds'])
    draw = class_bootstrap(rows)
    class_baseline = np.zeros_like(truth)
    for fold in range(FOLDS):
        for i in np.flatnonzero(folds == fold):
            fit_class = np.asarray([r['food_class'] == rows[i]['food_class'] for r in rows])
            class_baseline[i] = np.median(truth[fit_class & (folds != fold)], axis=0)
    predictions = {'class_median': class_baseline}
    for name, (shape, scale) in ARMS.items():
        blocks = design(rows, measures, shape, scale, lock['coin_diameter_mm'])
        predictions[name] = crossfit(*blocks, truth, folds)
    errors = {name: np.abs(value - truth) for name, value in predictions.items()}
    result = {'held_out_objects': len(rows), 'fold_counts': np.bincount(folds).tolist(), 'bootstraps': BOOTS,
              'input_images_per_prediction': 1, 'metafood_evaluations': 0, 'training_lock_sha256': sha256(OUTPUT / 'protocol.json'),
              'methods': {name: {'volume_mass_mae_ml_g': err.mean(axis=0).tolist(),
                                 'volume_mass_mape': (err / truth).mean(axis=0).tolist()} for name, err in errors.items()},
              'paired': {f'{before}__{after}': differences(errors[before], errors[after], folds, draw) for before, after in COMPARISONS},
              'capture_views': {}, 'image_diagnostics': {name: sum(row[name] for row in measures) for name in
                                                         ('coin_fallback', 'food_mask_fallback', 'coin_food_boxes_overlap')}}
    for view in ('top', 'side'):
        select = np.asarray([r['view'] == view for r in rows])
        result['capture_views'][view] = {'objects': int(select.sum()),
                                         'volume_mass_mae_ml_g': {name: val[select].mean(axis=0).tolist() for name, val in errors.items()},
                                         'ellipse_fallback': sum(m['coin_fallback'] for m, selected in zip(measures, select) if selected)}
    ledger = OUTPUT / 'held-out-predictions.csv'
    entries = []
    for i, (row, features) in enumerate(zip(rows, measures, strict=True)):
        fields = {key: row[key] for key in ('specimen_id', 'food_class', 'view', 'image_path', 'image_blob_sha1', 'volume_ml', 'mass_g')}
        entries.append({**fields, 'fold': int(folds[i] + 1), **features, **{f'{name}_{key}': p[i, j]
                        for name, p in predictions.items() for j, key in enumerate(('volume_ml', 'mass_g'))}})
    write_csv(ledger, entries)
    result['prediction_ledger_sha256'] = sha256(ledger)
    return result


def run(stage):
    protocol = OUTPUT / 'protocol.json'
    report = OUTPUT / 'results.json'
    target = protocol if stage == 'lock' else report
    if target.exists():
        raise FileExistsError(f'Immutable experiment artifact already exists: {target}')
    rows, metadata, hashes = read_manifest()
    expected = make_lock(rows, metadata, hashes)
    if stage == 'lock':
        atomic_json(protocol, expected)
        print(f'Locked {len(rows)} objects without computing any endpoint score.')
        return
    lock = read_json(protocol)
    if lock != expected:
        raise ValueError('The protocol changed before held-out scoring.')
    results = evaluate(rows, lock)
    atomic_json(report, results)
    print(f'Written {results["held_out_objects"]} matched independent predictions per method.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('lock', 'evaluate'))
    run(parser.parse_args().stage)
