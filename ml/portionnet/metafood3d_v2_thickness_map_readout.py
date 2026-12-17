"""Predict camera-aligned span maps from a single signed mesh RGB in specimen holdouts."""

import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from . import metafood3d_v2_camera_thickness_labels as labels
from . import metafood3d_v2_moge3_mesh_pairs as depth_source
from . import metafood3d_v2_seed7_paired_rgb_features as visual_source
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = labels.OUTPUT
GRID = labels.GRID
MAPS = ('uniform', 'outline-dome', 'rgb-template', 'template-and-dome')
VOLUME = ('direct', 'with-mean-span', 'with-local-span')


def single_photo(image):
    mask = image.max(-1) > 2
    r, c = np.nonzero(mask)
    width = len(mask) // GRID
    coverage = mask.reshape(GRID, width, GRID, width).mean((1, 3))
    distance = np.sqrt(distance_transform_edt(mask))
    dome = distance.reshape(GRID, width, GRID, width).mean((1, 3)) / coverage.clip(1.e-6)
    box = np.array([r.min(), r.max() + 1, c.min(), c.max() + 1], dtype=np.float64) / width
    height, breadth = box[1] - box[0], box[3] - box[2]
    summary = np.array([np.log(len(r) / mask.size), np.log(height), np.log(breadth),
                        np.log(coverage.sum() / (height * breadth)), *image[mask].mean(0) / 255.])
    return coverage, dome, box, summary


def resample(field, box, to_canonical):
    y0, y1, x0, x1 = box
    positions = np.arange(GRID) + .5
    if to_canonical:
        y, x = y0 + positions / GRID * (y1 - y0), x0 + positions / GRID * (x1 - x0)
    else:
        y, x = (positions - y0) * GRID / (y1 - y0), (positions - x0) * GRID / (x1 - x0)
    return map_coordinates(field, np.meshgrid(y - .5, x - .5, indexing='ij'), order=1, mode='constant', cval=0.)


def normalize_profile(grid, coverage):
    axis = (-1, -2)
    typical = (grid * coverage).sum(axis, keepdims=True) / coverage.sum(axis, keepdims=True).clip(1.e-6)
    return np.where(coverage > 0., grid / typical.clip(1.e-6), 0.)


def read_inputs(data):
    archive = OUTPUT / 'targets.npz'
    source = read_json(OUTPUT / 'labels-results.json')
    if source['targets_sha256'] != sha256(archive):
        raise ValueError('The signed per-cell depth labels changed.')
    with np.load(archive, allow_pickle=False) as data_file:
        values = {name: data_file[name] for name in ('ids', 'angles', 'scales', 'coverage', 'span', 'span_native')}
    ids = values['ids']
    items, _, _ = depth_source.checked_items(data)
    np.testing.assert_array_equal(ids, [i for i, _, _ in items])
    views = []
    for _, file, _ in items:
        with np.load(file, allow_pickle=False) as decoded:
            rgb = decoded['rgb']
        views.extend(single_photo(image) for image in rgb.reshape(-1, *rgb.shape[-3:]))
    coverage, dome, boxes, shape = (np.stack(f) for f in zip(*views, strict=True))
    visual = visual_source.OUTPUT / 'paired-rgb.npz'
    depth = depth_source.OUTPUT / 'features.npz'
    visual_hash = sha256(visual)
    depth_hash = sha256(depth)
    if (read_json(visual_source.OUTPUT / 'summary.json')['sha256'] != visual_hash
            or read_json(depth_source.OUTPUT / 'summary.json')['archive_sha256'] != depth_hash):
        raise ValueError('Single-RGB representation artifacts changed.')
    with np.load(visual, allow_pickle=False) as dino:
        np.testing.assert_array_equal(dino['ids'], ids)
        np.testing.assert_array_equal(dino['angles'], values['angles'])
        np.testing.assert_allclose(dino['scales'], values['scales'], atol=1.e-7, rtol=0.)
        semantic = [dino[key].reshape(len(coverage), -1).astype(np.float32) for key in visual_source.FEATURES]
    with np.load(depth, allow_pickle=False) as measured:
        np.testing.assert_array_equal(measured['object_ids'], ids)
        np.testing.assert_array_equal(measured['angles'], values['angles'])
        np.testing.assert_allclose(measured['scales'], values['scales'], atol=1.e-7, rtol=0.)
        geometry = measured['features'].reshape(len(coverage), -1)[:, (9, 10, 12, 13, 14, 17, 18, 19, 20)]
    return values, coverage, dome, boxes, shape, semantic, geometry, {
        'targets_sha256': source['targets_sha256'], 'rgb_feature_sha256': visual_hash, 'single_view_depth_sha256': depth_hash,
    }


def distances(bank, fit, query, geometry):
    output = np.zeros((len(query), len(fit)), np.float32)
    for raw, weight in zip(bank, (.50, .30, .20), strict=True):
        center = raw[fit].mean(0)
        a, b = raw[query] - center, raw[fit] - center
        a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1.e-6)
        b /= np.linalg.norm(b, axis=1, keepdims=True).clip(1.e-6)
        output += weight * (1. - a @ b.T)
    center, width = np.median(geometry[fit], axis=0), geometry[fit].std(0).clip(.05)
    a = ((geometry[query] - center) / width).clip(-4., 4.).astype(np.float32)
    b = ((geometry[fit] - center) / width).clip(-4., 4.).astype(np.float32)
    physical = (np.square(a).mean(1, keepdims=True) + np.square(b).mean(1) - 2. * a @ b.T / a.shape[1]).clip(0.)
    return output + .25 * physical


def retrieve(distance, fit, query, owner, canonical, local_cover, quantities):
    similar = np.argsort(distance, axis=1, kind='stable')[:, :min(400, len(fit))]
    out, forecasts = [], []
    for k, row in enumerate(similar):
        indexes = fit[row]
        allowed = owner[indexes] != owner[query[k]]
        row, indexes = row[allowed], indexes[allowed]
        _, index = np.unique(owner[indexes], return_index=True)
        index = np.sort(index)[:12]
        if not len(index):
            raise ValueError('Each target needs independent training examples.')
        keys, scores = indexes[index], distance[k, row[index]]
        weight = np.exp(-6. * (scores - scores.min()))
        weight /= weight.sum()
        support = np.einsum('i,ijk->jk', weight, local_cover[keys])
        target = np.einsum('i,ijk->jk', weight, canonical[keys]) / support.clip(.001)
        out.append((target, support))
        forecasts.append(np.exp(weight @ np.log(quantities[keys].clip(1.e-6))))
    return out, np.stack(forecasts)


def predict_profiles(queried, converted, box, observed, dome):
    shape = []
    for k, (target, support) in enumerate(converted):
        index = queried[k]
        valid = resample(support, box[index], False) >= .10
        transferred = resample(target, box[index], False)
        shape.append(np.where(valid, transferred, dome[index]).clip(0., 4.))
    return normalize_profile(np.stack(shape), observed[queried])


def volume_design(core, scalar, maps, coverage):
    normalization = coverage.sum((1, 2)).clip(1.e-6)
    x, y = (np.indices((GRID, GRID)) + .5) / GRID - .5
    summary = np.column_stack(((np.square(maps - 1.) * coverage).sum((1, 2)) / normalization,
                               (abs(x)[None] * maps * coverage).sum((1, 2)) / normalization,
                               (abs(y)[None] * maps * coverage).sum((1, 2)) / normalization))
    general = np.column_stack((core, np.log1p(scalar[:, 1])))
    with_mean = np.column_stack((general, np.log(scalar[:, 0].clip(1.e-6))))
    return general, with_mean, np.column_stack((with_mean, summary))


def ridge_volume(x, y, query):
    center, width = x.mean(0), x.std(0).clip(.025)
    fit, held = (((a - center) / width).clip(-5., 5.) for a in (x, query))
    target = np.log1p(y)
    average = float(target.mean())
    system = fit.T @ fit + .06 * len(fit) * np.eye(fit.shape[1])
    coefficient = np.linalg.solve(system, fit.T @ (target - average))
    return np.expm1((average + held @ coefficient).clip(0., 9.3))


def summarize(truth, predictions, owner):
    error = abs(predictions - truth)
    return {'mae_ml': float(error.mean()), 'mape_pct': float((error / truth.clip(1.)).mean() * 100.),
            'by_food_mae_ml': [float(error[owner == x].mean()) for x in np.unique(owner)]}


def paired(data, owners):
    differences = np.asarray([data[owners == owner].mean() for owner in np.unique(owners)])
    draw = np.random.default_rng(7).integers(len(differences), size=(10000, len(differences)))
    return {'mean_difference': float(differences.mean()),
            'ci95': np.quantile(differences[draw].mean(1), [.025, .975]).tolist()}


def size_response(values, actual, shape):
    estimate, truth = (value.reshape(shape) for value in (values, actual))
    report = []
    for slot in (0, 2):
        predicted_ratio = estimate[:, slot] / estimate[:, 1].clip(1.e-6)
        actual_ratio = truth[:, slot] / truth[:, 1].clip(1.e-6)
        report.append({'median_predicted_ratio': float(np.median(predicted_ratio)),
                       'median_reference_ratio': float(np.median(actual_ratio)),
                       'mae_ratio_pp': float(abs(predicted_ratio - actual_ratio).mean() * 100.)})
    return report


def illustration(data, ids, n_scales, n_views, profiles, maps, observed):
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    items, _, _ = depth_source.checked_items(data)
    available = {data.objects[i]['class_name'].casefold(): int(i) for i in ids[::-1]}
    images = [(name, available[name]) for name in ('apple', 'pizza') if name in available]
    if not images:
        return None
    path = Path('C:/Windows/Fonts/msyh.ttc')
    user_font = font_manager.FontProperties(fname=path) if path.exists() else None
    names = ('单张图', '均匀猜', '按轮廓猜', '看图学厚薄', '三维参考') if user_font else ('Single RGB', 'Uniform', 'Outline', 'Learned', '3D reference')
    chart, cells = plt.subplots(len(images), len(names), squeeze=False, figsize=(10, 2.35 * len(images)), layout='constrained')
    for row, (_, item_id) in enumerate(images):
        i = int(np.where(ids == item_id)[0][0])
        index = (i * n_scales + 1) * n_views
        with np.load(items[i][1], allow_pickle=False) as original:
            photo = original['rgb'][1, 0]
        cells[row, 0].imshow(photo, extent=(-.5, GRID - .5, GRID - .5, -.5))
        y, x = np.nonzero(observed[index] > .05)
        panels = (maps['uniform'][index], maps['outline-dome'][index], maps['template-and-dome'][index], profiles[index])
        for col, field in enumerate(panels, 1):
            surface = cells[row, col].imshow(np.ma.masked_where(observed[index] < .05, field), cmap='cividis', vmin=0., vmax=2.3)
            cells[row, col].set_facecolor('#f0f1f4')
        for panel in cells[row]:
            panel.set_xlim(x.min() - 1.25, x.max() + 1.25)
            panel.set_ylim(y.max() + 1.25, y.min() - 1.25)
            panel.set_xticks([])
            panel.set_yticks([])
            for edge in panel.spines.values():
                edge.set_visible(False)
    for panel, name in zip(cells[0], names, strict=True):
        panel.set_title(name, fontproperties=user_font, fontsize=12)
    chart.colorbar(surface, ax=cells[:, 1:], shrink=.7, ticks=(0., 1., 2.))
    preview = OUTPUT / 'thickness-map-examples.png'
    chart.savefig(preview, dpi=160)
    plt.close(chart)
    return preview.name


def run():
    data = Development.load(PREPARED)
    package, observed, dome, boxes, shape, rgb, geometry, evidence = read_inputs(data)
    ids = package['ids']
    n, k, v = package['coverage'].shape[:3]
    photo_shape = (n * k * v, GRID, GRID)
    owners = np.repeat(ids, k * v)
    actual_volume = (data.targets[ids, 0, None, None] * package['scales'][None, :, None] ** 3)
    actual_volume = np.broadcast_to(actual_volume, (n, k, v)).ravel()
    visible = package['coverage'].reshape(photo_shape)
    span = package['span_native'].reshape(photo_shape)
    coverage_count = visible.sum((1, 2)).clip(1.e-6)
    means = (span * visible).sum((1, 2)) / coverage_count
    if np.min(means) <= 0.:
        raise ValueError('A mesh frame has no front/back span.')
    flat = normalize_profile(span, visible)
    dome = normalize_profile(dome, observed)
    train_local_support = np.stack([resample(coverage, box, True) for coverage, box in zip(visible, boxes, strict=True)])
    train_local_profiles = np.stack([resample(field * cover, box, True)
                                      for field, cover, box in zip(flat, visible, boxes, strict=True)])
    x = np.column_stack((shape, geometry))
    quantities = np.column_stack((means, actual_volume))
    prediction = {name: np.full(len(owners), np.nan) for name in VOLUME}
    mapped = {'uniform': np.where(observed > 0., 1., 0.), 'outline-dome': dome,
              **{name: np.full_like(dome, np.nan) for name in MAPS[2:]}}
    estimate_span = np.full(len(owners), np.nan)
    folds = []
    for fitted, held in data.folds(7):
        f, h = (np.flatnonzero(np.isin(owners, values)) for values in (fitted, held))
        if not len(h):
            continue
        unknown = np.r_[f, h]
        distance = distances(rgb, f, unknown, x)
        converted, scalars = retrieve(distance, f, unknown, owners, train_local_profiles, train_local_support, quantities)
        shape_field = predict_profiles(unknown, converted, boxes, observed, dome)
        hybrid = .5 * (shape_field + dome[unknown])
        mapped['rgb-template'][h] = shape_field[len(f):]
        mapped['template-and-dome'][h] = hybrid[len(f):]
        estimate_span[h] = scalars[len(f):, 0]
        designs = volume_design(x[unknown], scalars, hybrid, observed[unknown])
        for name, matrix in zip(VOLUME, designs, strict=True):
            prediction[name][h] = ridge_volume(matrix[:len(f)], actual_volume[f], matrix[len(f):])
        folds.append({'fit_foods': len(np.unique(owners[f])), 'held_foods': len(np.unique(owners[h]))})
        print(f'Held {folds[-1]["held_foods"]} foods in aligned map comparison.', flush=True)
    if not all(np.isfinite(array).all() for array in (*mapped.values(), *prediction.values(), estimate_span)):
        raise ValueError('Some held photos missed their prediction.')
    map_results = {}
    profile_error = {}
    for name in MAPS:
        per_photo = (abs(mapped[name] - flat) * visible).sum((1, 2)) / coverage_count
        physical = (abs(mapped[name] * estimate_span[:, None, None] - span) * visible).sum((1, 2)) / coverage_count
        profile_error[name] = per_photo
        map_results[name] = {'local_profile_error_pct_of_mean_span': float(per_photo.mean() * 100.),
                             'absolute_map_error_native_length': float(physical.mean()),
                             'absolute_map_relative_error_pct': float((physical / means).mean() * 100.),
                             'local_shape_difference_vs_uniform_pp': paired((per_photo - profile_error['uniform']) * 100., owners)}
    volume = {name: {**summarize(actual_volume, guess, owners),
                     'paired_vs_direct_ml': paired(abs(guess - actual_volume) - abs(prediction['direct'] - actual_volume), owners),
                     'same_source_size_response': size_response(guess, actual_volume, (n, k, v))}
              for name, guess in prediction.items()}
    volume['with-local-span']['paired_vs_average_span_ml'] = paired(abs(prediction['with-local-span']-actual_volume) -
                                                                   abs(prediction['with-mean-span']-actual_volume), owners)
    ledger = OUTPUT / 'template-holdout-predictions.csv'
    with ledger.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('object_id', 'linear_scale', 'view_slot', 'reference_mean_span_native', 'inferred_mean_span_native',
                         'target_volume_ml', *VOLUME, *[m + '-shape-error' for m in MAPS]))
        for i, j, c in np.ndindex(n, k, v):
            a = (i * k + j) * v + c
            writer.writerow((data.objects[ids[i]]['object_id'], package['scales'][j], c, means[a], estimate_span[a], actual_volume[a],
                             *[prediction[key][a] for key in VOLUME], *[profile_error[key][a] for key in MAPS]))
    result = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'source_inputs': evidence,
              'images_per_prediction': 1, 'original_development_evaluations': 0, 'historical_test_evaluations': 0,
              'held_specimens': n, 'held_render_photos': len(owners), 'folds': folds, 'maps': map_results,
              'mean_span_relative_error_median_pct': float(np.median(abs(estimate_span / means - 1.)) * 100.),
              'same_source_mean_span_response': size_response(estimate_span, means, (n, k, v)),
              'volume': volume, 'predictions_sha256': sha256(ledger)}
    atomic_json(OUTPUT / 'template-holdout-results.json', result)
    illustration(data, ids, k, v, flat, mapped, observed)
    print('Thickness map', map_results, flush=True)
    print('Volume MAE', {name: stats['mae_ml'] for name, stats in volume.items()}, flush=True)


if __name__ == '__main__':
    run()
