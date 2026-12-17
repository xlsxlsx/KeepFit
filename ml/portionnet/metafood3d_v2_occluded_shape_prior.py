"""Evaluate food silhouette completion under known, fixed image occluders."""

import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-occluded-shape-prior-v1')
SIZE = 32
TRAIN_QUERIES = (0, 5, 10, 15)
TRAIN_TEMPLATES = (0, 3, 6, 9, 12, 15, 18)
METHODS = ('visible', 'ellipse', 'shared-shape', 'symmetric-shape', 'inferred-class-shape', 'known-class-shape', 'true-outline')


def inputs(data, ids, slots):
    frames = data.view_indices[ids][:, slots].ravel()
    cache = data.rgb_cache()
    mask, color = [], []
    for indices in np.array_split(frames, (len(frames) + 47) // 48):
        pixels = cache[indices]
        height, width = pixels.shape[1:3]
        blocks = pixels.reshape(len(pixels), SIZE, height // SIZE, SIZE, width // SIZE, 3)
        foreground = np.max(blocks, axis=-1) > 2
        fraction = foreground.mean((2, 4))
        mask.append(fraction >= .25)
        color.append((blocks * foreground[..., None]).sum((2, 4)) /
                     foreground.sum((2, 4))[..., None].clip(1) / 255.)
    return np.concatenate(mask), np.concatenate(color).astype(np.float32), np.repeat(ids, len(slots))


def occluders():
    y, x = np.indices((SIZE, SIZE))
    return {'left': x >= 14, 'right': x < 18, 'middle': (x >= 11) & (x < 21) & (y >= 7) & (y < 24),
            'small-left': x >= 18, 'small-right': x < 14, 'narrow-middle': (x >= 14) & (x < 18) & (y >= 11) & (y < 21)}


def ellipses():
    y, x = (np.indices((SIZE, SIZE)) + .5) / SIZE
    return np.stack([((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.
                     for cx in (.42, .50, .58) for cy in (.42, .50, .58)
                     for rx in (.09, .14, .20, .27, .34, .41) for ry in (.09, .14, .20, .27, .34, .41)])


def color_summary(color, mask):
    area = mask.sum((1, 2), keepdims=False)[:, None].clip(1)
    mean = (color * mask[..., None]).sum((1, 2)) / area
    square = (np.square(color) * mask[..., None]).sum((1, 2)) / area
    return np.column_stack((mean, np.sqrt((square - mean ** 2).clip(0.)))).astype(np.float32)


def shape_summary(mask):
    y, x = (np.indices(mask.shape[1:]) + .5) / SIZE
    area = mask.sum((1, 2)).clip(1)
    h = mask.any(2).sum(1) / SIZE
    w = mask.any(1).sum(1) / SIZE
    cx, cy = [(mask * k).sum((1, 2)) / area for k in (x, y)]
    var_x = (mask * (x - cx[:, None, None]) ** 2).sum((1, 2)) / area
    var_y = (mask * (y - cy[:, None, None]) ** 2).sum((1, 2)) / area
    profile_y = mask.reshape(len(mask), 4, SIZE // 4, SIZE).mean((2, 3))
    profile_x = mask.reshape(len(mask), SIZE, 4, SIZE // 4).mean((1, 3))
    return np.column_stack((np.log(area / SIZE ** 2), h, w, cx, cy, np.sqrt(var_x), np.sqrt(var_y), profile_x, profile_y))


def distance(known, visible, covered):
    a = known[:, ~covered].astype(np.float32)
    b = visible[:, ~covered].astype(np.float32)
    common = b @ a.T
    return 1. - common / (a.sum(1)[None, :] + b.sum(1)[:, None] - common).clip(1.)


def nearest(scores, masks, observed, covered, owners, allowed=None):
    if allowed is not None and len(allowed):
        indexes = allowed[np.argsort(scores[allowed], kind='stable')]
    else:
        cap = min(len(scores), 40)
        candidates = np.argpartition(scores, cap - 1)[:cap]
        indexes = candidates[np.argsort(scores[candidates], kind='stable')]
    _, representatives = np.unique(owners[indexes], return_index=True)
    chosen = indexes[np.sort(representatives)[:5]]
    weight = np.exp(-12. * (scores[chosen] - scores[chosen].min()))
    hidden = np.average(masks[chosen], weights=weight, axis=0) >= .50
    return observed | (covered & hidden)


def reconstruct(bank, queries, classes):
    masks, color, owners = bank
    truth, query_color, held = queries
    if np.intersect1d(owners, held).size:
        raise ValueError('A held food cannot provide its own template.')
    geometric_shapes = ellipses()
    bank_class = classes[owners]
    class_templates = {label: np.flatnonzero(bank_class == label) for label in np.unique(bank_class)}
    support = {}
    for condition, covered in occluders().items():
        visible = truth & ~covered
        color_before = color_summary(query_color, visible)
        bank_color = color_summary(color, masks & ~covered)
        robust_width = bank_color.std(0).clip(.05)
        a, b = bank_color / robust_width, color_before / robust_width
        chromatic = (np.square(a).sum(1) + np.square(b).sum(1)[:, None] - 2. * b @ a.T).clip(0.) / a.shape[1]
        geometry = distance(masks, visible, covered)
        scores = geometry + .25 * chromatic
        ellipse_scores = distance(geometric_shapes, visible, covered)
        inferred = bank_class[scores.argmin(1)]
        completions = {name: [] for name in METHODS[1:-1]}
        reflection = covered & ~covered[:, ::-1]
        for i, seen in enumerate(visible):
            completions['ellipse'].append(nearest(ellipse_scores[i], geometric_shapes, seen, covered, np.arange(len(geometric_shapes))))
            shared = nearest(scores[i], masks, seen, covered, owners)
            completions['shared-shape'].append(shared)
            completions['symmetric-shape'].append(np.where(reflection, seen[:, ::-1], shared))
            for name, label in (('inferred-class-shape', inferred[i]), ('known-class-shape', classes[held[i]])):
                completions[name].append(nearest(scores[i], masks, seen, covered, owners, class_templates.get(label)))
        shapes = {'visible': visible, **{name: np.stack(value) for name, value in completions.items()}, 'true-outline': truth}
        hidden_truth = truth & covered
        hidden_ratio = hidden_truth.sum((1, 2)) / truth.sum((1, 2)).clip(1)
        base = np.column_stack((color_before, shape_summary(visible)))
        features, diagnostics = {}, {}
        for name, result in shapes.items():
            np.testing.assert_array_equal(result & ~covered, visible)
            invented = result & covered
            area_error = abs(result.sum((1, 2)) - truth.sum((1, 2))) / truth.sum((1, 2)).clip(1)
            hidden_iou = (invented & hidden_truth).sum((1, 2)) / (invented | hidden_truth).sum((1, 2)).clip(1)
            diagnostics[name] = np.column_stack((area_error, hidden_iou))
            features[name] = base if name == 'visible' else np.column_stack((base, shape_summary(result)))
        support[condition] = {'features': features, 'diagnostic': diagnostics, 'hidden_ratio': hidden_ratio,
                              'recognized': inferred == classes[held]}
    return support


def take(bank, ids):
    keep = np.isin(bank[2], ids)
    return tuple(values[keep] for values in bank)


def fit_readout(features, truth, query):
    model = HistGradientBoostingRegressor(loss='absolute_error', max_iter=180, max_leaf_nodes=15,
                                         min_samples_leaf=24, l2_regularization=2., random_state=7)
    # Each arm has the same estimator and retains all directly visible information.
    models = []
    for label in truth.T:
        model.fit(features, label)
        models.append(model.predict(query).clip(0.))
    return np.column_stack(models)


def summarize(error, shape, rows, owner, scale, before):
    selected = owner[rows]
    objects = np.unique(selected)
    loss = ((error - before) / scale).mean(1) * 100.
    totals = np.array([loss[rows & (owner == food)].sum() for food in objects])
    counts = np.array([np.sum(selected == food) for food in objects])
    interval = None
    if len(objects) >= 2:
        draws = np.random.default_rng(7).integers(len(objects), size=(4000, len(objects)))
        delta = totals[draws].sum(1) / counts[draws].sum(1)
        interval = np.quantile(delta, [.025, .975]).tolist()
    return {'food_objects': len(objects), 'rows': int(rows.sum()), 'mae_ml_kcal': error[rows].mean(0).tolist(),
            'composite_pct': float((error[rows] / scale).mean() * 100.),
            'total_area_relative_mae_pct': float(shape[rows, 0].mean() * 100.),
            'hidden_outline_iou': float(shape[rows, 1].mean()), 'delta_vs_visible_pp': float(loss[rows].mean()),
            'paired_ci95_pp': interval}


def run():
    data = Development.load(PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    templates = inputs(data, data.train, TRAIN_TEMPLATES)
    training = inputs(data, data.train, TRAIN_QUERIES)
    fold_features = {condition: {} for condition in occluders()}
    for fit, held in data.folds(7):
        hold_rows = np.isin(training[2], held)
        values = reconstruct(take(templates, fit), take(training, held), data.classes)
        for condition, panel in values.items():
            for method, x in panel['features'].items():
                matrix = fold_features[condition].setdefault(method, np.full((len(training[2]), x.shape[-1]), np.nan))
                matrix[hold_rows] = x
        print(f'Shape templates matched for {len(held)} held training foods.', flush=True)
    if not all(np.isfinite(x).all() for table in fold_features.values() for x in table.values()):
        raise ValueError('Missing held training features')
    lock = OUTPUT / 'protocol.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'grid': SIZE,
                      'train_objects': len(data.train), 'training_template_slots': TRAIN_TEMPLATES,
                      'training_query_slots': TRAIN_QUERIES, 'methods': METHODS, 'development_evaluations': 0,
                      'historical_test_evaluations': 0, 'geometry': 'Fixed binary occluder supplied to every arm.'})
    development = inputs(data, data.val, tuple(range(VIEWS)))
    held_result = reconstruct(templates, development, data.classes)
    train_truth = data.targets[training[2]].astype(np.float64)
    owner = development[2]
    dev_truth = data.targets[owner].astype(np.float64)
    scale = data.targets[data.train].mean(0, dtype=np.float64)
    rows_out = []
    results = {}
    for condition, source in held_result.items():
        estimate = {name: fit_readout(fold_features[condition][name], train_truth, x) for name, x in source['features'].items()}
        hidden = source['hidden_ratio']
        partial = (hidden >= .10) & (hidden <= .90)
        groups = {'partial': partial, '10-to-45pct': partial & (hidden < .45), '45-to-90pct': partial & (hidden >= .45)}
        before = abs(estimate['visible'] - dev_truth)
        results[condition] = {'median_hidden_fraction': float(np.median(hidden[partial])),
                              'automatically_selected_class_accuracy': float(source['recognized'][partial].mean()),
                              'nearly_invisible_rows': int((hidden > .90).sum()), 'less_than_10pct_hidden_rows': int((hidden < .10).sum()),
                              'groups': {group: {name: summarize(abs(estimate[name] - dev_truth), source['diagnostic'][name], rows,
                                                                  owner, scale, before) for name in METHODS}
                                         for group, rows in groups.items() if rows.any()}}
        for i, food in enumerate(owner):
            for name in METHODS:
                rows_out.append((condition, data.objects[food]['object_id'], i % VIEWS, name, hidden[i],
                                 *source['diagnostic'][name][i], *dev_truth[i], *estimate[name][i]))
        print(condition, {name: (round(row['hidden_outline_iou'], 3), round(row['composite_pct'], 3))
                          for name, row in results[condition]['groups']['partial'].items()}, flush=True)
    path = OUTPUT / 'paired-results.csv'
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('occluder', 'food', 'view_slot', 'method', 'hidden_fraction', 'relative_area_error', 'hidden_iou',
                         'true_ml', 'true_kcal', 'predicted_ml', 'predicted_kcal'))
        writer.writerows(rows_out)
    atomic_json(OUTPUT / 'results.json', {'protocol_sha256': sha256(lock), 'ledger_sha256': sha256(path),
                'train_normalizers_ml_kcal': scale.tolist(), 'results': results, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
