"""Jointly train same-image invariance and capture genuine same-class size differences."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase9_resize_pairs as base
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase9-resize-size-v1')
WEIGHTS = (.25, 1.)
SAME_IMAGE = (0., .125, .5, 2.)
SAME_FOOD = (0., .25, 1., 4.)
RIDGE = .3
CHOICES = tuple((a, p, s, l) for a in WEIGHTS for p in SAME_IMAGE for s in SAME_FOOD for l in base.LINKS)


def pairs(classes, truth):
    a, b, weights = [], [], []
    for label in np.unique(classes):
        objects = np.flatnonzero(classes == label)
        left, right = np.tril_indices(len(objects), -1)
        i, j = objects[left], objects[right]
        vol = truth[:, 0]
        good = np.maximum(vol[i], vol[j]) >= 1.2 * np.minimum(vol[i], vol[j])
        a.extend(i[good])
        b.extend(j[good])
        weights.extend([1 / int(good.sum())] * int(good.sum()) if good.any() else ())
    w = np.asarray(weights)
    return np.asarray(a, dtype=int), np.asarray(b, dtype=int), w / w.sum()


def forecast(known, query, truth, classes, configurations):
    train, held = base.image_design(known, query)
    n, views, size = train.shape[1:]
    normalize = truth.mean(0)
    labels = np.column_stack((np.log1p(truth), np.sqrt(truth / normalize)))
    rows = np.repeat(labels, views, axis=0)
    x = train.reshape(len(base.source.VARIANTS), -1, size).astype(np.float64)
    n_rows = len(rows)
    x0 = x[0]
    aug = x[1:].reshape(-1, size)
    cov0, cov1 = x0.T @ x0 / n_rows, aug.T @ aug / len(aug)
    xy0, xy1 = x0.T @ rows / n_rows, x[1:].mean(0).T @ rows / n_rows
    mean0, mean1 = x0.mean(0), aug.mean(0)
    delta = (x[1:] - x0).reshape(-1, size)
    same_image = delta.T @ delta / len(delta)
    i, j, weights = pairs(classes, truth)
    original_object_signature = x0.reshape(n, views, size).mean(1)
    physical_gap = original_object_signature[i] - original_object_signature[j]
    physical_target_gap = labels[i] - labels[j]
    weighted = physical_gap.T * weights
    same_class = weighted @ physical_gap
    same_class_target = weighted @ physical_target_gap
    mean_y = labels.mean(0)
    l2 = RIDGE * np.eye(size) / n
    all_w, all_b = {}, {}
    family = list(dict.fromkeys(k[:3] for k in configurations))
    for a, p, s in family:
        fraction = a / (1. + a)
        cx = mean0 * (1. - fraction) + fraction * mean1
        cov = (1. - fraction) * cov0 + fraction * cov1 - np.outer(cx, cx)
        xy = (1. - fraction) * xy0 + fraction * xy1 - np.outer(cx, mean_y)
        coef = np.linalg.solve(cov + p * same_image + s * same_class + l2, xy + s * same_class_target)
        all_w[a, p, s] = coef
        all_b[a, p, s] = mean_y - cx @ coef
    values = held @ np.column_stack(tuple(all_w.values())) + np.concatenate(tuple(all_b.values()))
    values = values.reshape(*query['full'].shape[:3], len(family), 4)
    answer = {}
    for cfg in configurations:
        k = family.index(cfg[:3])
        answer[cfg] = (np.expm1(values[..., k, :2].clip(0., 9.3)) if cfg[-1] == 'log'
                       else np.square(values[..., k, 2:].clip(0.)) * normalize)
    return answer


def row_name(config):
    a, p, s, link = config
    return f'a{a:g}-same-image{p:g}-same-class{s:g}-{link}'


def fit_cv(data, train, truth):
    predictions = {config: np.full((*train['full'].shape[:3], 2), np.nan) for config in CHOICES}
    for number, (fit, held) in enumerate(data.folds(base.source.kernels.SEED), 1):
        f, h = (np.searchsorted(data.train, x) for x in (fit, held))
        known, query = ({k: v[:, ids] for k, v in train.items()} for ids in (f, h))
        table = forecast(known, query, truth[f], data.classes[fit], CHOICES)
        for rule, values in table.items():
            predictions[rule][:, h] = values
        print(f'Fold {number}/5 with same-class physical size supervision.', flush=True)
    if not all(np.isfinite(x).all() for x in predictions.values()):
        raise ValueError('All held training images need predictions.')
    scores = base.model_cards(predictions, truth, truth.mean(0))
    first, second, w = pairs(data.classes[data.train], truth)
    signs = np.sign(truth[first] - truth[second])
    for key, values in predictions.items():
        midpoint = values[0].mean(1)
        direction = np.sign(midpoint[first] - midpoint[second])
        scores[key]['same_class_physical_pair_sign_agreement'] = (((signs == direction) * w[:, None]).sum(0)).tolist()
    return scores


def choose(scores, previous_path):
    previous = read_json(previous_path)
    original = previous['training_only'][base.row_name(previous['selected']['original-only'])]['scores']['original']['composite_pct']

    def criteria(cfg):
        row = scores[cfg]
        return row['scores']['original']['composite_pct'], row['worst_transformed_composite_pct']

    def rank(k):
        o, w = criteria(k)
        return w, o

    full = [key for key in scores if key[1] and key[2]]
    selected = min(full, key=rank)
    return {'dual-consistency-minimax': selected, 'dual-consistency-balanced': min(full, key=lambda k: sum(criteria(k))),
            'dual-consistency-preserve-original': min((k for k in full if criteria(k)[0] <= original), key=rank, default=None),
            'no-real-size-contrast': (*selected[:2], 0., selected[-1]),
            'no-digital-zoom-consistency': (selected[0], 0., selected[2], selected[-1])}


def run(stage):
    data = Development.load(PREPARED)
    raw, _, metadata = base.source.cache(data, base.source.OUTPUT, 'train')
    truth = data.targets[data.train].astype(np.float64)
    prior_lock = base.OUTPUT / 'training-lock.json'
    source_result = base.OUTPUT / 'results.json'
    protocol = {'script_sha256': sha256(__file__), 'dataset': data.fingerprint, 'prior_lock_sha256': sha256(prior_lock),
                'prior_result_sha256': sha256(source_result), 'training_features_sha256': metadata['sha256'],
                'test_evaluations': 0, 'training_objects': len(data.train), 'images_per_prediction': 1}
    lock = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        scores = fit_cv(data, raw, truth)
        choices = choose(scores, prior_lock)
        atomic_json(lock, {**protocol, 'selected': choices, 'training_only': {row_name(key): v for key, v in scores.items()},
                           'development_evaluations': 0})
        print(choices, flush=True)
        return
    frozen = read_json(lock)
    if any(frozen[k] != v for k, v in protocol.items()):
        raise ValueError('The fitting protocol changed after choices were locked.')
    dev, _, held = base.source.cache(data, base.source.OUTPUT, 'dev')
    if any(held[k] != metadata[k] for k in ('checkpoint_sha256', 'source_sha256', 'variant_order')):
        raise ValueError('Training and development image transformations differ.')
    keys = {name: tuple(cfg) for name, cfg in frozen['selected'].items() if cfg}
    predicted = forecast(raw, dev, truth, data.classes[data.train], tuple(dict.fromkeys(keys.values())))
    evaluation = {k: predicted[value] for k, value in keys.items()}
    scores = base.model_cards(evaluation, data.targets[data.val].astype(float), truth.mean(0))
    archive = OUTPUT / 'development-predictions.npz'
    if archive.exists():
        raise FileExistsError(archive)
    np.savez(archive, ids=data.val, frames=data.view_indices[data.val], **evaluation)
    atomic_json(OUTPUT / 'results.json', {'results': scores, 'archive_sha256': sha256(archive),
                'training_lock_sha256': sha256(lock), 'development_features_sha256': held['sha256'],
                'development_images_per_variant': held['rows_per_variant'], 'test_evaluations': 0, 'selected': frozen['selected'],
                'training_same_class_volume_pairs': len(pairs(data.classes[data.train], truth)[0])})
    for name, row in scores.items():
        print(name, row['scores']['original']['composite_pct'], row['worst_transformed_composite_pct'], row['average_zoom_drift_pp'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
