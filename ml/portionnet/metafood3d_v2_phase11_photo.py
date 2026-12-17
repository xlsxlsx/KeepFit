"""Fit and score paired lighting augmentation on held food objects."""

import argparse

import numpy as np
from scipy.linalg import solve

from . import metafood3d_v2_phase11_photo_extract as encoded
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = encoded.OUTPUT
core = encoded.original
WEIGHTS = (.125, .25, .5, 1.)
CONDITIONS = tuple(encoded.LIGHT)


def read_features(data, side):
    path = OUT / f'{side}-features.npz'
    proof = read_json(path.with_suffix('.json'))
    if (proof['dataset'] != data.fingerprint or proof['source_sha256'] != sha256(encoded.__file__)
            or proof['weights_sha256'] != core.dino.HF_SHA or proof['feature_sha256'] != sha256(path)):
        raise ValueError('Paired image archive has changed.')
    vector, contour, digest = core.uni.common.rgb_inputs(data)
    idx = (data.train[:, None], core.train_indices(data)[0]) if side == 'train' else data.val
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['frames'], encoded.frames_for(data, side))
        np.testing.assert_array_equal(archive['arms'], encoded.arms_for(side))
        values = archive['features']
    feats = {name: values[:, :, i] for i, name in enumerate(encoded.arms_for(side))}
    # Only existing contour geometry remains fixed across lighting. Color is freshly encoded.
    geom = contour[idx][..., :16]
    source = {'cached_original_dino_sha256': digest, 'paired_features_sha256': proof['feature_sha256']}
    return {name: {'rgb': x, 'outline': geom} for name, x in {'original': vector[1][idx], **feats}.items()}, source


def concat(inputs):
    return {key: np.concatenate([x[key] for x in inputs]) for key in inputs[0]}


def predict(train, test, y, names, strengths, normalized=False):
    test_parts = [test[k] for k in names]
    out = {'original-trained': np.stack([core.fit_predict(train['original'], item, y, 0.) for item in test_parts])}
    if normalized:
        out['normalized'] = np.stack([core.fit_predict(train['normalize-original'], test['normalize-' + k], y, 0.) for k in names])
    known = concat([train[k] for k in ('original', *encoded.SEEN)])
    held = concat(test_parts)
    g, h = core.surface.visual_kernel([known['rgb']] * 3, [held['rgb']] * 3)
    a, b = core.kernels.numeric_kernel(known['outline'], held['outline'])
    left, right = g + .4 * a, h + .4 * b
    logged = np.log1p(y.astype(np.float64))
    median = logged.mean(0)
    labels = np.tile(logged - median, (1 + len(encoded.SEEN), 1))
    for weight in strengths:
        matrix = left.astype(np.float64)
        diagonal = np.repeat([1., *(1. / weight for _ in encoded.SEEN)], len(y))
        matrix.flat[::len(matrix) + 1] += core.uni.common.PENALTY * diagonal
        forecast = right @ solve(matrix, labels, assume_a='pos') + median
        out[f'aug-{weight:g}'] = np.expm1(forecast.clip(0., 9.3)).reshape(len(names), *test_parts[0]['rgb'].shape[:2], 2)
    return out


def fit(data, known, metadata):
    truth = data.targets[data.train].astype(np.float64)
    norm = truth.mean(0)
    names = ('original', *encoded.SEEN)
    model_names = ('original-trained', *[f'aug-{x:g}' for x in WEIGHTS])
    pred = {k: np.full((len(names), *known['original']['rgb'].shape[:2], 2), np.nan) for k in model_names}
    selectors = []
    for training, query in data.folds(7):
        if np.intersect1d(training, query).size or not np.isin(np.r_[training, query], data.train).all():
            raise ValueError('The held training object was included in fit.')
        i, j = (np.searchsorted(data.train, x) for x in (training, query))
        selectors.append(j)
        folds = ({arm: {k: v[x] for k, v in item.items()} for arm, item in known.items()} for x in (i, j))
        for arm, values in predict(*folds, truth[i], names, WEIGHTS).items():
            pred[arm][:, j] = values
        print(f'Lighting matched fold {len(selectors)}/5.', flush=True)
    if not all(np.isfinite(x).all() for x in pred.values()):
        raise ValueError('Incomplete held-training inference.')
    comparison = np.abs(pred['original-trained'] - truth[None, :, None]) / norm
    evidence = {}
    for arm, values in pred.items():
        errors = np.abs(values - truth[None, :, None]) / norm
        delta = (errors - comparison).mean((2, 3)) * 100
        fold = [float(delta[1:, x].mean()) for x in selectors]
        clean = float(delta[0].mean())
        evidence[arm] = {'clean_delta_pp': clean, 'shift_delta_pp': float(delta[1:].mean()),
                         'fold_shift_pp': fold, 'score_pct': (errors.mean((1, 2, 3)) * 100).tolist(),
                         'passes': clean <= .1 and sum(v < 0 for v in fold) >= 4}
    pick = min(model_names[1:], key=lambda k: (not evidence[k]['passes'], evidence[k]['shift_delta_pp']))
    path = OUT / 'training-oof.npz'
    np.savez_compressed(path, ids=data.train, conditions=names, **pred)
    atomic_json(OUT / 'training-lock.json', {**metadata, 'chosen': pick, 'grouped_evidence': evidence,
                 'train_oof_sha256': sha256(path), 'development_evaluations': 0})
    print(pick, evidence[pick], flush=True)


def evaluate(data, known, metadata):
    lock_path = OUT / 'training-lock.json'
    lock = read_json(lock_path)
    if any(metadata[k] != lock[k] for k in metadata) or lock['train_oof_sha256'] != sha256(OUT / 'training-oof.npz'):
        raise ValueError('Current experiment does not match its saved training protocol.')
    dev, dev_source = read_features(data, 'dev')
    labels, truth = (data.targets[ids].astype(np.float64) for ids in (data.train, data.val))
    norm = labels.mean(0)
    weight = float(lock['chosen'].removeprefix('aug-'))
    forecasts = predict(known, dev, labels, CONDITIONS, (weight,), normalized=True)
    before = np.abs(forecasts['original-trained'] - truth[None, :, None])
    bootstrap = np.random.default_rng(7).integers(len(truth), size=(5000, len(truth)))
    rows, metrics = [], {}
    for method, values in forecasts.items():
        errors = np.abs(values - truth[None, :, None])
        change = ((errors - before) / norm).mean((2, 3)) * 100
        book = {}
        for i, name in enumerate(CONDITIONS):
            book[name] = {'mae_ml_kcal': errors[i].mean((0, 1)).tolist(),
                          'composite_pct': float((errors[i] / norm).mean() * 100),
                          'paired_delta_pp': float(change[i].mean()),
                          'paired_ci95_pp': np.quantile(change[i, bootstrap].mean(1), (.025, .975)).tolist(),
                          'prediction_drift_from_own_clean_ml_kcal': np.abs(values[i] - values[0]).mean((0, 1)).tolist()}
            for j, obj in enumerate(data.val):
                for k, member in enumerate(data.objects[obj]['views']):
                    rows.append({'method': method, 'lighting': name, 'object_id': data.objects[obj]['object_id'], 'rgb_member': member,
                                 'volume_ml': float(values[i, j, k, 0]), 'energy_kcal': float(values[i, j, k, 1]),
                                 'truth_ml': float(truth[j, 0]), 'truth_kcal': float(truth[j, 1])})
        metrics[method] = book
    ledger = OUT / 'paired-predictions.csv'
    save_csv(ledger, rows)
    atomic_json(OUT / 'results.json', {**metadata, 'training_lock_sha256': sha256(lock_path), 'development_sources': dev_source,
                'ledger_sha256': sha256(ledger), 'images_per_condition': len(data.val) * core.VIEWS,
                'distinct_development_objects': len(data.val), 'development_evaluations': 1, 'metrics': metrics})
    print({method: {k: y['composite_pct'] for k, y in x.items()} for method, x in metrics.items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train', 'evaluate'))
    data = core.Development.load(core.uni.common.PREPARED)
    banks, source = read_features(data, 'train')
    proof = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'source_features': source,
             'training_lighting_shifts': list(encoded.SEEN), 'condition_order': list(CONDITIONS),
             'inference_images': 1, 'test_evaluations': 0}
    (fit if cli.parse_args().stage == 'train' else evaluate)(data, banks, proof)
