"""Cross-fit a local physical-rank correction for one-image portion predictions."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_crossfit import MOGE, OUTPUT as CROSSFIT
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_view_distill import ANCHOR, CACHE, SEED, load_features, unit
from .metafood3d_v2_under30 import Development, OUTPUT as UNDER30, VIEWS, foreground_cache, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-rank-calibration-v1')
MIXES = {'anchor': (1., 0., 0.), 'geometry': (.5, .5, 0.), 'appearance': (.5, .3, .2)}
NEIGHBORS = (12, 32, 64)
STRENGTHS = (.15, .35, .65)
MAX_LOG_RATIO = .65
AGREEMENT_BAND = .35
BATCH = 96


def descriptors(data, compact):
    outline = foreground_cache(data, UNDER30)
    g = np.load(MOGE, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
    # One-image measures of dimensional size and shape. Log area is converted to a linear-size scale.
    return np.concatenate((.5 * outline[..., :1], outline[..., 1:3], g[..., 15:18],
                           g[..., 18:19] / 3., g[..., 19:20] / 2., g[..., 20:21] / 3., compact), -1)


def squared_distance(queries, keys):
    return (np.square(queries).sum(-1)[:, None] + np.square(keys).sum(-1) - 2 * queries @ keys.T).clip(0.) / keys.shape[1]


def standardize(fit, query):
    reference = fit.reshape(-1, fit.shape[-1])
    q1, median, q3 = np.quantile(reference, [.25, .50, .75], axis=0)
    size = np.maximum((q3 - q1) / 1.349, .04).astype(np.float32)
    median = median.astype(np.float32)
    normalize = lambda value: ((value.reshape(-1, value.shape[-1]) - median) / size).clip(-5., 5.)
    return normalize(fit), normalize(query)


def median_residual(residuals, weights):
    order = np.argsort(residuals, axis=-2, kind='stable')
    sorted_residuals = np.take_along_axis(residuals, order, axis=-2)
    sorted_weights = np.take_along_axis(np.broadcast_to(weights[..., None], residuals.shape), order, axis=-2)
    first = (sorted_weights.cumsum(axis=-2) < .5 * sorted_weights.sum(axis=-2, keepdims=True)).sum(axis=-2, keepdims=True)
    return np.take_along_axis(sorted_residuals, first, axis=-2).squeeze(-2)


def local_ranks(fit_anchor, query_anchor, fit_shape, query_shape, fit_rgb, query_rgb, true_fit, choices):
    if fit_anchor.ndim != 3 or query_anchor.ndim != 3 or fit_anchor.shape[1:] != (VIEWS, 2) or query_anchor.shape[1:] != (VIEWS, 2):
        raise ValueError('Expected one two-quantity prediction per RGB view.')
    num_objects = len(fit_anchor)
    residuals = (np.log1p(true_fit[:, None]) - np.log1p(fit_anchor)).clip(-MAX_LOG_RATIO, MAX_LOG_RATIO)
    fit_size, query_size = standardize(np.log1p(fit_anchor), np.log1p(query_anchor))
    fit_shape, query_shape = standardize(fit_shape, query_shape)
    selected = {key: np.empty((len(query_size), 2), dtype=np.float32) for key in choices}
    fit_rgb = unit(fit_rgb.reshape(-1, fit_rgb.shape[-1]))
    query_rgb = unit(query_rgb.reshape(-1, query_rgb.shape[-1]))
    rows = np.arange(num_objects)
    for first in range(0, len(query_size), BATCH):
        end = min(first + BATCH, len(query_size))
        primary = squared_distance(query_size[first:end], fit_size)
        geometry = squared_distance(query_shape[first:end], fit_shape)
        semantic = 2. * (1. - query_rgb[first:end] @ fit_rgb.T).clip(0.)
        for mode in dict.fromkeys(name for name, _ in choices):
            p, g, s = MIXES[mode]
            distance = (p * primary + g * geometry + s * semantic).reshape(end - first, num_objects, VIEWS)
            # Give each comparison object at most one vote, using its closest training view.
            view_for_object = np.argmin(distance, axis=2)
            best_distance = np.take_along_axis(distance, view_for_object[..., None], axis=2).squeeze(2)
            order = np.argsort(best_distance, axis=1, kind='stable')
            object_residuals = residuals[rows[None, :], view_for_object]
            for name, count in choices:
                if name != mode:
                    continue
                members = order[:, :count]
                distances = np.take_along_axis(best_distance, members, axis=1)
                values = np.take_along_axis(object_residuals, members[..., None], axis=1)
                gap = distances - distances[:, :1]
                weights = np.exp(-gap / np.maximum(gap[:, -1:], .05))
                selected[(mode, count)][first:end] = median_residual(values, weights)
    return {key: value.reshape(query_anchor.shape) for key, value in selected.items()}


def shifted(base, correction, strength):
    return np.maximum(0., np.expm1(np.log1p(base) + strength * correction))


def fit_training(data, shape, rgb, anchor):
    choices = list((mode, count) for mode in MIXES for count in NEIGHBORS)
    adjustments = {key: np.full_like(anchor, np.nan) for key in choices}
    fold_info = []
    for index, (fit, held) in enumerate(data.folds(SEED), 1):
        fi = np.searchsorted(data.train, fit)
        hi = np.searchsorted(data.train, held)
        if np.intersect1d(fit, held).size or not np.array_equal(data.train[fi], fit) or not np.array_equal(data.train[hi], held):
            raise ValueError('Calibration must use disjoint original training objects.')
        correction = local_ranks(anchor[fi], anchor[hi], shape[fit], shape[held], rgb[fit], rgb[held], data.targets[fit], choices)
        for key, values in correction.items():
            if np.isfinite(adjustments[key][hi]).any():
                raise ValueError('Repeated held calibration object.')
            adjustments[key][hi] = values
        fold_info.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
        print(f'Computed calibration fold {index}/5.', flush=True)
    if any(not np.isfinite(value).all() for value in adjustments.values()):
        raise ValueError('Incomplete training correction ledger.')
    truth = data.targets[data.train, None].astype(np.float64)
    scale = truth[:, 0].mean(0)
    baseline = np.abs(anchor - truth).mean(1) / scale
    base_score = float(baseline.mean())
    records = [{'configuration': ['none', 0, 0.], 'objective': base_score, 'score': base_score,
                'metrics': metrics(data, anchor, data.train)}]
    ranked = sorted(adjustments)
    for key in ranked:
        for strength in STRENGTHS:
            prediction = shifted(anchor, adjustments[key], strength)
            candidate = np.abs(prediction - truth).mean(1) / scale
            fold_changes = [(candidate - baseline)[np.searchsorted(data.train, f['held_ids'])].mean() for f in fold_info]
            score = float(candidate.mean())
            # Prefer a consistent gain across independent training-object folds.
            objective = score + .4 * float(np.std(fold_changes))
            records.append({'configuration': [*key, strength], 'objective': objective, 'score': score,
                            'metrics': metrics(data, prediction, data.train), 'fold_changes': fold_changes})
    winner = min(records, key=lambda record: record['objective'])
    return winner, records, fold_info, adjustments


def matched_dev(data):
    values = []
    for index, (fit, held) in enumerate(data.folds(SEED), 1):
        folder = CROSSFIT / f'fold-{index}'
        certificate = read_json(folder / 'complete.json')
        stated = certificate['configuration']
        source = folder / 'predictions.npz'
        if (stated['dataset'] != data.fingerprint or certificate['predictions_sha256'] != sha256(source)
                or stated['inference_images'] != 1 or stated['test_evaluations'] != 0
                or not np.array_equal(stated['training_ids'], fit) or not np.array_equal(stated['held_training_ids'], held)
                or certificate['candidate_axes'] != ['direct', 'factor', 'size_fusion', 'mean']):
            raise ValueError('Could not verify matched development forecast source and identity order.')
        with np.load(source, allow_pickle=False) as stored:
            output = stored['development']
        if output.shape != (len(data.val), VIEWS, 4, 2) or not np.isfinite(output).all():
            raise ValueError('Malformed matched development forecast.')
        values.append(np.stack((output[..., 0, 0], output[..., 1, 1]), -1))
    return np.stack(values)


def run(output, incumbent):
    data = Development.load(PREPARED)
    features, compact, anchor = load_features(data)
    appearance = np.concatenate(features, axis=-1).astype(np.float32)
    shape = descriptors(data, compact)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {'seed': SEED, 'dataset': data.fingerprint, 'train_objects': len(data.train),
                  'development_objects': len(data.val), 'test_evaluations': 0, 'images_per_prediction': 1,
                  'source_sha256': sha256(Path(__file__)), 'input_sha256': {str(path): sha256(path) for path in
                         (CACHE, MOGE, CROSSFIT / 'training-oof.npz', incumbent)},
                  'configs': {'mixes': MIXES, 'neighbors': NEIGHBORS, 'strengths': STRENGTHS,
                              'transfer_agreement_band': AGREEMENT_BAND, 'max_residual': MAX_LOG_RATIO}}
    atomic_json(output / 'protocol.json', provenance)
    winner, records, folds, adjustments = fit_training(data, shape, appearance, anchor)
    atomic_json(output / 'training-lock.json', {'provenance': provenance, 'winner': winner, 'records': records, 'folds': folds})
    name, count, strength = winner['configuration']
    key = (name, count)
    if strength:
        np.savez(output / 'training-adjustments.npz', ids=data.train, base=anchor, adjustment=adjustments[key])
    # Keep the query anchor matched to each of the five archived base models during calibration.
    matched_stack = matched_dev(data)
    matched = matched_stack.mean(0, dtype=np.float64)
    incumbent_values = open_ledger(incumbent, data)
    if strength:
        matched_calibrated = []
        for model in matched_stack:
            correction = local_ranks(anchor, model, shape[data.train], shape[data.val], appearance[data.train],
                                     appearance[data.val], data.targets[data.train], [key])[key]
            matched_calibrated.append(shifted(model, correction, strength))
        calibrated = np.mean(matched_calibrated, axis=0, dtype=np.float64)
        adjustment = np.log1p(calibrated) - np.log1p(matched)
        agreement = np.exp(-.5 * ((np.log1p(incumbent_values) - np.log1p(matched)) / AGREEMENT_BAND) ** 2)
        transferred = shifted(incumbent_values, adjustment * agreement, 1.)
    else:
        calibrated, transferred = matched.copy(), incumbent_values.copy()
    results = {'winner': winner, 'train_only_baseline': records[0], 'variants': {}, 'protocol': provenance}
    scores = [('matched', matched, matched), ('matched-calibrated', calibrated, matched),
              ('incumbent', incumbent_values, incumbent_values), ('incumbent-transferred', transferred, incumbent_values)]
    for measure, values, baseline in scores:
        path = output / f'{measure}.csv'
        save_predictions(path, data, values, data.val)
        results['variants'][measure] = {'metrics': metrics(data, values, data.val), 'paired': paired(data, baseline, values),
                                       'ledger_sha256': sha256(path)}
        print(measure, results['variants'][measure]['metrics'], flush=True)
    atomic_json(output / 'summary.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--incumbent', type=Path, default=ANCHOR)
    args = parser.parse_args()
    run(args.output, args.incumbent)
