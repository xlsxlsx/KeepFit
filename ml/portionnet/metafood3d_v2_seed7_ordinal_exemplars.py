"""Learn same-class volume comparisons and transfer their extrapolation conservatively."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import metafood3d_v2_seed7_area_mass as area
from . import metafood3d_v2_seed7_mesh_virtual as virtual
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_geometry_gate import HEADS, REF_WEIGHT, SOURCE, train_ledger
from .metafood3d_v2_seed7_strong_geometry_gate import matched_rgb, train_rgb
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


ANCHOR = virtual.OUTPUT / 'locked-virtual-transfer.csv'
OUTPUT = common.ROOT / 'metafood3d-v2-seed7-ordinal-exemplars-v1'
MODES = ('retrieval', 'ordered-ratio', 'tail-ratio')
THRESHOLDS = np.log(np.array([.50, .67, .87, 1., 1.15, 1.5, 2.], dtype=np.float32))
NEIGHBORS = 12


def standardize(features, fit):
    q1, center, q3 = np.quantile(features[fit].reshape(-1, features.shape[-1]), (.25, .5, .75), axis=0)
    return ((features - center) / ((q3 - q1) / 1.349).clip(.04)).clip(-5, 5).astype(np.float32)


def nearest(query, support):
    distances = np.square(query[..., None, :] - support).mean(-1)
    return np.argmin(distances, axis=-1)


def comparison_features(query, support, query_shape, support_shape):
    delta = (query - support).clip(-6., 6.)
    compact = np.tanh(.5 * (query_shape + support_shape))
    return np.concatenate((delta, delta * compact), axis=-1)


def fit_comparison(data, fit, shape, size):
    size_sample, truth_ratio, weights = [], [], []
    pair_count = 0
    truth = np.zeros(len(data.objects), np.float32)
    truth[fit] = np.log1p(data.targets[fit, 0])
    for category in np.unique(data.classes[fit]):
        members = fit[data.classes[fit] == category]
        pairs = [(i, j) for pair in combinations(members, 2) for i, j in (pair, pair[::-1])]
        if not pairs:
            continue
        left, right = np.asarray(pairs).T
        rview = nearest(shape[left], shape[right, None])
        reference = size[right[:, None], rview]
        context = shape[right[:, None], rview, 4:5]
        size_sample.append(comparison_features(size[left], reference, shape[left, :, 4:5], context))
        pair_count += len(pairs) // 2
        truth_ratio.append(np.repeat(truth[left] - truth[right], VIEWS))
        weights.append(np.full(len(left) * VIEWS, 1. / np.sqrt(len(left)), dtype=np.float32))
    candidates = np.concatenate(size_sample).reshape(-1, size_sample[0].shape[-1])
    y = torch.from_numpy(np.concatenate(truth_ratio)).float()
    margin = torch.from_numpy(THRESHOLDS)
    label = (y[:, None] > margin).float()
    x = torch.from_numpy(candidates)
    sample_weight = torch.from_numpy(np.concatenate(weights))
    sample_weight /= sample_weight.mean()
    coefficient = nn.Parameter(torch.zeros(x.shape[1]))
    log_scale = nn.Parameter(torch.tensor(1.1))
    optimizer = torch.optim.LBFGS([coefficient, log_scale], max_iter=45, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad(set_to_none=True)
        scale = log_scale.exp().clamp(.5, 12.)
        logit = (x @ coefficient)[:, None] - margin * scale
        error = F.binary_cross_entropy_with_logits(logit, label, reduction='none').mean(1)
        loss = (error * sample_weight).mean() + .025 * coefficient.square().sum() + .025 * (log_scale - 1.1).square()
        loss.backward()
        return loss

    optimizer.step(closure)
    state = {'comparison_coefficients': coefficient.detach().numpy().tolist(),
             'inverse_temperature': float(log_scale.detach().exp().clamp(.5, 12.)),
             'same_class_training_pairs': pair_count, 'pair_rows': int(len(y))}
    return state


def weighted_median(values, weights):
    order = np.argsort(values, axis=-1)
    cdf = np.take_along_axis(weights, order, axis=-1).cumsum(-1)
    first = (cdf < .5 * cdf[..., -1:]).sum(-1).clip(0, values.shape[-1] - 1)
    return np.take_along_axis(np.take_along_axis(values, order, axis=-1), first[:, None], axis=-1).ravel()


def predict(data, visual, outline, geometry, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Original views must be grouped by object in all comparisons.')
    shape = standardize(area.relative_geometry(geometry), fit)
    size = standardize(np.concatenate((.5 * outline[..., :1], outline[..., 1:3], geometry[..., 12:21]), axis=-1), fit)
    state = fit_comparison(data, fit, shape, size)
    coefficient = np.asarray(state['comparison_coefficients'], dtype=np.float32)
    temperature = state['inverse_temperature']
    average = []
    for feature in visual:
        center = feature[fit].mean((0, 1))
        support = common.unit(feature[fit].mean(1) - center)
        held = common.unit(feature[query].reshape(-1, feature.shape[-1]) - center)
        average.append(held @ support.T)
    similarity = .50 * average[0] + .25 * average[1] + .25 * average[2]
    label = data.classes[fit]
    counts = np.bincount(label, minlength=len(data.labels))
    indicators = np.eye(len(data.labels), dtype=np.float32)[label]
    ranks = np.exp(14. * (similarity - similarity.max(1, keepdims=True)))
    category = (ranks @ indicators) / counts.clip(1.) ** .30
    category /= category.sum(1, keepdims=True)
    preferred = category.argmax(1)
    confidence = category.max(1)
    truth = np.log1p(data.targets[fit, 0])
    maximum = {k: np.flatnonzero(label == k)[truth[label == k].argmax()] for k in np.unique(label)}
    strongest = np.array([maximum[k] for k in preferred], dtype=np.int64)
    score = 9. * similarity + .75 * np.log(category[:, label].clip(1.e-10)) - .35 * np.log(counts[label])
    chosen = np.argpartition(-score, kth=NEIGHBORS - 1, axis=1)[:, :NEIGHBORS]
    support = np.concatenate((chosen, strongest[:, None]), axis=1)
    query_shape = shape[query].reshape(-1, shape.shape[-1])
    query_size = size[query].reshape(-1, size.shape[-1])
    results = []
    for first in range(0, len(similarity), 256):
        stop = min(first + 256, len(similarity))
        row = slice(first, stop)
        ids = fit[support[row]]
        angles = nearest(query_shape[row, None, :], shape[ids])
        q_shape = query_shape[row, None, 4:5]
        x = comparison_features(query_size[row, None], size[ids, angles], q_shape, shape[ids, angles, 4:5])
        logit = x @ coefficient
        amount = (logit[:, :-1] / temperature).clip(-.65, .65)
        selected_score = np.take_along_axis(score[row], chosen[row], axis=1)
        weights = np.exp(selected_score - selected_score.max(1, keepdims=True))
        reference_truth = truth[chosen[row]]
        reference = weighted_median(reference_truth, weights)
        corrected = weighted_median(reference_truth + amount, weights)
        above = 1. / (1. + np.exp(-(logit[:, -1] - temperature * np.log(1.15)).clip(-30, 30)))
        good_tail = (counts[preferred[row]] >= 3) & (confidence[row] >= .45) & (above >= .65)
        result = np.stack((reference, (corrected - reference).clip(-.5, .5),
                           good_tail * (corrected - reference).clip(0., .5),
                           above, confidence[row], preferred[row], good_tail), axis=-1)
        results.append(result)
    result = np.concatenate(results).reshape(len(query), VIEWS, -1)
    state['extrapolating_single_images'] = int(result[..., -1].sum())
    return result, state


def offset(base, comparisons, mode):
    if mode == 'retrieval':
        return (comparisons[..., 0] - np.log1p(base[..., 0])).clip(-.5, .5)
    return comparisons[..., MODES.index(mode)]


def corrected(base, comparisons, mode, amount):
    if not amount:
        return base.copy()
    result = base.copy()
    result[..., 0] = np.expm1(np.log1p(base[..., 0]) + amount * offset(base, comparisons, mode)).clip(0.)
    return result


def run(output):
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    visual, outline, appearance_hash = common.rgb_inputs(data)
    geometry, geometry_stamp = common.checked_moge(comparison.DENSE, data, comparison.WEIGHT_SHA256)
    cropped, framed, strong_hashes = matched_rgb(data)
    anchor_result = read_json(virtual.OUTPUT / 'results.json')
    anchor_lock = read_json(virtual.OUTPUT / 'training-lock.json')
    prior = virtual.OUTPUT / 'training-oof.npz'
    if (anchor_result['candidates']['locked-virtual-transfer']['ledger_sha256'] != sha256(ANCHOR)
            or anchor_result['training_lock_sha256'] != sha256(virtual.OUTPUT / 'training-lock.json')
            or anchor_result['dataset'] != data.fingerprint or anchor_result['test_evaluations'] != 0
            or anchor_lock['training_oof_sha256'] != sha256(prior)):
        raise ValueError('Current frozen reference or its training counterpart changed.')
    with np.load(prior, allow_pickle=False) as archive:
        if not np.array_equal(archive['ids'], data.train):
            raise ValueError('Prior virtual adjustment changed the original training identity order.')
        adjustment = (np.log1p(archive['virtual-scale']) - np.log1p(archive['matched-weight'])).clip(-.5, .5)
    strengths = np.asarray(anchor_lock['oof_selected_strength'])
    geometry_source = SOURCE / 'training-lock.json'
    geometry_lock = read_json(geometry_source)
    if (read_json(SOURCE / 'results.json')['training_lock_sha256'] != sha256(geometry_source)
            or geometry_lock['dataset'] != data.fingerprint or geometry_lock['seed'] != common.SEED
            or geometry_lock['test_evaluations'] != 0
            or not np.array_equal(geometry_lock['oof_locked_strengths']['dense3-over-base2'], REF_WEIGHT)):
        raise ValueError('The previously locked baseline geometry correction changed.')
    geometry_ledgers = {name: SOURCE / f'{name}-oof.csv' for name in HEADS}
    left, right = (train_ledger(data, path) for path in geometry_ledgers.values())
    if any(abs(metrics(data, values, data.train)['selection_score'] - geometry_lock['oof'][name]['selection_score']) > 1.e-9
           for name, values in zip(HEADS, (left, right), strict=True)):
        raise ValueError('Archived geometry training scores cannot be replayed.')
    moge_change = (np.log1p(right) - np.log1p(left)).clip(-.5, .5) * REF_WEIGHT
    base = np.full((len(data.train), VIEWS, 2), np.nan)
    comparison_oof = np.full((len(data.train), VIEWS, 7), np.nan)
    records, positions, above = [], [], []
    for number, (fit, held) in enumerate(data.folds(common.SEED), 1):
        before = geometry_lock['folds'][number - 1]
        mesh_before = anchor_lock['folds'][number - 1]
        if (not np.array_equal(before['fit_objects'], fit) or not np.array_equal(before['held_objects'], held)
                or not np.array_equal(mesh_before['fit_ids'], fit) or not np.array_equal(mesh_before['query_ids'], held)):
            raise ValueError('The strong baseline sources do not use paired original training folds.')
        comparison_oof[np.searchsorted(data.train, held)], state = predict(data, visual, outline, geometry, fit, held)
        query = np.searchsorted(data.train, held)
        rgb, settings = train_rgb(data, cropped, framed, fit)
        base[query] = np.expm1(np.log1p(rgb[held]) + moge_change[query] + strengths * adjustment[query]).clip(0.)
        ranges = {k: data.targets[fit[data.classes[fit] == k], 0].max() for k in np.unique(data.classes[fit])}
        extreme = np.array([i for i in held if data.classes[i] in ranges and data.targets[i, 0] > ranges[data.classes[i]]])
        above.extend(extreme.tolist())
        positions.append(query)
        records.append({'fit': fit.tolist(), 'held': held.tolist(), 'rgb_mix': settings,
                        'above_fitted_class_range_for_diagnosis': extreme.tolist(), **state})
        print(f'Ordinal exemplar fold {number}/5; {state["same_class_training_pairs"]} pairs, '
              f'{state["extrapolating_single_images"]} held views pass the predicted-tail gate.', flush=True)
    if not np.isfinite(base).all() or not np.isfinite(comparison_oof).all():
        raise ValueError('Every training row must be held exactly once.')
    physical = data.targets[data.train, None, 0]
    above = np.searchsorted(data.train, above)
    before = np.abs(base[..., 0] - physical)
    measured, chosen = {}, {}
    for mode in MODES:
        entries = []
        for amount in common.STRENGTHS:
            trial = corrected(base, comparison_oof, mode, float(amount))
            change = np.abs(trial[..., 0] - physical) - before
            group = np.asarray([change[index].mean() for index in positions])
            priority = group.mean() + .25 * group.std()
            entries.append({'strength': float(amount), 'oof': metrics(data, trial, data.train),
                            'delta_volume_by_fold_ml': group.tolist(), 'selected_objective_ml': float(priority),
                            'above_range_training_delta_ml': float(change[above].mean()),
                            'qualified': bool(priority < 0 and (group < 0).sum() >= 4)})
        measured[mode] = entries
        chosen[mode] = min((e for e in entries if e['qualified']), default=entries[0], key=lambda e: e['selected_objective_ml'])
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'training-lock.json'
    atomic_json(lock, {'seed': common.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1,
                'test_evaluations': 0, 'no_dev_labels_for_fitting_or_selection': True, 'source_sha256': sha256(Path(__file__)),
                'anchor_sha256': sha256(ANCHOR), 'dino_sha256': appearance_hash, 'moge3': geometry_stamp,
                'strong_oof_source_hashes': strong_hashes, 'virtual_training_source_hash': sha256(prior),
                'geometry_training_source_hashes': {name: sha256(path) for name, path in geometry_ledgers.items()},
                'pair_target_log_thresholds': THRESHOLDS.tolist(), 'nearest_training_specimens_per_image': NEIGHBORS,
                'folds': records, 'base_oof': metrics(data, base, data.train), 'trials': measured, 'chosen': chosen,
                'oof_above_class_training_range_count': len(above), 'oof_above_range_gate_recall': float(comparison_oof[above, :, -1].mean())})
    reference = open_ledger(ANCHOR, data)
    estimates, full = predict(data, visual, outline, geometry, data.train, data.val)
    rows = {}
    for mode, recipe in chosen.items():
        forecast = corrected(reference, estimates, mode, recipe['strength'])
        path = output / f'{mode}.csv'
        save_predictions(path, data, forecast, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), forecast)
        scores = metrics(data, forecast, data.val)
        rows[mode] = {'selection': recipe, 'score': scores, 'paired': paired(data, reference, forecast), 'ledger_sha256': sha256(path)}
        print(f'{mode}: {scores["selection_score"]:.6%} using transfer {recipe["strength"]}.', flush=True)
    atomic_json(output / 'results.json', {'seed': common.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1,
                'test_evaluations': 0, 'energy_kept_from_reference': True, 'training_lock_sha256': sha256(lock),
                'anchor_sha256': sha256(ANCHOR), 'anchor': metrics(data, reference, data.val), 'rows': rows, 'fit': full})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
