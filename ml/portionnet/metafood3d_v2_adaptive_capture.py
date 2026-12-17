"""Lock a sequential 1–4 RGB capture policy on object-held training folds."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase11_multiview as multi
from . import metafood3d_v2_paper_scale_transfer as phase6
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_selective_view_next import features, regression
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-adaptive-capture-v1')
EXACT = (0, 10, 5, 15)
SCENARIOS = {
    'exact': EXACT,
    'all_minus_one': (0, 9, 4, 14),
    'all_plus_one': (0, 11, 6, 16),
    'some_minus_two': (0, 8, 6, 13),
    'some_plus_two': (0, 12, 4, 17),
}
RULES = ('gain', 'lookahead', 'predicted-error', 'disagreement', 'size')
BUDGETS = (1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 3.75, 4.00)
FRACTIONS = (0., .25, .50, .75, 1.)
MISSING_FRACTIONS = (.10, .25)


def window(values, offsets):
    return np.stack([np.roll(values, -offset, axis=1) for offset in offsets], axis=-2)


def observation(points, outline, offsets):
    q = window(points, offsets).astype(np.float64)
    details = window(features(points, outline), offsets).astype(np.float64)
    cumulative = q.cumsum(-2) / np.arange(1., len(offsets) + 1.)[:, None]
    observed = []
    for step in range(1, len(offsets)):
        seen = details[..., :step, :]
        disagreement = seen.std(-2)
        summary = np.concatenate((seen.mean(-2), disagreement, seen[..., 0, :6], seen[..., -1, :6]), axis=-1)
        combined = np.log1p(cumulative[..., step - 1, :])
        observed.append((summary, disagreement[..., :2].mean(-1), combined))
    return cumulative, observed


def subset(panel, selected):
    predictions, stages = panel
    return predictions[selected], [tuple(arr[selected] for arr in stage) for stage in stages]


def forecasts(train, truth, scale, query, fit, held):
    query_count = query['exact'][0][held].shape[:2]
    models = {name: np.empty((*query_count, len(RULES), 3)) for name in query}
    y = truth[fit, None, None, :]
    errors = {name: 100. * (np.abs(panel[0][fit] - y) / scale).mean(-1) for name, panel in train.items()}
    for stage in range(3):
        exact_error = errors['exact'][..., stage]
        gain = np.mean([arr[..., stage] - arr[..., stage + 1] for arr in errors.values()], axis=0)
        lookahead = np.mean([arr[..., stage] - arr[..., stage + 1:].mean(-1) for arr in errors.values()], axis=0)
        labels = np.stack((gain, lookahead, np.log1p(exact_error)), axis=-1)
        caps = np.quantile(np.abs(labels), .95, axis=(0, 1))
        feature = train['exact'][1][stage][0][fit]
        # The second and third decisions need a meaningful signal only after the earlier images exist.
        for name, panel in query.items():
            inputs, disagreement, log_level = (r[held] for r in panel[1][stage])
            fitted = regression(feature, labels.clip(-caps, caps), inputs, .15)
            magnitude = (np.expm1(log_level) / scale).mean(-1)
            uncertainty = magnitude if stage == 0 else disagreement
            models[name][..., stage] = np.concatenate((fitted, uncertainty[..., None], magnitude[..., None]), axis=-1)
    return models


def held_forecasts(data, train, truth, scale):
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    result = {name: np.full((*panel[0].shape[:2], len(RULES), 3), np.nan) for name, panel in train.items()}
    for group in groups:
        fit = np.setdiff1d(np.arange(len(truth)), group)
        predictions = forecasts(train, truth, scale, train, fit, group)
        for name, scored in predictions.items():
            result[name][group] = scored
    if any(not np.isfinite(a).all() for a in result.values()):
        raise ValueError('A held training specimen is missing sequential scores.')
    return groups, result


def learn_thresholds(score, fractions):
    active = np.ones(score.shape[:2], dtype=bool)
    thresholds = []
    for step, fraction in enumerate(fractions):
        cutoff = None
        if 0. < fraction < 1. and active.any():
            vals = score[..., step][active]
            cutoff = float(np.quantile(vals, 1. - fraction, method='higher'))
            active &= score[..., step] >= cutoff
        elif fraction == 0.:
            active[:] = False
        thresholds.append(cutoff)
    return thresholds


def choose_frames(score, fractions, thresholds, missing=None):
    capture = np.ones((*score.shape[:2], 4), dtype=bool)
    asks = np.zeros((*score.shape[:2], 3), dtype=bool)
    for step, (fraction, threshold) in enumerate(zip(fractions, thresholds, strict=True)):
        enough_score = fraction == 1. or (threshold is not None and score[..., step] >= threshold)
        asks[..., step] = capture[..., step] & enough_score
        capture[..., step + 1] = asks[..., step] if missing is None else asks[..., step] & ~missing[..., step]
    return capture.sum(-1), asks.sum(-1)


def estimate(cumulative, frames):
    row, view = np.indices(frames.shape)
    return cumulative[row, view, frames - 1]


def loss(estimate, truth, scale):
    return (np.abs(estimate - truth[:, None, :]) / scale).mean(-1) * 100.


def select(train, truth, scale, groups, scored):
    base = loss(train['exact'][0][..., 0, :], truth, scale)
    candidates = []
    for k, rule in enumerate(RULES):
        for fractions in product(FRACTIONS, repeat=3):
            if any(a == 0. and b > 0. for a, b in zip(fractions, fractions[1:])):
                continue
            threshold = learn_thresholds(scored['exact'][..., k, :], fractions)
            route = {}
            for name, (cumulative, _) in train.items():
                count, _ = choose_frames(scored[name][..., k, :], fractions, threshold)
                errors = loss(estimate(cumulative, count), truth, scale)
                route[name] = {'score_pct': float(errors.mean()), 'images': float(count.mean()),
                               'fold_delta_pp': [float((errors - base)[group].mean()) for group in groups]}
            candidates.append({'rule': rule, 'fractions': list(fractions), 'thresholds': threshold, 'training': route,
                               'worst_train_pct': max(x['score_pct'] for x in route.values()),
                               'max_train_images': max(x['images'] for x in route.values())})
    best = {}
    for cap in BUDGETS:
        allowed = [c for c in candidates if c['max_train_images'] <= cap + 1. / base.size
                   and sum(d < 0. for d in c['training']['exact']['fold_delta_pp']) >= 4]
        best[str(cap)] = min(allowed, key=lambda x: (x['worst_train_pct'], x['training']['exact']['score_pct'],
                                                    x['max_train_images']), default=None)
    return best, candidates


def summarize(data, values, frames, asks, single, two):
    truth = data.targets[data.val].astype(np.float64)
    scale = data.targets[data.train].mean(0, dtype=np.float64)
    error = loss(values, truth, scale)
    tail = error.ravel()[np.argsort(error.ravel())[-int(np.ceil(error.size * .10)):]]
    by_object = error.mean(-1)
    original = loss(single, truth, scale).mean(-1)
    report = metrics(data, values, data.val)
    report.update({'mean_images': float(frames.mean()), 'mean_requested_images': float(1. + asks.mean()),
                   'image_count': np.bincount(frames.ravel(), minlength=5)[1:].tolist(),
                   'mean_worst_10pct_pct': float(tail.mean()), 'object_p90_pct': float(np.quantile(by_object, .90)),
                   'worst_object_pct': float(by_object.max()), 'objects_improved_from_single': int((by_object < original).sum()),
                   'paired_vs_single': paired(data, single, values), 'paired_vs_two': paired(data, two, values)})
    return report


def write_actions(path, data, rows):
    with path.open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('training_mean_image_cap', 'object_id', 'first_rgb', 'second_rgb', 'third_rgb', 'fourth_rgb',
                         'volume_ml', 'energy_kcal'))
        for budget, frames, values in rows:
            for i, data_index in enumerate(data.val):
                sample = data.objects[data_index]
                for j in range(VIEWS):
                    paths = [sample['views'][(j + offset) % VIEWS] if k < frames[i, j] else '' for k, offset in enumerate(EXACT)]
                    writer.writerow((budget, sample['object_id'], *paths, *values[i, j]))


def run(stage):
    data = Development.load(PREPARED)
    multi.verify_order(data)
    raw, slots, archive = multi.train_reference(data)
    precise, signed_slots = phase6.base_oof(data)
    np.testing.assert_array_equal(slots, signed_slots)
    aligned = np.arange(len(slots))[:, None], slots
    raw[(*aligned, 0)] = precise
    outline, cache = multi.clean_features(data)
    train = {name: subset(observation(raw, outline[data.train], offsets), aligned) for name, offsets in SCENARIOS.items()}
    truth = data.targets[data.train].astype(np.float64)
    scale = truth.mean(0)
    metadata = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'approximate_training_reference_sha256': archive,
                'phase6_train_lock_sha256': sha256(phase6.OUTPUT / 'training-lock.json'), 'outline_cache_sha256': cache,
                'training_objects': len(data.train), 'signed_first_views_per_training_object': slots.shape[1],
                'training_other_views_are_proxy': True, 'historical_test_evaluations': 0}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        groups, held = held_forecasts(data, train, truth, scale)
        best, candidates = select(train, truth, scale, groups, held)
        atomic_json(lock_path, {**metadata, 'choices': best, 'development_evaluations': 0, 'screen': candidates})
        print({key: (x['rule'], x['fractions'], round(x['worst_train_pct'], 3)) for key, x in best.items() if x}, flush=True)
        return

    signed = read_json(lock_path)
    if any(signed[k] != v for k, v in metadata.items()):
        raise ValueError('Training lock does not describe the current script or data.')
    raw = open_ledger(phase6.REFERENCE, data)
    dev = {name: observation(raw, outline[data.val], offsets) for name, offsets in SCENARIOS.items()}
    scored = forecasts(train, truth, scale, dev, np.arange(len(truth)), np.arange(len(data.val)))
    exact = dev['exact'][0]
    single, two = exact[..., 0, :], exact[..., 1, :]
    controls = {str(k): summarize(data, exact[..., k - 1, :], np.full(exact.shape[:2], k),
                                np.full(exact.shape[:2], k - 1), single, two) for k in range(1, 5)}
    results = {}
    rows = []
    gen = np.random.default_rng(7)
    random_draws = gen.random((20, *exact.shape[:2], 3))
    truth = data.targets[data.val].astype(np.float64)
    for key, choices in signed['choices'].items():
        if choices is None:
            continue
        rule = RULES.index(choices['rule'])
        args = choices['fractions'], choices['thresholds']
        result = {'training_choice': {k: choices[k] for k in ('rule', 'fractions', 'thresholds')}, 'scenarios': {}}
        for name, (cumulative, _) in dev.items():
            score = scored[name][..., rule, :]
            frame_count, attempted = choose_frames(score, *args)
            values = estimate(cumulative, frame_count)
            result['scenarios'][name] = summarize(data, values, frame_count, attempted, single, two)
            if name == 'exact':
                rows.append((key, frame_count, values))
                prediction_path = OUTPUT / f'{key}-predictions.csv'
                save_predictions(prediction_path, data, values, data.val)
                np.testing.assert_array_equal(open_ledger(prediction_path, data), values)
                result['prediction_sha256'] = sha256(prediction_path)

        result['missing'] = {}
        for fraction in MISSING_FRACTIONS:
            replay = []
            for missing in random_draws < fraction:
                frames, _ = choose_frames(scored['exact'][..., rule, :], *args, missing=missing)
                replay.append((float(loss(estimate(exact, frames), truth, scale).mean()), float(frames.mean())))
            replay = np.asarray(replay)
            result['missing'][str(fraction)] = {'mean_pct': float(replay[:, 0].mean()), 'worst_pct': float(replay[:, 0].max()),
                                                'mean_images': float(replay[:, 1].mean()), 'repeats': len(random_draws)}
        results[key] = result
    path = OUTPUT / 'image-use.csv'
    write_actions(path, data, rows)
    atomic_json(OUTPUT / 'results.json', {**metadata, 'development_evaluations': 1, 'development_objects': len(data.val),
                'scenarios': SCENARIOS, 'training_lock_sha256': sha256(lock_path), 'image_use_sha256': sha256(path),
                'development_phase6_sha256': sha256(phase6.REFERENCE), 'fixed_controls': controls, 'adaptive_policies': results})
    print({key: (round(x['scenarios']['exact']['mean_images'], 3), round(100. * x['scenarios']['exact']['selection_score'], 3),
                 round(100. * max(p['selection_score'] for p in x['scenarios'].values()), 3),
                 round(x['missing']['0.1']['mean_pct'], 3)) for key, x in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
