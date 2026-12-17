"""Transport measured portions between visually aligned single RGB observations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase5_unidepth_reference as incumbent
from . import metafood3d_v2_seed7_depthpro_compare as features
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = features.common.ROOT / 'metafood3d-v2-phase6-tail-transport-v1'
SCALES = ('silhouette-moge', 'silhouette-moge-depthpro')
STRENGTHS = (.0625, .125, .25, .5, .75, 1.)
TEMPERATURES = (9., 18.)
POSE_WEIGHTS = (0., .25)
ARMS = ('transfer-both', 'transfer-up', 'above-support', 'replace-both', 'replace-up')


def gather(bank, objects, slots, depth):
    rgb, outline, geometry = bank
    index = objects[:, None], slots
    outline, geometry = outline[index], geometry[index]
    crop, _, parts = [value[index] for value in rgb]
    visual = np.concatenate((np.sqrt(.75) * features.common.unit(crop),
                             np.sqrt(.25) * features.common.unit(parts)), axis=-1)
    pose = np.stack((outline[..., 1] - outline[..., 2], outline[..., 3],
                     geometry[..., 16] - geometry[..., 15], geometry[..., 17] - geometry[..., 15]), axis=-1)
    # Differences of these channels are in approximate log-volume units. The fixed units cancel.
    size = 1.5 * np.stack((outline[..., 0], geometry[..., 19], depth[..., 2]), axis=-1)
    return visual, pose, size


def weighted_quantile(samples, weights, q):
    order = np.argsort(samples, axis=-1)
    sorted_weight = np.take_along_axis(weights, order, axis=-1)
    grid = np.cumsum(sorted_weight, axis=-1) - .5 * sorted_weight
    i = (grid < q).sum(-1).clip(1, grid.shape[-1] - 1)
    indices = np.stack((i - 1, i), axis=-1)
    bounds = np.take_along_axis(grid, indices, axis=-1)
    values = np.take_along_axis(samples, np.take_along_axis(order, indices, axis=-1), axis=-1)
    fraction = ((q - bounds[..., 0]) / np.diff(bounds, axis=-1)[..., 0].clip(1.e-12)).clip(0., 1.)
    return values[..., 0] + fraction * (values[..., 1] - values[..., 0])


def matched_pairs(train, query):
    train_visual, train_pose, train_scale = train
    query_visual, query_pose, query_scale = query
    fit_count, fit_views = train_scale.shape[:2]
    views = np.prod(query_scale.shape[:2])
    train_visual = train_visual.reshape(fit_count * fit_views, -1)
    query_visual = query_visual.reshape(views, -1)
    center = train_visual.mean(0)
    train_embedding = features.common.unit(train_visual - center)
    query_embedding = features.common.unit(query_visual - center)
    similarity = (query_embedding @ train_embedding.T).reshape(views, fit_count, fit_views)
    width = train_pose.reshape(-1, train_pose.shape[-1]).std(0).clip(.15)
    distance = np.square((query_pose.reshape(views, 1, 1, -1) - train_pose[None]) / width).mean(-1)
    for pose_weight in POSE_WEIGHTS:
        score = similarity - pose_weight * distance.clip(0., 3.)
        best = score.argmax(-1)
        best_score = np.take_along_axis(score, best[..., None], axis=-1)[..., 0]
        query_difference = query_scale.reshape(views, 1, -1) - train_scale[np.arange(fit_count)[None], best]
        yield pose_weight, best_score, query_difference


def fit_exponents(data, fit, size):
    y = np.log1p(data.targets[fit].astype(np.float64))
    med = np.median(size, axis=1).astype(np.float64)
    pooled = np.zeros((med.shape[1], y.shape[1]))
    spread = np.zeros(med.shape[1])
    for cls in np.unique(data.classes[fit]):
        same = data.classes[fit] == cls
        x = (med[same] - np.median(med[same], axis=0)).clip(-1.5, 1.5)
        z = (y[same] - np.median(y[same], axis=0)).clip(-2., 2.)
        pooled += x.T @ z
        spread += np.square(x).sum(0)
    return (pooled / (spread[:, None] + .05 * len(fit))).clip(0., 1.5)


def forecast(data, fit, query, known, held, only=None):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Transport anchors must be disjoint original training objects.')
    labels = np.log1p(data.targets[fit].T.astype(np.float64))[None]
    exponents = {'fitted': fit_exponents(data, fit, known[-1]), 'physical': np.ones((3, 2))}
    models = {}
    for pose_weight, score, difference in matched_pairs(known, held):
        # Robust vote reduces sensitivity to focal-length bias in any one depth model.
        difference = difference.clip(-2., 2.)
        for temperature in TEMPERATURES:
            weights = np.exp(temperature * (score - score.max(-1, keepdims=True)))
            weights /= weights.sum(-1, keepdims=True)
            weights = weights[:, None]
            known_samples = np.broadcast_to(labels, (len(score), 2, len(fit)))
            unscaled = weighted_quantile(known_samples, np.broadcast_to(weights, known_samples.shape), .5)
            support = weighted_quantile(known_samples, np.broadcast_to(weights, known_samples.shape), .85)
            for mode, power in exponents.items():
                for channels, scale in zip((2, 3), SCALES, strict=True):
                    name = f'{pose_weight:g}/{temperature:g}/{mode}/{scale}'
                    if only is not None and name not in only:
                        continue
                    adjustment = difference[..., :channels, None] * power[:channels]
                    combined = np.median(adjustment, axis=-2)
                    # Require at least two agreeing cues for unconditional positive transport.
                    conservative = np.sort(adjustment, axis=-2)[..., channels - 2, :].clip(0.)
                    raw = known_samples + combined.transpose(0, 2, 1)
                    upwards = known_samples + conservative.transpose(0, 2, 1)
                    expanded = np.broadcast_to(weights, raw.shape)
                    amount = weighted_quantile(raw, expanded, .5)
                    upward = weighted_quantile(upwards, expanded, .5)
                    models[name] = np.stack((unscaled, amount, upward, support), axis=-1).reshape(*held[-1].shape[:2], 2, 4)
    return models


def proposals(anchor, model):
    plain, scaled, upward, support = np.moveaxis(model, -1, 0)
    level = np.log1p(anchor)
    shift = scaled - plain
    support_excess = (upward - np.maximum(level, support)).clip(0.)
    return {'transfer-both': shift.clip(-.6, .6), 'transfer-up': (upward - plain).clip(0., .6),
            'above-support': support_excess.clip(0., .6), 'replace-both': (scaled - level).clip(-.6, .6),
            'replace-up': (upward - level).clip(0., .6)}


def apply(anchor, shift, strength):
    return np.where(shift == 0., anchor, np.expm1((np.log1p(anchor) + strength * shift).clip(0., 9.3)))


def tail_masks(data, fit, query):
    truth = data.targets[query]
    outside = np.zeros(truth.shape, dtype=bool)
    within = np.zeros(truth.shape, dtype=bool)
    for cls in np.unique(data.classes[query]):
        selection = data.classes[query] == cls
        same = fit[data.classes[fit] == cls]
        if len(same) >= 2:
            outside[selection] = truth[selection] > data.targets[same].max(0)
            within[selection] = truth[selection] >= np.quantile(data.targets[same], .75, axis=0)
    return {'global_top_quartile': truth >= np.quantile(data.targets[fit], .75, axis=0),
            'class_top_quartile': within, 'above_class_training_max': outside}


def gate(data, anchor, models, folds):
    truth = data.targets[data.train, None]
    masks = {name: np.zeros((len(data.train), 2), dtype=bool) for name in tail_masks(data, *folds[0])}
    groups = []
    for fit, query in folds:
        row = np.searchsorted(data.train, query)
        groups.append(row)
        for name, condition in tail_masks(data, fit, query).items():
            masks[name][row] = condition
    trials = [[{'model': None, 'arm': None, 'strength': 0., 'eligible': True, 'change': 0.}] for _ in range(2)]
    for name, model in models.items():
        for arm, shift in proposals(anchor, model).items():
            for strength in STRENGTHS:
                result = apply(anchor, shift, strength)
                delta = (np.abs(result - truth) - np.abs(anchor - truth)).mean(1)
                by_fold = np.stack([delta[group].mean(0) for group in groups])
                for endpoint in range(2):
                    stress = {k: float(delta[v[:, endpoint], endpoint].mean()) for k, v in masks.items()}
                    pooled = float(delta[:, endpoint].mean())
                    wins = int((by_fold[:, endpoint] < 0.).sum())
                    eligible = wins >= 4 and pooled < 0. and max(stress.values()) < 0.
                    trials[endpoint].append({'model': name, 'arm': arm, 'strength': strength, 'eligible': eligible,
                                             'change': pooled, 'fold_changes': by_fold[:, endpoint].tolist(),
                                             'wins': wins, 'tail_changes': stress})
    chosen = [min((row for row in options if row['eligible']), key=lambda row: row['change']) for options in trials]
    return chosen, trials, {name: value.sum(0).tolist() for name, value in masks.items()}


def stress_score(data, anchor, result):
    target = data.targets[data.val, None]
    report = {}
    for name, mask in tail_masks(data, data.train, data.val).items():
        report[name] = []
        for j in range(2):
            subset = mask[:, j]
            report[name].append({'objects': int(subset.sum()),
                                 'anchor_mae': float(np.abs(anchor[subset, :, j] - target[subset, :, j]).mean()),
                                 'candidate_mae': float(np.abs(result[subset, :, j] - target[subset, :, j]).mean())})
    return report


def run(stage, output):
    torch.set_num_threads(2)
    data = Development.load(features.common.PREPARED)
    bank, bank_hashes = features.inputs(data)
    anchor, slots, energy = incumbent.updated_reference(data)
    reference = anchor[np.arange(len(slots))[:, None], slots].copy()
    reference[..., 1] = energy
    train_depth, depth_evidence = features.read_features(data, 'train', data.train, slots)
    train = gather(bank, data.train, slots, train_depth)
    folds = data.folds(features.common.SEED)
    metadata = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': bank_hashes,
                'baseline_sha256': sha256(incumbent.ANCHOR), 'train_depth_sha256': depth_evidence['archive_sha256'],
                'fold_held_ids': [query.tolist() for _, query in folds], 'seed': features.common.SEED,
                'images_per_prediction': 1, 'test_evaluations': 0,
                'protocol': 'Object-disjoint paired-view transfer. Select separately by pooled MAE, four or more '
                            'improved training folds, and a reduction in every predefined tail subset.'}
    plan, lock, archive = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(plan, metadata)
        models = {}
        for n, (fit, query) in enumerate(folds, 1):
            fi, qi = [np.searchsorted(data.train, rows) for rows in (fit, query)]
            block = forecast(data, fit, query, [value[fi] for value in train], [value[qi] for value in train])
            for name, values in block.items():
                models.setdefault(name, np.full((*reference.shape, 4), np.nan))[qi] = values
            print(f'Transport fold {n}/{len(folds)}.', flush=True)
        if not all(np.isfinite(values).all() for values in models.values()):
            raise ValueError('Missing held view estimates in the training ledger.')
        chosen, trials, counts = gate(data, reference, models, folds)
        np.savez_compressed(archive, ids=data.train, slots=slots, **models)
        atomic_json(lock, {'plan_sha256': sha256(plan), 'oof_sha256': sha256(archive), 'choices': chosen,
                           'tail_counts': counts, 'trials': trials, 'development_evaluations': 0})
        print(f'Training lock {chosen}', flush=True)
        return

    signed = read_json(lock)
    if read_json(plan) != metadata or signed['plan_sha256'] != sha256(plan) or signed['oof_sha256'] != sha256(archive):
        raise ValueError('The original training-only decision or inputs changed.')
    with np.load(archive, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['ids'], data.train)
        np.testing.assert_array_equal(stored['slots'], slots)
        replay, _, _ = gate(data, reference, {name: stored[name] for name in stored.files if '/' in name}, folds)
    if replay != signed['choices']:
        raise ValueError('The original training choices did not replay.')
    if not any(row['strength'] for row in replay):
        atomic_json(output / 'results.json', {'training_lock_sha256': sha256(lock), 'choices': replay,
                    'development_evaluations': 0, 'test_evaluations': 0})
        print('No grouped training candidate passed. Development scoring skipped.', flush=True)
        return
    slots_dev = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    dev_depth, _ = features.read_features(data, 'dev', data.val, slots_dev)
    dev = gather(bank, data.val, slots_dev, dev_depth)
    base = open_ledger(incumbent.ANCHOR, data)
    result = base.copy()
    models = forecast(data, data.train, data.val, train, dev, {x['model'] for x in replay if x['strength']})
    for j, row in enumerate(replay):
        if row['strength']:
            shift = proposals(base, models[row['model']])[row['arm']][..., j]
            result[..., j] = apply(base[..., j], shift, row['strength'])
    path = output / 'locked-predictions.csv'
    save_predictions(path, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(path, data), result)
    report = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, result, data.val),
              'paired': paired(data, base, result), 'tail': stress_score(data, base, result),
              'ledger_sha256': sha256(path), 'training_lock_sha256': sha256(lock), 'choices': replay,
              'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(output / 'results.json', report)
    print(f'Development composite {report["candidate"]["selection_score"]:.8%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    opts = parser.parse_args()
    run(opts.stage, opts.output)
