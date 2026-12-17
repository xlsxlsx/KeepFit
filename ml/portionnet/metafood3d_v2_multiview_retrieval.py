"""Match food examples jointly across the acquired views before correcting the estimate."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import metafood3d_v2_multiview_silhouette as silhouette
from . import metafood3d_v2_seed7_depthpro_compare as bank_reader
from . import metafood3d_v2_paper_scale_transfer as phase6
from . import metafood3d_v2_phase11_multiview as multi
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-multiview-retrieval-v1')
PLANS = ((0, 10), (0, 6, 13), (0, 3, 8, 13))
MODES = ('appearance', 'appearance-and-size', 'appearance-and-depth')
NEIGHBORS = (12, 32, 64)
STRENGTHS = (.25, .50, 1.)
FIELDS = ('residual', 'log-residual')


def descriptors(base, bank, offsets):
    rgb, outline, geometry = bank
    pooled = np.stack([np.roll(base, -i, axis=1) for i in offsets], axis=2).mean(2)
    embeddings = [silhouette.pack(bank_reader.common.unit(x), offsets).mean(2) for x in rgb]
    nominal = np.log1p(pooled).astype(np.float32)
    shape = silhouette.pack(outline[..., [0, 1, 2, 3, 5]], offsets).mean(2)
    actual_depth = silhouette.pack(geometry[..., [10, 15, 16, 17, 18, 19, 20]], offsets).mean(2)
    return pooled, embeddings, nominal, np.concatenate((shape, actual_depth), axis=-1)


def subset(data, indices):
    start, embeddings, quantity, depth = data
    return start[indices], [x[indices] for x in embeddings], quantity[indices], depth[indices]


def square_distance(donors, queries):
    center = np.median(donors, axis=0)
    spread = np.std(donors, axis=0).clip(.06)
    a, b = ((x - center) / spread for x in (donors, queries))
    b = b.reshape(-1, a.shape[-1])
    return (np.square(a).mean(1) + np.square(b).mean(1, keepdims=True) - 2. * b @ a.T / a.shape[1]).clip(0.)


def pooled_distances(known, held, slots):
    _, fit_rgb, fit_amount, fit_depth = known
    _, val_rgb, val_amount, val_depth = held
    organ = np.arange(len(slots))[:, None]
    distance = None
    for train, query, share in zip(fit_rgb, val_rgb, (.5, .25, .25), strict=True):
        # A reference template can use all its views. A query uses only the selected offsets.
        template = train.mean(1)
        center = template.mean(0)
        a = bank_reader.common.unit(template - center)
        b = bank_reader.common.unit(query.reshape(-1, query.shape[-1]) - center)
        cost = share * (1. - b @ a.T)
        distance = cost if distance is None else distance + cost
    magnitude = square_distance(fit_amount[organ, slots].mean(1), val_amount)
    depth = square_distance(fit_depth[organ, slots].mean(1), val_depth)
    return dict(zip(MODES, (distance, distance + .30 * magnitude,
                            distance + .20 * magnitude + .25 * depth), strict=True))


def weighted_quantile(residual, weights):
    order = np.argsort(residual, axis=1)
    w = np.take_along_axis(weights, order, axis=1)
    idx = (w.cumsum(axis=1) < .5).sum(1, keepdims=True)
    return np.take_along_axis(residual, np.take_along_axis(order, idx, axis=1), axis=1)[:, 0]


def estimators(known, held, truth, slots, requested=None):
    matched = known[0][np.arange(len(slots))[:, None], slots]
    target = truth[:, None, :]
    residuals = {'residual': np.median(target - matched, axis=1),
                 'log-residual': np.median(np.log1p(target) - np.log1p(matched), axis=1)}
    scales = truth.mean(0)
    for mode, distance in pooled_distances(known, held, slots).items():
        for k in NEIGHBORS:
            if requested and not any(x[:2] == (mode, k) for x in requested):
                continue
            near = np.argpartition(distance, k - 1, axis=-1)[:, :k]
            related = np.take_along_axis(distance, near, axis=1)
            gap = related - related.min(1, keepdims=True)
            weights = np.exp(-2. * gap / gap.max(1, keepdims=True).clip(.02))
            weights /= weights.sum(1, keepdims=True)
            for field, residual in residuals.items():
                key = mode, k, field
                if requested and key not in requested:
                    continue
                vote = np.column_stack([weighted_quantile(residual[near, j], weights) for j in range(2)])
                bound = .50 * scales if field == 'residual' else .40
                yield key, vote.clip(-bound, bound).reshape(held[0].shape)


def apply(start, increment, strength, field):
    if field == 'log-residual':
        return silhouette.corrected(start, increment, strength)
    return (start + strength * increment).clip(0.)


def qualify(data, known, slots, truth):
    folds = [[(np.searchsorted(data.train, fit), np.searchsorted(data.train, held))
              for fit, held in data.folds(seed)] for seed in silhouette.SEEDS]
    scales = truth.mean(0)
    start = known[0]
    prior = np.abs(start - truth[:, None]) / scales
    outcomes = {(*mode, strength): np.full((len(folds), *start.shape), np.nan)
                for mode, strength in product(product(MODES, NEIGHBORS, FIELDS), STRENGTHS)}
    for s, groups in enumerate(folds):
        for fit, held in groups:
            for key, estimate in estimators(subset(known, fit), subset(known, held), truth[fit], slots[fit]):
                for strength in STRENGTHS:
                    predicted = apply(start[held], estimate, strength, key[-1])
                    outcomes[(*key, strength)][s, held] = np.abs(predicted - truth[held, None]) / scales - prior[held]
    checks = []
    aligned = (np.arange(len(slots))[:, None], slots)
    for key, delta in outcomes.items():
        if not np.isfinite(delta).all():
            raise ValueError('Missing out-of-fold estimates.')
        signed = delta[:, aligned[0], aligned[1]]
        all_angle = delta.mean((1, 2)) * 100.
        signed_delta = signed.mean((1, 2)) * 100.
        by_fold = np.asarray([[signed[s, group].mean((0, 1)) for _, group in fs]
                              for s, fs in enumerate(folds)]) * 100.
        worst = np.maximum(all_angle.max(0), signed_delta.max(0))
        allowed = tuple(j for j in range(2) if worst[j] < 0 and np.all((by_fold[..., j] < 0).sum(1) >= 4))
        checks.append({'key': list(key), 'signed_pp': signed_delta.tolist(), 'all_angle_pp': all_angle.tolist(),
                       'paired_fold_pp': by_fold.tolist(), 'eligible_endpoints': allowed, 'worst_pp': worst.tolist()})
    chosen = [min((x for x in checks if j in x['eligible_endpoints']), key=lambda row: row['worst_pp'][j], default=None)
              for j in range(2)]
    return chosen, checks


def run(stage):
    data = Development.load(PREPARED)
    multi.verify_order(data)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    bank, feature_hashes = bank_reader.inputs(data)
    base, slots, archive = multi.train_reference(data)
    precise, signed = phase6.base_oof(data)
    np.testing.assert_array_equal(signed, slots)
    base[np.arange(len(slots))[:, None], slots, 0] = precise
    training = tuple([x[data.train] for x in v] if isinstance(v, list) else v[data.train] for v in bank)
    truth = data.targets[data.train].astype(np.float64)
    proof = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'input_archive_sha256': archive,
             'phase6_ledger_sha256': sha256(phase6.REFERENCE), **feature_hashes, 'historical_test_evaluations': 0}
    path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if path.exists():
            raise FileExistsError(path)
        choices, results = {}, {}
        for plan in PLANS:
            key = '-'.join(map(str, plan))
            choices[key], results[key] = qualify(data, descriptors(base, training, plan), slots, truth)
            print(key, [r and r['key'] for r in choices[key]], flush=True)
        atomic_json(path, {**proof, 'choices': choices, 'fold_trials': results, 'development_evaluations': 0})
        return
    spec = read_json(path)
    if any(spec[k] != v for k, v in proof.items()):
        raise ValueError('The locked inputs changed.')
    before = open_ledger(phase6.REFERENCE, data)
    development = tuple([x[data.val] for x in v] if isinstance(v, list) else v[data.val] for v in bank)
    scores = {}
    for plan in PLANS:
        key = '-'.join(map(str, plan))
        choices = spec['choices'][key]
        known, held = descriptors(base, training, plan), descriptors(before, development, plan)
        requested = {tuple(row['key'][:-1]) for row in choices if row}
        available = dict(estimators(known, held, truth, slots, requested)) if requested else {}
        start = held[0]
        prediction = start.copy()
        for j, row in enumerate(choices):
            if row:
                method, k, field, strength = row['key']
                prediction[..., j] = apply(start[..., j], available[(method, k, field)][..., j], strength, field)
        ledger = OUTPUT / f'{key}-predictions.csv'
        save_predictions(ledger, data, prediction, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), prediction)
        scores[key] = {'average': metrics(data, start, data.val), 'retrieval': metrics(data, prediction, data.val),
                       'paired_against_average': paired(data, start, prediction), 'ledger_sha256': sha256(ledger)}
        print(key, scores[key]['average']['selection_score'], scores[key]['retrieval']['selection_score'], flush=True)
    atomic_json(OUTPUT / 'results.json', {**proof, 'scores': scores, 'development_evaluations': 1,
                                         'training_lock_sha256': sha256(path)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
