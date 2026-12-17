"""Estimate size transport after subtracting geometric noise measured across training views."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

from . import metafood3d_v2_target_volume as residual
from . import metafood3d_v2_target_volume_view as pose
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-target-volume-transport-v1')
SCALES = ('common-physical', 'within-class-fitted', 'corrected-for-view-noise')
STRENGTHS = (.125, .25, .5, .75)
READOUTS = ('median-shift', 'replace', 'extrapolate')


def from_frame(data, ids, slots):
    with np.load(residual.visual_input.FOREGROUND, allow_pickle=False) as arrays:
        if arrays['fingerprint'].item() != data.fingerprint:
            raise ValueError('Foreground scale requires the identical prepared RGB dataset.')
        values = arrays['features'][ids[:, None], slots]
    return 1.5 * values[..., 0]


def sensors(bank, with_fill, replacement=None):
    apparent = np.concatenate((bank['frame'][..., None], np.where(bank['valid'][..., :3], bank['depth'][..., :3], np.nan)), -1)
    if replacement is None:
        replacement = np.nanmedian(apparent, axis=(0, 1))
    metrics = np.where(np.isfinite(apparent), apparent, replacement)
    if with_fill:
        metrics = metrics + .5 * bank['shape'][..., 0:1]
    return metrics, replacement


def scale_slopes(x, truth, category, source):
    centered_x, centered_y = x.mean(1), np.log1p(truth)
    for lab in np.unique(category):
        active = category == lab
        centered_x[active] -= centered_x[active].mean(0)
        centered_y[active] -= centered_y[active].mean()
    within_angles = (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
    common = np.full(x.shape[-1], 1. / x.shape[-1])
    if source == 'common-physical':
        return common, 0.
    scatter = centered_x.T @ centered_x / len(centered_x)
    correction = within_angles.T @ within_angles / len(within_angles) / (x.shape[1] - 1)
    gram = scatter - correction if source == 'corrected-for-view-noise' else scatter
    vals, basis = np.linalg.eigh(gram)
    gram = (basis * vals.clip(.0001)) @ basis.T + .13 * np.eye(len(common))
    lhs = np.linalg.cholesky(gram)
    rhs = centered_x.T @ centered_y / len(centered_y) + .13 * common
    target = np.linalg.solve(lhs, rhs)
    weight = nnls(lhs.T, target)[0]
    return weight, float(np.trace(correction) / np.trace(scatter))


def median(values, weights, q):
    order = np.argsort(values, axis=1)
    cumulative = np.take_along_axis(weights, order, -1).cumsum(-1)
    slot = (cumulative < q).sum(-1).clip(0, order.shape[-1] - 1)
    return values[np.arange(len(values)), order[np.arange(len(order)), slot]]


def infer(bank, query, truth, label):
    base = np.log1p(query['guarded'][..., 0]).ravel()
    visual, _ = pose.nearby_pose(bank, query, {}, 18.)
    outcomes, facts = {}, {}
    for fill, source in product((False, True), SCALES):
        a, mids = sensors(bank, fill)
        b, _ = sensors(query, fill, mids)
        slope, noise = scale_slopes(a, truth, label, source)
        facts[f'{fill}/{source}'] = {'slope': slope.tolist(), 'view_noise_fraction': noise}
        scale_size = a @ slope
        query_scale = (b @ slope).ravel()
        words = np.broadcast_to(np.log1p(truth).astype(np.float64), visual.shape)
        for close in (0., .45):
            shift = query_scale[:, None] - scale_size.mean(1)[None]
            # Prefer same-looking specimens, with a mild penalty for implausibly far geometric extrapolation.
            score = 18. * visual - close * np.abs(shift)
            candidates = np.argpartition(score, -55, axis=-1)[:, -55:]
            scores = np.take_along_axis(score, candidates, -1)
            weights = np.exp(scores - scores.max(-1, keepdims=True))
            weights /= weights.sum(-1, keepdims=True)
            reference = np.take_along_axis(words, candidates, -1)
            evidence = median(reference + np.take_along_axis(shift, candidates, -1).clip(-1.35, 1.35), weights, .5)
            prediction = {'median-shift': evidence - median(reference, weights, .5), 'replace': evidence - base,
                          'extrapolate': (evidence - np.maximum(base, median(reference, weights, .8))).clip(0.)}
            for kind, values in prediction.items():
                outcomes[f'{fill}/{source}/{close:g}/{kind}'] = values.clip(-.50, .50).reshape(query['guarded'].shape[:2])
    return outcomes, facts


def train(data, bank):
    from .metafood3d_v2_selective_rgb import bins, quantify
    anchor = bank['guarded'][..., 0]
    known = data.train
    y = data.targets[known, 0].astype(np.float64)
    masks = {k: np.zeros(len(known), bool) for k in bins(data, known, known, 0)}
    records, groups, generated = {}, [], {}
    for n, (fit, held) in enumerate(data.folds(7), 1):
        f, h = (np.searchsorted(known, i) for i in (fit, held))
        val, facts = infer(residual.subset(bank, f), residual.subset(bank, h), y[f], data.classes[fit])
        for name, values in val.items():
            generated.setdefault(name, np.full(anchor.shape, np.nan))[h] = values
        for name, mask in bins(data, fit, held, 0).items():
            masks[name][h] = mask
        records[str(n)] = facts
        groups.append(h)
        print(f'Transport with calibrated view noise fold {n}/5.', flush=True)
    choices = []
    for method, d in generated.items():
        if not np.isfinite(d).all():
            raise ValueError('Missing geometry extrapolation prediction.')
        for weight in STRENGTHS:
            val = residual.update(anchor, d, 'ratio', weight)
            scores = quantify(val, anchor, y[:, None], masks)
            delta = np.abs(val - y[:, None]) - np.abs(anchor - y[:, None])
            folds = [float(delta[h].mean()) for h in groups]
            passes = (sum(v < 0. for v in folds) >= 4 and scores['overall'] < 0. and
                      max(scores[name] for name in (*masks, 'mape_pp')) <= 0.)
            choices.append({'name': method, 'mix': weight, 'passes': passes, 'folds': folds, **scores})
    return sorted(choices, key=lambda x: x['overall']), records


def run(stage):
    from .metafood3d_v2_selective_rgb import bins, open_ledger, paired, quantify
    data = residual.Development.load(residual.PREPARED)
    reference_lock = residual.OUTPUT / 'training-lock.json'
    signed = read_json(reference_lock)
    archive = residual.OUTPUT / 'training-oof.npz'
    if (signed['dataset'] != data.fingerprint or signed['source_sha256'] != sha256(residual.__file__)
            or signed['oof_sha256'] != sha256(archive)):
        raise ValueError('The training cache for protected RGB volume changed.')
    anchors, _, _, _, _, slots, provenance = residual.guard.load(data)
    rgb, _, vision_sha = residual.visual_input.rgb_inputs(data)
    with np.load(archive, allow_pickle=False) as values:
        np.testing.assert_array_equal(values['ids'], data.train)
        np.testing.assert_array_equal(values['slots'], slots)
        before = values['protected']
    train_bank, registered = residual.panel(data, data.train, slots, 'train', anchors, before, rgb)
    train_bank['frame'] = from_frame(data, data.train, slots)
    source = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'parent_lock_sha256': sha256(reference_lock),
              'foreground_sha256': sha256(residual.visual_input.FOREGROUND), 'embeddings_sha256': vision_sha, 'signed_rgb': registered}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    if stage == 'train':
        cases, coeff = train(data, train_bank)
        options = {'protected': next((r for r in cases if r['passes']), None), 'best-oof': cases[0],
                   **{arm: next(r for r in cases if arm in r['name']) for arm in SCALES}}
        atomic_json(lock, {**source, 'rules': options, 'cases': cases, 'fold_slopes': coeff, 'historical_test_evaluations': 0})
        print(options, flush=True)
        return
    registered = read_json(lock)
    if any(registered[k] != v for k, v in source.items()):
        raise ValueError('Evaluation does not match the frozen transport protocol.')
    p6 = open_ledger(residual.guard.rgb.frozen.REFERENCE, data)
    baseline_path = residual.guard.tail.OUTPUT / 'locked-predictions.csv'
    if sha256(baseline_path) != provenance['previous_development_ledger_sha256']:
        raise ValueError('Development incumbent changed.')
    base = open_ledger(baseline_path, data)
    observed_slots = np.broadcast_to(np.arange(residual.VIEWS), base.shape[:2])
    query_bank, dev = residual.panel(data, data.val, observed_slots, 'dev', p6, base, rgb)
    query_bank['frame'] = from_frame(data, data.val, observed_slots)
    predictions, metrics = infer(train_bank, query_bank, data.targets[data.train, 0].astype(np.float64), data.classes[data.train])
    result = {}
    expected = data.targets[data.val, 0:1].astype(np.float64)
    groups = bins(data, data.train, data.val, 0)
    for key, rule in registered['rules'].items():
        if not rule:
            continue
        estimate = base.copy()
        estimate[..., 0] = residual.update(base[..., 0], predictions[rule['name']], 'ratio', rule['mix'])
        path = OUTPUT / f'{key}-predictions.csv'
        residual.save_predictions(path, data, estimate, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), estimate)
        result[key] = {'rule': rule, 'pair': paired(data, base, estimate), 'development': residual.metrics(data, estimate, data.val),
                       'groups': quantify(estimate[..., 0], base[..., 0], expected, groups), 'ledger_sha256': sha256(path)}
        print(key, result[key], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock), 'results': result,
                'full_training_slopes': metrics, 'development_sources': dev, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    with threadpool_limits(limits=3):
        run(p.parse_args().stage)
