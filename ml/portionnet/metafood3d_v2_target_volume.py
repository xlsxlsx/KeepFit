"""Test silhouette thickness and conditional residual transport on one RGB."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingRegressor

from . import metafood3d_v2_camera_triage as cues
from . import metafood3d_v2_selective_heat_guard as guard
from . import metafood3d_v2_seed7_moge_capacity as visual_input
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-target-volume-v1')
LOCAL = tuple(product((.15, .5, 1.), (0., 3., 9.), ('metric', 'thickness')))
TREE = tuple(product(('metric', 'thickness'), (7, 15), ('raw', 'ratio')))
MIX = (.25, .5, 1.)


def mask_moments(raw):
    foreground = (raw.max(-1) > 2).reshape(112, 2, 112, 2).max((1, 3))
    features = []
    for mask in (foreground, ndimage.binary_fill_holes(foreground)):
        area = max(1, int(mask.sum()))
        distance = ndimage.distance_transform_edt(mask)[mask]
        if not len(distance):
            features.extend([0.] * 9)
            continue
        radius = np.sqrt(area)
        dist = distance / radius
        accum = np.array([np.mean(dist), np.mean(dist ** 2), *np.quantile(dist, (.1, .5, .9, .98))])
        fractions = [(dist >= r).mean() for r in (.03, .08, .15)]
        features.extend([*np.log(accum.clip(1.e-4)), *fractions])
    return features


def morphology(data, objects, slots, split):
    frame = data.view_indices[objects[:, None], slots]
    path = OUTPUT / f'{split}-silhouette.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as seen:
            if seen['source'].item() != sha256(__file__) or seen['dataset'].item() != data.fingerprint:
                raise ValueError('Cached silhouette measurements belong to a different experiment.')
            np.testing.assert_array_equal(seen['frames'], frame)
            return seen['features'], sha256(path)
    cache = data.rgb_cache()
    table = np.asarray([mask_moments(cache[i]) for i in frame.ravel()], np.float32).reshape(*frame.shape, 18)
    np.savez_compressed(path, frames=frame, features=table, source=sha256(__file__), dataset=data.fingerprint)
    return table, sha256(path)


def panel(data, objects, slots, split, baseline, views, visual):
    source, proof = cues.stable_inputs(data, split)
    shape, shape_proof = morphology(data, objects, slots, split)
    np.testing.assert_allclose(source['volume'], baseline[..., 0], atol=2.e-5, rtol=0.)
    bank = {'depth': source['cues'], 'valid': source['valid'], 'shape': shape, 'base': baseline,
            'guarded': views, 'semantic': [head[objects[:, None], slots] for head in (visual[0], visual[2])]}
    return bank, {'depth': proof, 'silhouette_sha256': shape_proof}


def subset(bank, rows):
    return {k: [a[rows] for a in v] if k == 'semantic' else v[rows] for k, v in bank.items()}


def features(known, query, truth):
    y = np.log1p(truth)[:, None, None]
    depth = np.where(known['valid'], known['depth'], np.nan)
    shift = np.nanmedian(y - depth, axis=(0, 1))
    shift = np.nan_to_num(shift)

    def combine(source):
        log = np.log1p(source['guarded'])
        valid = source['valid']
        implied = np.where(valid, source['depth'] + shift, log[..., :1])
        difference = (implied - log[..., :1]).clip(-2.5, 2.5)
        shape = source['shape']
        robust_volume = np.median(implied, axis=-1)
        x = np.concatenate((log[..., :1], log[..., 1:] - log[..., :1], difference, valid.astype(float)), -1)
        # Integrate a visible silhouette thickness proxy after calibrating the per-image metric footprint.
        # Shape descriptors are dimensionless, and one multiplier is in approximate log-volume units.
        pseudo = robust_volume + 0.5 * shape[..., 0]
        enlarged = np.concatenate((x, shape, (pseudo - log[..., 0])[..., None]), -1)
        return {'metric': x, 'thickness': enlarged}

    return combine(known), combine(query)


def local_pack(known, query, y, fitted, query_features):
    scores = np.zeros((np.prod(query['guarded'].shape[:2]), *known['guarded'].shape[:2]), np.float32)
    for left, right, weight in zip(known['semantic'], query['semantic'], (.7, .3), strict=True):
        center = left.mean((0, 1))
        a = visual_input.unit(left.reshape(-1, left.shape[-1]) - center)
        b = visual_input.unit(right.reshape(-1, right.shape[-1]) - center)
        scores += weight * (b @ a.T).reshape(scores.shape)
    train_volume = known['guarded'][..., 0]
    residual_ml = (y[:, None] - train_volume).clip(-600., 600.)
    residual_log = (np.log1p(y[:, None]) - np.log1p(train_volume)).clip(-1., 1.)
    raw = {}
    for name, f in fitted.items():
        shape = f.shape
        flat = f.reshape(-1, shape[-1])
        lo, mid, hi = np.quantile(flat, (.05, .5, .95), axis=0)
        width = ((hi - lo) / 3.2897).clip(.04)
        anchors = ((flat - mid) / width).clip(-4., 4.)
        held = ((query_features[name].reshape(-1, width.size) - mid) / width).clip(-4., 4.)
        physical = np.maximum(np.square(held).mean(-1, keepdims=True) + np.square(anchors).mean(-1)
                              - 2 * held @ anchors.T / width.size, 0.)
        source_scale, target_scale = f[..., 0], query_features[name][..., 0].ravel()
        proximity = np.abs(target_scale[:, None, None] - source_scale[None])
        raw[name] = ((physical.reshape(scores.shape) + .65 * proximity).astype(np.float32))
    predictions = {}
    for compact, semantic, kind in LOCAL:
        cost = semantic * (1. - scores) + compact * raw[kind]
        selected = cost.argmin(2)
        best_cost = np.take_along_axis(cost, selected[..., None], -1)[..., 0]
        sample_idx = np.argsort(best_cost, axis=1)[:, :min(36, len(known['guarded']))]
        distance = np.take_along_axis(best_cost, sample_idx, -1)
        slot = np.take_along_axis(selected, sample_idx, -1)
        weight = np.exp(-2. * (distance - distance[:, :1]))
        weight /= weight.sum(-1, keepdims=True)
        for label, residual in [('raw', residual_ml), ('ratio', residual_log)]:
            values = residual[sample_idx, slot]
            order = np.argsort(values, axis=-1, kind='stable')
            masses = np.take_along_axis(weight, order, -1).cumsum(-1)
            p = (masses < .5).sum(-1).clip(0, order.shape[-1] - 1)
            corrections = values[np.arange(len(order)), order[np.arange(len(order)), p]]
            shift = corrections.reshape(query['guarded'].shape[:2])
            predictions[f'local/{kind}/{compact:g}/{semantic:g}/{label}'] = (shift, label)
    return predictions


def infer(known, query, truth):
    x, z = features(known, query, truth)
    p = local_pack(known, query, truth, x, z)
    base = known['guarded'][..., 0]
    residual_raw = truth[:, None] - base
    residual_log = np.log1p(truth[:, None]) - np.log1p(base)
    for kind, leaves, endpoint in TREE:
        train, held = (source[kind].reshape(-1, source[kind].shape[-1]) for source in (x, z))
        residual = residual_raw if endpoint == 'raw' else residual_log
        model = HistGradientBoostingRegressor(loss='absolute_error', max_leaf_nodes=leaves, min_samples_leaf=28,
                    max_iter=100, learning_rate=.055, l2_regularization=.5, early_stopping=False, random_state=7)
        model.fit(train, residual.ravel())
        p[f'tree/{kind}/{leaves}/{endpoint}'] = (model.predict(held).reshape(query['guarded'].shape[:2]), endpoint)
    return p


def update(base, shift, style, strength):
    if style == 'raw':
        return (base + strength * shift).clip(0.)
    return np.expm1((np.log1p(base) + strength * shift).clip(0., 9.3))


def estimate_oof(data, train, rgb, earlier, tail, parents):
    from .metafood3d_v2_selective_rgb import bins, quantify
    truth = data.targets[data.train].astype(np.float64)
    base, outcomes, folds = np.full_like(parents, np.nan), {}, []
    masks = {name: np.zeros(len(data.train), bool) for name in bins(data, data.train, data.train, 0)}
    for number, (fit, held) in enumerate(data.folds(7), 1):
        f, h = (np.searchsorted(data.train, i) for i in (fit, held))
        before, _ = guard.parent_predictions(parents[f], rgb[f], truth[f], parents[h], rgb[h], earlier, tail, (0, 1))
        base[h] = before
        folds.append((f, h))
        for name, mask in bins(data, fit, held, 0).items():
            masks[name][h] = mask
    train['guarded'] = base
    for number, (f, h) in enumerate(folds, 1):
        for key, (value, style) in infer(subset(train, f), subset(train, h), truth[f, 0]).items():
            outcomes.setdefault(key, (np.full(base.shape[:2], np.nan), style))[0][h] = value
        print(f'Pure RGB volume fold {number}/5.', flush=True)
    candidates = []
    keep = base[..., 0]
    y = truth[:, :1]
    for key, (change, style) in outcomes.items():
        if not np.isfinite(change).all():
            raise ValueError('Missing fitted volume prediction in the signed training arm.')
        for strength in MIX:
            guess = update(keep, change, style, strength)
            diff = np.abs(guess - y) - np.abs(keep - y)
            fold_scores = [float(diff[h].mean()) for _, h in folds]
            scores = quantify(guess, keep, y, masks)
            eligible = (sum(a < 0 for a in fold_scores) >= 4 and scores['overall'] < 0 and
                        max(scores[k] for k in (*masks, 'mape_pp')) <= 0.)
            candidates.append({'arm': key, 'style': style, 'strength': strength, 'passed': eligible,
                               'fold_changes_ml': fold_scores, **scores})
    candidates.sort(key=lambda r: r['overall'])
    return base, outcomes, candidates


def run(stage):
    from .metafood3d_v2_selective_rgb import development_sources, open_ledger, paired, quantify, bins
    torch.set_num_threads(3)
    data = Development.load(PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    phase6, rgb, rgb_states, earlier, latest, slots, signature = guard.load(data)
    visual, _, vision_sha = visual_input.rgb_inputs(data)
    train, sources = panel(data, data.train, slots, 'train', phase6, phase6, visual)
    base, outcomes, records = estimate_oof(data, train, rgb, earlier, latest, phase6)
    lock = OUTPUT / 'training-lock.json'
    oof = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        choices = {'lowest-fold-absolute': records[0],
                   'guarded': next((r for r in records if r['passed']), None),
                   'thickness-lowest-fold-absolute': next(r for r in records if '/thickness/' in r['arm']),
                   'tree-lowest-fold-absolute': next(r for r in records if r['arm'].startswith('tree'))}
        np.savez_compressed(oof, ids=data.train, slots=slots, protected=base, **{key: item[0] for key, item in outcomes.items()})
        atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'prior': signature, 'sources': sources,
                          'visual_sha256': vision_sha, 'choices': choices, 'trials': records,
                          'oof_sha256': sha256(oof), 'historical_test_evaluations': 0})
        print(choices, flush=True)
        return
    audit = read_json(lock)
    if (audit['dataset'] != data.fingerprint or audit['source_sha256'] != sha256(__file__) or audit['prior'] != signature
            or audit['sources'] != sources or audit['visual_sha256'] != vision_sha or audit['oof_sha256'] != sha256(oof)):
        raise ValueError('The held development study needs the frozen grouped training rules.')
    p6 = open_ledger(guard.rgb.frozen.REFERENCE, data)
    ledger = guard.tail.OUTPUT / 'locked-predictions.csv'
    if sha256(ledger) != signature['previous_development_ledger_sha256']:
        raise ValueError('The protected single image benchmark ledger changed.')
    protected = open_ledger(ledger, data)
    raw_slots = np.broadcast_to(np.arange(VIEWS), protected.shape[:2])
    query, dev_sources = panel(data, data.val, raw_slots, 'dev', p6, protected, visual)
    prediction = infer(train, query, data.targets[data.train, 0].astype(np.float64))
    truth = data.targets[data.val, 0:1].astype(np.float64)
    groups = bins(data, data.train, data.val, 0)
    result = {}
    for name, recipe in audit['choices'].items():
        if recipe is None:
            continue
        shift, label = prediction[recipe['arm']]
        revised = protected.copy()
        revised[..., 0] = update(protected[..., 0], shift, label, recipe['strength'])
        output = OUTPUT / f'{name}-predictions.csv'
        save_predictions(output, data, revised, data.val)
        np.testing.assert_array_equal(open_ledger(output, data), revised)
        delta = np.abs(revised[..., 0] - truth).mean(1) - np.abs(protected[..., 0] - truth).mean(1)
        result[name] = {'recipe': recipe, 'development': metrics(data, revised, data.val),
                        'paired_vs_protected': paired(data, protected, revised),
                        'without_best_object_volume_delta': float(np.delete(delta, delta.argmin()).mean()),
                        'improved_objects': int((delta < 0).sum()),
                        'development_volume_strata': quantify(revised[..., 0], protected[..., 0], truth, groups),
                        'ledger_sha256': sha256(output)}
        print(name, result[name], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock),
                'development_sources': dev_sources, 'results': result, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
