"""Constrain inconsistent volume and energy estimates using a visual density interval."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_heat_guard as protected
from . import metafood3d_v2_seed7_irclip_compare as irclip
from . import metafood3d_v2_target_joint as joint
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-target-ratio-bounds-v1')
BANKS = ('dino', 'food', 'combined')
COUNTS = (8, 20, 40)
LIMITS = ((.15, .85), (.3, .7), (.45, .55))
SHARES = ((0., .25), (0., .50), (0., .75), (.25, 0.), (.50, 0.), (.25, .25), (.4, .4))
GATES = ('both', 'only-too-low-density', 'keep-high-energy')
RECIPES = tuple(product(BANKS, COUNTS, LIMITS, SHARES, GATES))


def similarities(blobs, known, wanted):
    total = np.zeros((*wanted.shape[:2], len(known)), np.float32)
    for fit, held, strength in zip(blobs, wanted.transpose(2, 0, 1, 3), (.5, .25, .25), strict=True):
        physical = fit[known].mean(1)
        center = physical.mean(0)
        key = irclip.matched.unit(physical - center)
        query = irclip.matched.unit(held - center)
        total += strength * (query @ key.T)
    return total


def features(data, banks, fit, query, slots):
    label_ratio = np.log1p(data.targets[fit].astype(np.float64))
    label_ratio = label_ratio[:, 1] - label_ratio[:, 0]
    panels = {name: similarities(x, fit, np.stack([part[query[:, None], slots] for part in x], axis=2))
              for name, x in banks.items()}
    panels['combined'] = (panels['dino'] + panels['food']) / 2.
    result = {}
    for name, similarity in panels.items():
        # Train rows link by specimen; each training object offers one ratio regardless of the number of photos.
        indices = np.argsort(-similarity, axis=-1, kind='stable')
        for count in COUNTS:
            nearest = indices[..., :count]
            logits = 10. * np.take_along_axis(similarity, nearest, axis=-1)
            values = label_ratio[nearest]
            w = np.exp(logits - logits.max(-1, keepdims=True))
            order = np.argsort(values, axis=-1, kind='stable')
            ranked = np.take_along_axis(values, order, axis=-1)
            cdf = np.take_along_axis(w, order, axis=-1).cumsum(-1) / w.sum(-1, keepdims=True)
            for q1, q2 in LIMITS:
                endpoints = [np.take_along_axis(ranked, (cdf >= q).argmax(-1)[..., None], axis=-1)[..., 0]
                             for q in (q1, q2)]
                result[name, count, (q1, q2)] = np.stack(endpoints, axis=-1)
    return result


def correction(parent, interval, share, gate, high):
    base = np.log1p(parent)
    current = base[..., 1] - base[..., 0]
    diff = (np.clip(current, interval[..., 0], interval[..., 1]) - current).clip(-.5, .5)
    if gate == 'only-too-low-density':
        diff = diff.clip(0.)
    if gate == 'keep-high-energy':
        diff = np.where((parent[..., 1] >= high) & (diff < 0), 0., diff)
    proposed = np.expm1(base + diff[..., None] * [-share[0], share[1]]).clip(0.)
    return np.where((diff[..., None] * np.asarray(share)) != 0., proposed, parent)


def train(data, bank, slots, old, folds, nested):
    y = data.targets[data.train].astype(np.float64)
    normalizer = y.mean(0)
    quality = np.zeros_like(old[..., 0])
    interval = {}
    masks = [{name: np.zeros(len(y), bool) for name in protected.rgb.bins(data, data.train, data.train, i)} for i in (0, 1)]
    for (a, b), ref in zip(folds, nested, strict=True):
        view = features(data, bank, data.train[a], data.train[b], slots[b])
        for key, out in view.items():
            interval.setdefault(key, np.full_like(old, np.nan))[b] = out
        quality[b] = np.quantile(ref[a, :, 1], .8)
        for i in (0, 1):
            for name, mask in protected.rgb.bins(data, data.train[a], data.train[b], i).items():
                masks[i][name][b] = mask
    if not all(np.isfinite(x).all() for x in interval.values()):
        raise ValueError('The visual distribution must be estimated without using the held specimen.')
    ranking = []
    baseline = np.abs(old - y[:, None])
    for source, count, support, share, gate in RECIPES:
        prediction = correction(old, interval[source, count, support], share, gate, quality)
        panel = [protected.rgb.quantify(prediction[..., j], old[..., j], y[:, j, None], masks[j]) for j in (0, 1)]
        diff = (np.abs(prediction - y[:, None]) - baseline) / normalizer
        by_fold = [float(100 * diff[b].mean()) for _, b in folds]
        delta = float(100 * diff.mean())
        allowed = (sum(r < 0. for r in by_fold) >= 4 and delta < 0. and
                   all(all(row[key] <= 0. for key in ('overall', 'largest', 'smallest', 'within_class_range', 'above_class_max', 'mape_pp'))
                       for row in panel))
        ranking.append({'source': source, 'count': count, 'quantiles': support, 'shares': share, 'gate': gate,
                        'composite_delta_pp': delta, 'fold_delta_pp': by_fold, 'eligible': allowed, 'endpoints': panel})
    ranking.sort(key=lambda x: x['composite_delta_pp'])
    pick = {'protected': next((x for x in ranking if x['eligible']), None), 'best-oof': ranking[0],
            'joint-share': next(x for x in ranking if min(x['shares']) > 0.)}
    return pick, ranking


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    base, slots, source, _, prior, veto, audit = joint.sources(data)
    y = data.targets[data.train].astype(np.float64)
    folds, prior_oof, nested = joint.nested_bases(data, base, source, y, prior, veto)
    generic, _, dino_proof = irclip.matched.rgb_inputs(data)
    food, signed = irclip.verify_features(data, irclip.IR_FEATURES, 1024)
    bank = {'dino': generic, 'food': food}
    pick, ranking = train(data, bank, slots, prior_oof, folds, nested)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': audit,
                'dino_sha256': dino_proof, 'food_embedding_sha256': signed['sha256'], 'picked': pick,
                'candidate_trials': ranking, 'uses_one_image': True, 'historical_test_evaluations': 0})
    parent = protected.rgb.open_ledger(protected.tail.OUTPUT / 'locked-predictions.csv', data)
    panel = features(data, bank, data.train, data.val, np.broadcast_to(np.arange(VIEWS), parent.shape[:2]))
    target = data.targets[data.val].astype(np.float64)
    results = {}
    for name, selection in pick.items():
        forecast = parent.copy() if not selection else correction(parent, panel[selection['source'], selection['count'], tuple(selection['quantiles'])],
                      selection['shares'], selection['gate'], np.quantile(prior_oof[..., 1], .8))
        path = OUTPUT / f'{name}-predictions.csv'
        save_predictions(path, data, forecast, data.val)
        np.testing.assert_array_equal(protected.rgb.open_ledger(path, data), forecast)
        results[name] = {'development': metrics(data, forecast, data.val), 'ledger_sha256': sha256(path),
                         'delta': protected.rgb.paired(data, parent, forecast), 'groups': [protected.rgb.quantify(forecast[..., j], parent[..., j],
                             target[:, j, None], protected.rgb.bins(data, data.train, data.val, j)) for j in (0, 1)]}
        print(name, results[name]['development'], flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'lock_sha256': sha256(lock), 'trials': len(ranking),
                            'base': metrics(data, parent, data.val), 'results': results, 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
