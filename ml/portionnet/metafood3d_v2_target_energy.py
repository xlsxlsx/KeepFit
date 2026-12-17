"""Test geometry-aware example transport for single-RGB energy estimation."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_heat_guard as frozen
from . import metafood3d_v2_seed7_irclip_compare as irclip
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-target-energy-v1')
SETS = ('visual', 'visual-and-amount', 'class-and-amount')
SEMANTICS = ('dino', 'recipe', 'blend')
TRANSPORT = ('nominal-density', 'effective-density', 'half-compensated-density', 'observed-energy-residual')
SEEDS = (7, 13, 2023)
CANDIDATES = tuple(product(SEMANTICS, SETS, TRANSPORT))
STRENGTHS = (.125, .25, .50, .75, 1.)


def similarity(rgb, fit, held, slots):
    all_fit, all_held = common.visual_kernel(rgb, fit, held)
    projection = (np.arange(len(held))[:, None] * VIEWS + slots).ravel()
    return all_fit.astype(np.float64), all_held[projection].astype(np.float64)


def median(weights, values):
    order = np.argsort(values, kind='stable')
    score = np.cumsum(weights[:, order], axis=-1)
    mass = score[:, -1] * .5
    selected = (score < mass[:, None]).sum(-1).clip(0, len(order) - 1)
    return values[order[selected]]


def aligned_reference(train, donors, y, held, sources, earlier, latest):
    p, _ = frozen.parent_predictions(train, donors, y, held, sources, earlier, latest, (0, 1))
    return p


def ground(data, features, fit, held, slots, fit_anchor, prediction):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Each density donor must be a disjoint original training specimen.')
    history = data.targets[fit].astype(np.float64)
    source_volume, observed_energy = np.log1p(history).T
    parent = np.log1p(fit_anchor).mean(1)
    raw_volume, raw_energy = parent.T
    query = np.log1p(prediction.reshape(-1, 2))
    estimated_amount = np.abs(query[:, :1] - raw_volume[None])
    labels, group, counts = np.unique(data.classes[fit], return_inverse=True, return_counts=True)
    onehot = np.eye(len(labels))[group]
    outputs, trusted = {}, {}
    left, right = zip(*(similarity(bank, fit, held, slots) for bank in features), strict=True)
    options = {'dino': (left[0], right[0]), 'recipe': (left[1], right[1]),
               'blend': ((left[0] + left[1]) / 2., (right[0] + right[1]) / 2.)}
    for basis, (gram, candidate) in options.items():
        coefficients = np.linalg.solve(gram + .14 * np.eye(len(gram)), onehot)
        class_score = candidate @ coefficients
        c = class_score.argmax(-1)
        trusted[basis] = labels[c].reshape(prediction.shape[:2])
        for family in SETS:
            strength = (candidate - candidate.max(-1, keepdims=True)) * 6.5
            if family != 'visual':
                strength -= .8 * estimated_amount.clip(0., 3.)
            if family == 'class-and-amount':
                strength += 9. * class_score[:, group] - .50 * np.log(counts[group])[None]
            weights = np.exp(strength - strength.max(-1, keepdims=True))
            for method in TRANSPORT:
                if method == 'observed-energy-residual':
                    calibration = median(weights, (observed_energy - raw_energy).clip(-1.25, 1.25))
                    amount = query[:, 1] + calibration
                else:
                    c = {'nominal-density': 0., 'half-compensated-density': .5, 'effective-density': 1.}[method]
                    calibration = median(weights, observed_energy - ((1. - c) * source_volume + c * raw_volume))
                    amount = query[:, 0] + calibration
                outputs[basis, family, method] = np.expm1(amount.clip(0., 8.5)).reshape(prediction.shape[:2])
    return outputs, trusted


def modify(base, candidate, power, region, direction, cutoff):
    if not power:
        return base.copy()
    residual = (np.log1p(candidate) - np.log1p(base)).clip(-.6, .6)
    if direction == 'raise':
        residual = residual.clip(0.)
    if direction == 'lower':
        residual = residual.clip(max=0.)
    if region == 'upper':
        residual = np.where(base >= cutoff, residual, 0.)
    return np.where(residual != 0., np.expm1((np.log1p(base) + power * residual).clip(0., 8.5)), base)


def rows(data, features, phase6, heads, earlier, latest, slots, seed):
    truth = data.targets[data.train].astype(np.float64)
    parent = np.full_like(phase6, np.nan)
    by_forecast = {case: np.full(phase6.shape[:2], np.nan) for case in CANDIDATES}
    labels = {name: np.full(phase6.shape[:2], -1, dtype=int) for name in SEMANTICS}
    groups = []
    masks = {key: np.zeros(len(truth), bool) for key in frozen.rgb.bins(data, data.train, data.train, 1)}
    limits = np.full((len(truth), 1), np.nan)
    for fit, held in data.folds(seed):
        f, h = (np.searchsorted(data.train, x) for x in (fit, held))
        groups.append(h)
        parent[h] = aligned_reference(phase6[f], heads[f], truth[f], phase6[h], heads[h], earlier, latest)
        # Amount compensation transfers the precomputed Phase 6 single-image tuning error of the training donor.
        found, recognizes = ground(data, features, fit, held, slots[h], phase6[f], parent[h])
        for config, values in found.items():
            by_forecast[config][h] = values
        for name, x in recognizes.items():
            labels[name][h] = x
        for key, mask in frozen.rgb.bins(data, fit, held, 1).items():
            masks[key][h] = mask
        limits[h] = np.quantile(phase6[f, ..., 1], .65)
    if not all(np.isfinite(z).all() for z in (parent, limits, *by_forecast.values())):
        raise ValueError('No held prediction may remain empty.')
    return parent, by_forecast, groups, masks, limits, labels


def search(data, parent, choices, groups, masks, cutoffs):
    rule_set = []
    y = data.targets[data.train, 1].astype(np.float64)[:, None]
    a = parent[..., 1]
    for name, strength, region, direction in product(CANDIDATES, STRENGTHS, ('all', 'upper'), ('both', 'raise', 'lower')):
        state = modify(a, choices[name], strength, region, direction, cutoffs)
        scored = frozen.rgb.quantify(state, a, y, masks)
        delta = np.abs(state - y) - np.abs(a - y)
        slice_errors = [float(delta[group].mean()) for group in groups]
        wins = sum(value < 0. for value in slice_errors)
        rule_set.append({'name': list(name), 'power': strength, 'region': region, 'direction': direction,
                         'fold_deltas_kcal': slice_errors, 'fold_wins': wins,
                         'eligible': wins >= 4 and scored['overall'] < 0. and max(scored[k] for k in (*masks, 'mape_pp')) <= 0.,
                         **scored})
    return sorted(rule_set, key=lambda record: record['overall'])


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    phase6, heads, _, earlier, latest, slots, receipt = frozen.load(data)
    values, _, visual = common.rgb_inputs(data)
    recipes, recipe = irclip.verify_features(data, irclip.IR_FEATURES, 768, ['recipe_crop', 'recipe_full', 'recipe_parts'])
    features = values, recipes
    parent, forecasts, groups, masks, cutoffs, labels = rows(data, features, phase6, heads, earlier, latest, slots, SEEDS[0])
    choices = search(data, parent, forecasts, groups, masks, cutoffs)
    selected = next((r for r in choices if r['eligible']), None)
    diagnostics = {'best-oof': choices[0], 'best-tail-oof': min((r for r in choices if r['overall'] <= 0.),
                                                            key=lambda r: r['largest'], default=None)}
    settled = {'locked': selected, **diagnostics}
    output = OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'training-lock.json'
    frame = output / 'training-oof.npz'
    np.savez_compressed(frame, ids=data.train, slots=slots, parent=parent,
                        **{'__'.join(k): v for k,v in forecasts.items()}, **{f'class-{k}': v for k,v in labels.items()})
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'prior': receipt,
                       'dino_sha256': visual, 'irclip_sha256': recipe['sha256'], 'oof_sha256': sha256(frame),
                       'training_class_accuracy_pct': {k: float(100 * (v == data.classes[data.train, None]).mean()) for k, v in labels.items()},
                       'selections': settled, 'trials': choices, 'historical_test_evaluations': 0})
    print('Train locked:', settled, flush=True)
    path = frozen.tail.OUTPUT / 'locked-predictions.csv'
    if sha256(path) != receipt['previous_development_ledger_sha256']:
        raise ValueError('The locked development incumbent changed.')
    dev = frozen.rgb.open_ledger(path, data)
    slots_dev = np.broadcast_to(np.arange(VIEWS), dev.shape[:2])
    candidate, classes = ground(data, features, data.train, data.val, slots_dev, phase6, dev)
    base_q = float(np.quantile(phase6[..., 1], .65))
    group_masks = frozen.rgb.bins(data, data.train, data.val, 1)
    records = {}
    for title, spec in settled.items():
        forecast = dev.copy()
        if spec:
            forecast[..., 1] = modify(dev[..., 1], candidate[tuple(spec['name'])], spec['power'], spec['region'], spec['direction'], base_q)
        save = output / f'{title}-predictions.csv'
        save_predictions(save, data, forecast, data.val)
        np.testing.assert_array_equal(frozen.rgb.open_ledger(save, data), forecast)
        records[title] = {'metrics': metrics(data, forecast, data.val), 'paired': frozen.rgb.paired(data, dev, forecast),
                          'groups': frozen.rgb.quantify(forecast[..., 1], dev[..., 1], data.targets[data.val, 1:2].astype(np.float64), group_masks),
                          'ledger_sha256': sha256(save), 'edited_views': int((forecast[..., 1] != dev[..., 1]).sum())}
    atomic_json(output / 'results.json', {'dataset': data.fingerprint, 'lock_sha256': sha256(lock), 'baseline': metrics(data, dev, data.val),
                'development': records, 'historical_test_evaluations': 0,
                'development_class_accuracy_pct': {k: float(100 * (v == data.classes[data.val, None]).mean()) for k,v in classes.items()}})
    print({k: v['metrics'] for k,v in records.items()}, flush=True)


if __name__ == '__main__':
    run()
