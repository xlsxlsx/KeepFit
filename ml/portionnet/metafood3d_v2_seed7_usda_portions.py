"""Test external USDA portion measures using seed 7 and train-only recipe selection."""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .common import atomic_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_portion_difference import training_pairs
from .metafood3d_v2_seed7_density_gate import INCUMBENT, SEED, inputs, softmax, unit
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-usda-portions-v1')
USDA = Path('data/raw/nutrition/usda-fndds-2021-2023.zip')
VOLUME_UNITS = {'cup': 236.588, 'tablespoon': 14.787, 'teaspoon': 4.929, 'fl oz': 29.574, 'ml': 1.0}
VOLUME_PATTERN = re.compile(r'([0-9]+(?:\.[0-9]+)?) (cup|tablespoon|teaspoon|fl oz|ml)s?')
PRIOR_NAMES = ('measured', 'usda_exact', 'usda_exact_calibrated', 'usda_category_calibrated')


def survey_foods():
    with ZipFile(USDA) as archive, archive.open('surveyDownload.json') as stream:
        rows = json.load(stream)['SurveyFoods']
    records = {}
    for row in rows:
        kcal = [float(x['amount']) / 100 for x in row.get('foodNutrients', ())
                if x['nutrient']['id'] == 1008 and x['amount'] > 0]
        values = []
        for portion in row.get('foodPortions', ()):
            description = portion.get('portionDescription', '').lower().strip()
            matched = VOLUME_PATTERN.fullmatch(description)
            if matched and float(matched[1]) > 0 and portion['gramWeight'] > 0:
                grams_ml = portion['gramWeight'] / (float(matched[1]) * VOLUME_UNITS[matched[2]])
                if .02 <= grams_ml <= 2.50:
                    values.append(grams_ml)
        category = next((x['value'] for x in row.get('foodAttributes', ()) if x.get('name') == 'WWEIA Category number'), '')
        records[row['foodCode']] = {'kcal_g': kcal[0] if kcal else None, 'g_ml': float(np.median(values)) if values else None,
                                    'category': category, 'volume_measures': len(values)}
    by_category = {}
    for item in records.values():
        if item['category'] and item['g_ml'] is not None:
            by_category.setdefault(item['category'], []).append(item['g_ml'])
    medians = {k: float(np.median(v)) for k, v in by_category.items() if len(v) >= 3}
    return records, medians


def matched_anchors(data, mass, records, category_density):
    _, groups, _ = training_pairs(data, mass)
    position = {i: n for n, i in enumerate(data.train)}
    codes = np.full(len(data.train), '', dtype='<U12')
    for (_, code), members in groups.items():
        for i in members:
            codes[position[i]] = code
    kcal_g = np.full(len(codes), np.nan)
    g_ml = np.full(len(codes), np.nan)
    g_ml_extended = np.full(len(codes), np.nan)
    categories = np.full(len(codes), '', dtype='<U12')
    for i, code in enumerate(codes):
        match = records.get(code)
        if match is None or match['kcal_g'] is None:
            continue
        kcal_g[i] = match['kcal_g']
        categories[i] = match['category']
        if match['g_ml'] is not None:
            g_ml[i] = g_ml_extended[i] = match['g_ml']
        elif match['category'] in category_density:
            g_ml_extended[i] = category_density[match['category']]
    return codes, categories, kcal_g, g_ml, g_ml_extended


def source_priors(data, mass, anchors, ids):
    _, categories, kcal_g, g_ml, extended = [x[ids] for x in anchors]
    grams = mass[data.train[ids]]
    volume, energy = data.targets[data.train[ids]].T
    measured = np.log(energy.clip(.01) / volume.clip(.01))
    mesh_bulk = np.log(grams / volume.clip(.01))
    correction = np.zeros(len(ids), dtype=np.float64)
    exists = np.isfinite(g_ml)
    label = mesh_bulk[exists] - np.log(g_ml[exists])
    global_offset = float(np.median(label))
    correction[:] = global_offset
    # Reference portions include packing or air gaps. Fit a shrunk code-category offset inside train.
    for category in np.unique(categories[exists]):
        selected = categories[exists] == category
        n = int(selected.sum())
        correction[categories == category] = (n * np.median(label[selected]) + 6 * global_offset) / (n + 6)
    exact = np.where(exists, np.log(kcal_g * g_ml), measured)
    calibrated = np.where(exists, exact + correction, measured)
    expanded = np.where(np.isfinite(extended), np.log(kcal_g * extended) + correction, measured)
    return np.stack((measured, exact, calibrated, expanded), 0), global_offset


def visual_weights(data, features, fit, query):
    n, m = len(query) * VIEWS, len(fit)
    sim = np.zeros((n, m), dtype=np.float32)
    cross = sim.copy()
    kernel = np.zeros((m, m), dtype=np.float32)
    for raw, amount in zip(features, (.55, .20, .25), strict=True):
        center = raw[fit].mean((0, 1))
        ref = unit(raw[fit].mean(1) - center)
        held = unit(raw[query].reshape(n, -1) - center)
        values, gram = held @ ref.T, ref @ ref.T
        sim += amount * values
        cross += amount * (values + np.exp(3 * (values - 1)))
        kernel += amount * (gram + np.exp(3 * (gram - 1)))
    label = data.classes[fit]
    count = np.bincount(label, minlength=len(data.labels))
    kernel.flat[::m + 1] += .14
    score = cross @ np.linalg.solve(kernel, np.eye(len(data.labels), dtype=np.float32)[label])
    score[:, count == 0] = -10.
    posterior = softmax(12 * score)
    support = np.log((posterior[:, label] / count[label]).clip(1.e-12))
    return {'appearance': softmax(12 * sim), 'class_appearance': softmax(12 * sim + .75 * support)}


def predict(data, features, mass, anchors, fit, query):
    positions = np.searchsorted(data.train, fit)
    values, correction = source_priors(data, mass, anchors, positions)
    weights = visual_weights(data, features, fit, query)
    predictions = {}
    for kind, weight in weights.items():
        for name, value in zip(PRIOR_NAMES, values, strict=True):
            at = value.argsort()
            mass_at = np.cumsum(weight[:, at], axis=1)
            pick = (mass_at < .5).sum(1).clip(0, len(at) - 1)
            predictions[name, kind] = value[at[pick]].reshape(len(query), VIEWS)
    return predictions, correction


def adjust(base, estimate, internal, mode, volume_mix, energy_mix):
    density = np.log(base[..., 1].clip(.01) / base[..., 0].clip(.01))
    change = estimate - (internal if mode == 'reference_shift' else density)
    change = change.clip(-np.log(2), np.log(2))
    return np.stack((base[..., 0] * np.exp(-volume_mix * change), base[..., 1] * np.exp(energy_mix * change)), -1)


def run(output):
    data = Development.load(PREPARED)
    features, _, base = inputs(data)
    mass = training_mass(data)
    records, category_density = survey_foods()
    anchors = matched_anchors(data, mass, records, category_density)
    codes, _, kcal_g, g_ml, extended = anchors
    matched = np.isfinite(kcal_g)
    has_volume = np.isfinite(g_ml)
    ratio = data.targets[data.train[matched], 1] / (mass[data.train[matched]] * kcal_g[matched])
    audit = {'training_objects': len(data.train), 'usda_entries': len(records), 'training_food_codes': len(set(codes)),
             'kcal_g_exact_overlap_objects': int(matched.sum()), 'volume_exact_overlap_objects': int(has_volume.sum()),
             'volume_category_extended_objects': int(np.isfinite(extended).sum()),
             'large_exact_overlap_objects': int(np.count_nonzero(has_volume & (mass[data.train] >= 187))),
             'matched_kcal_g_fraction_within_2pct': float(np.mean(np.abs(ratio - 1) < .02))}
    output.mkdir(parents=True, exist_ok=True)
    paired_predictions = {(p, k): np.full(base.shape[:2], np.nan) for p in PRIOR_NAMES for k in ('appearance', 'class_appearance')}
    offsets = []
    for n, (fit, held) in enumerate(data.folds(SEED), 1):
        priors, correction = predict(data, features, mass, anchors, fit, held)
        offsets.append(correction)
        for key, d in priors.items():
            paired_predictions[key][np.searchsorted(data.train, held)] = d
        print(f'Seed 7: generated USDA and measured references for training fold {n}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in paired_predictions.values()):
        raise ValueError('Incomplete seed 7 held-training coverage.')
    baseline = metrics(data, base, data.train)
    settings = []
    for (prior, visual), estimate in paired_predictions.items():
        internal = paired_predictions['measured', visual]
        transfer = ('reference_shift', 'implied_density') if prior != 'measured' else ('implied_density',)
        for mode in transfer:
            for v in (0., .125, .25, .5):
                for e in (0., .125, .25, .5):
                    if v == 0 and e == 0:
                        continue
                    score = metrics(data, adjust(base, estimate, internal, mode, v, e), data.train)
                    settings.append({'prior': prior, 'visual': visual, 'mode': mode, 'volume_mix': v, 'energy_mix': e, 'oof': score})
    pick = lambda variants: min(variants, key=lambda x: x['oof']['selection_score'])
    selected = {'measured_control': pick([s for s in settings if s['prior'] == 'measured']),
                'external_selected': pick([s for s in settings if s['prior'] != 'measured']),
                'external_shift_only_selected': pick([s for s in settings if s['mode'] == 'reference_shift'])}
    atomic_json(output / 'training-lock.json', {'seed': SEED, 'reference_sha256': sha256(USDA), 'dataset': data.fingerprint,
                'source_sha256': sha256(Path(__file__)), 'development_used_for_selection': False,
                'folds': 5, 'audit': audit, 'base_oof': baseline, 'selected': selected, 'settings': settings,
                'training_fold_log_bulk_offsets': offsets})
    print(f'USDA linked {audit["volume_exact_overlap_objects"]} distinct training specimens to direct portion amounts.', flush=True)
    dev, offset = predict(data, features, mass, anchors, data.train, data.val)
    incumbent = open_ledger(INCUMBENT, data)
    calls = {'incumbent': incumbent}
    for name, recipe in selected.items():
        p, v = recipe['prior'], recipe['visual']
        print(f'{name} train OOF: {baseline["selection_score"]:.4%} -> {recipe["oof"]["selection_score"]:.4%}.', flush=True)
        adjusted = adjust(incumbent, dev[p, v], dev['measured', v], recipe['mode'], recipe['volume_mix'], recipe['energy_mix'])
        calls[name] = adjusted
        if name == 'external_selected' and recipe['oof']['selection_score'] >= baseline['selection_score']:
            calls['external_policy'] = incumbent
        elif name == 'external_selected':
            calls['external_policy'] = adjusted
    scores = {}
    for name, predicted in calls.items():
        path = output / f'{name}.csv'
        save_predictions(path, data, predicted, data.val)
        value = metrics(data, predicted, data.val)
        scores[name] = {'metrics': value, 'ledger_sha256': sha256(path), 'paired_vs_incumbent': paired(data, incumbent, predicted)}
        print(f'{name}: {value["selection_score"]:.6%} ({value["volume_mae_ml"]:.3f} mL, {value["energy_mae_kcal"]:.3f} kcal).', flush=True)
    atomic_json(output / 'results.json', {'seed': SEED, 'dataset': data.fingerprint, 'test_evaluations': 0,
                'inference_images': 1, 'development_images': len(data.val) * VIEWS,
                'training_lock_sha256': sha256(output / 'training-lock.json'), 'reference_ledger_sha256': sha256(INCUMBENT),
                'global_log_bulk_offset': offset, 'selected': selected, 'audit': audit, 'scores': scores})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
