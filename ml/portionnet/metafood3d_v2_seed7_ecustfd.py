"""Compare measured ECUSTFD bulk density with matched MetaFood density controls."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_crossfit import OUTPUT as CROSSFIT
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_clip_text import DINO_FEATURES, checked_features
from .metafood3d_v2_seed7_density_gate import SEED, inputs
from .metafood3d_v2_seed7_usda_portions import visual_weights
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


RESEARCH = Path('research/portionnet')
SOURCE = RESEARCH / 'independent-volume-sources-20261122/ecustfd-density.xls'
SOURCE_SHA = '594bd873c7046321c631084c781734814ecb94808979a619415ff9795cc3ac99'
PAPER = 'https://arxiv.org/pdf/1705.07632'
SPECIMENS = Path('data/prepared/ecustfd-resized-author-v1/specimens.csv')
ANCHOR = RESEARCH / 'metafood3d-v2-break25-same-rgb-v1/rotate.csv'
OUTPUT = RESEARCH / 'metafood3d-v2-seed7-ecustfd-density-v1'
FOODS = {x: x.capitalize() for x in ('apple', 'banana', 'doughnut', 'egg', 'mango', 'peach', 'tomato')}
FOODS.update({'grape': 'Grapes', 'qiwi': 'Kiwi'})
STRENGTHS = (0., .125, .25, .50, .75, 1.)
ROUTES = {'volume': (-1., 0.), 'energy': (0., 1.), 'joint': (-.5, .5)}


def measured_foods(data):
    provenance = read_json(SPECIMENS.with_name('provenance.json'))
    if (sha256(SOURCE) != SOURCE_SHA or provenance['workbook_sha256'] != SOURCE_SHA
            or provenance['manifest_sha256'][SPECIMENS.name] != sha256(SPECIMENS)
            or provenance['metafood_dataset'] != data.fingerprint or provenance['interpreted_volume_unit'] != 'mL'):
        raise ValueError('Unexpected ECUSTFD measurement provenance or volume unit.')
    families, summaries, known = {}, {}, set()
    measurements = {}
    with SPECIMENS.open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source):
            name, key = row['specimen_id'], row['food_class']
            volume, mass = float(row['volume_ml']), float(row['mass_g'])
            if (key == 'mix' or key != row['sheet'] or name in known or not np.isfinite([volume, mass]).all()
                    or min(volume, mass) <= 0 or volume != float(row['raw_volume_number'])):
                raise ValueError(f'Missing or duplicated ECUSTFD food measurement for {name}.')
            known.add(name)
            measurements.setdefault(key, []).append((volume, mass))
    for key, rows in measurements.items():
        volume, mass = np.array(rows, dtype=np.float64).T
        bulk = mass / volume
        if not np.all((.025 <= bulk) & (bulk <= 3.)):
            raise ValueError(f'Unexpected mass-to-volume ratio in {key}.')
        quantiles = np.quantile(np.log(bulk), [.1, .5, .9])
        summaries[key] = {'objects': len(rows), 'volume_ml_min': float(volume.min()),
                          'volume_ml_max': float(volume.max()), 'mass_g_min': float(mass.min()),
                          'mass_g_max': float(mass.max()), 'density_g_per_ml_p10_p50_p90': np.exp(quantiles).tolist()}
        if key in FOODS:
            families[FOODS[key]] = quantiles
    return families, summaries


def readouts(data, features, mass, family, fit, query):
    volume, kcal = data.targets[fit].T
    log_bulk = np.log(mass[fit] / volume)
    log_energy_per_gram = np.log(kcal.clip(.01) / mass[fit])
    selected = np.asarray([family.get(data.labels[int(i)], [np.nan] * 3) for i in data.classes[fit]])
    overlap = np.isfinite(selected[:, 1])
    ext_bulk = np.where(overlap, selected[:, 1], log_bulk)
    offset = float(np.median(log_bulk[overlap] - ext_bulk[overlap]))
    robust_bulk = np.where(overlap, np.clip(log_bulk, selected[:, 0] + offset, selected[:, 2] + offset), log_bulk)
    priors = {'metaf': log_bulk, 'ecustfd': ext_bulk, 'ecustfd_aligned_range': robust_bulk}
    prob = visual_weights(data, features, fit, query)['class_appearance']
    estimates = {}
    for name, bulk in priors.items():
        energy_density = bulk + log_energy_per_gram
        order = np.argsort(energy_density)
        cdf = prob[:, order].cumsum(axis=1)
        pick = (cdf < .5).sum(axis=1).clip(0, len(order) - 1)
        estimates[name] = energy_density[order][pick].reshape(len(query), VIEWS)
    return estimates, offset, prob[:, overlap].sum(axis=1).reshape(len(query), VIEWS)


def adjusted(base, prior, internal, mode, route, strength):
    reference = internal if mode == 'difference' else np.log(base[..., 1].clip(.01) / base[..., 0].clip(.01))
    volume, energy = ROUTES[route]
    delta = strength * np.clip(prior - reference, -np.log(2.), np.log(2.))
    return base * np.exp(delta[..., None] * [volume, energy])


def run(output):
    torch.set_num_threads(4)
    data = Development.load(PREPARED)
    features = checked_features(data, DINO_FEATURES, ('crop', 'full', 'parts'), 1024)
    _, _, base = inputs(data)
    mass = training_mass(data)
    families, raw_measurements = measured_foods(data)
    overlap = np.array([data.labels[i] in families for i in data.classes[data.train]])
    supported = data.train[overlap]
    if len(families) != 9 or len(supported) != 36:
        raise ValueError('ECUSTFD class scope or available MetaFood support changed.')
    output.mkdir(parents=True, exist_ok=True)
    oof, offsets = {}, []
    for n, (fit, held) in enumerate(data.folds(SEED), 1):
        fits, offset, _ = readouts(data, features, mass, families, fit, held)
        offsets.append(offset)
        for key, result in fits.items():
            oof.setdefault(key, np.full(base.shape[:2], np.nan))[np.searchsorted(data.train, held)] = result
        print(f'Completed original training fold {n}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in oof.values()):
        raise ValueError('Incomplete OOF predictions.')
    chosen = {}
    sweeps = {}
    for name in oof:
        for mode in ('direct', 'difference') if name != 'metaf' else ('direct',):
            candidates = []
            for strength in STRENGTHS:
                for route in ROUTES:
                    predicted = adjusted(base, oof[name], oof['metaf'], mode, route, strength)
                    candidates.append({'prior': name, 'mode': mode, 'route': route, 'strength': strength,
                                       'oof': metrics(data, predicted, data.train)})
            key = f'{name}-{mode}'
            sweeps[key] = candidates
            chosen[key] = min(candidates, key=lambda x: x['oof']['selection_score'])
    audit = {'train_objects': len(data.train), 'matched_training_classes': FOODS,
             'external_objects': sum(x['objects'] for x in raw_measurements.values()),
             'external_matched_objects': sum(raw_measurements[key]['objects'] for key in FOODS),
             'matched_training_objects': len(supported),
             'matched_training_objects_at_least_187g': int((mass[supported] >= 187).sum()),
             'excluded_sheets': ['mix'], 'units': {'volume': 'mL, validated against class ratios in authors paper', 'mass': 'g'},
             'paper': PAPER, 'measured_classes': raw_measurements}
    lock = output / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'seed': SEED, 'oof_folds': 5,
                       'development_used_for_selection': False, 'test_evaluations': 0, 'images_per_prediction': 1,
                       'sources': {str(path): sha256(path) for path in (SOURCE, SPECIMENS, DINO_FEATURES,
                                   CROSSFIT / 'training-oof.npz', Path(__file__))},
                       'baseline_oof': metrics(data, base, data.train), 'baseline_oof_fold_density_offsets': offsets,
                       'coverage': audit, 'selected': chosen, 'sweeps': sweeps})
    estimates, offset, support = readouts(data, features, mass, families, data.train, data.val)
    incumbent = open_ledger(ANCHOR, data)
    scores = {}
    for key, recipe in chosen.items():
        prediction = adjusted(incumbent, estimates[recipe['prior']], estimates['metaf'], recipe['mode'],
                              recipe['route'], recipe['strength'])
        path = output / f'{key}.csv'
        save_predictions(path, data, prediction, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), prediction)
        scores[key] = {'recipe': recipe, 'metrics': metrics(data, prediction, data.val), 'ledger_sha256': sha256(path),
                       'paired_vs_incumbent': paired(data, incumbent, prediction),
                       'changed_predictions': int(np.any(prediction != incumbent, axis=2).sum())}
        print(f'{key}: {scores[key]["metrics"]["selection_score"]:.6%} at OOF strength {recipe["strength"]:.3f}.', flush=True)
    atomic_json(output / 'results.json', {'dataset': data.fingerprint, 'seed': SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'reference_sha256': sha256(ANCHOR), 'training_lock_sha256': sha256(lock),
                'physical_density_log_offset': offset,
                'rgb_matched_support_mean': float(support.mean()), 'rgb_matched_support_fraction_at_least_half': float((support >= .5).mean()),
                'incumbent': metrics(data, incumbent, data.val), 'candidates': scores})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
