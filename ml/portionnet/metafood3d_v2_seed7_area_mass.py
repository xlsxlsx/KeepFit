"""Train-lock a single-RGB footprint and measured-mass correction."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-area-mass-v1'
ANCHOR = comparison.OUTPUT / 'dense3-over-base2.csv'
METHODS = ('fill-over-direct', 'incremental-area-discrepancy')


def relative_geometry(x):
    # Aspect and relative relief describe shape while the explicit footprint carries the scale.
    area = x[..., 19]
    return np.stack((x[..., 0], x[..., 1], x[..., 11], x[..., 22], x[..., 16] - x[..., 15],
                     x[..., 17] - x[..., 16], x[..., 18] - np.log(1.e6) - 1.5 * area,
                     x[..., 20] - np.log(1.e6) - 1.5 * area, x[..., 21] - area), axis=-1)


def geometry_readout(features, outline, pair, fit, query, target):
    image_gram, image_cross = common.visual_kernel(features, fit, query)
    shape_gram, shape_cross = common.physical_kernel(outline, fit, query)
    fit_anchor, held_anchor = image_gram + .4 * shape_gram, image_cross + .4 * shape_cross
    direct, filled = [], []
    for geom in pair:
        direct_gram, direct_cross = common.physical_kernel(geom, fit, query)
        g, q = fit_anchor + common.GEO_WEIGHT * direct_gram, held_anchor + common.GEO_WEIGHT * direct_cross
        inferred, _ = common.readout(g, q, target[fit])
        direct.append(inferred.clip(0., 9.3).reshape(len(query), VIEWS, 3))

        shape = relative_geometry(geom)
        geom_gram, geom_cross = common.physical_kernel(shape, fit, query)
        proxy = 1.5 * geom[..., 19].astype(np.float64) + np.log(1.e6)
        lower, upper = np.quantile(proxy[fit], (.005, .995))
        proxy = proxy.clip(lower - .45, upper + .45)
        filled_input = target[fit, :2] - np.median(proxy[fit], axis=1, keepdims=True)
        g, q = fit_anchor + common.GEO_WEIGHT * geom_gram, held_anchor + common.GEO_WEIGHT * geom_cross
        residual, _ = common.readout(g, q, filled_input)
        estimate = residual.reshape(len(query), VIEWS, 2) + proxy[query, :, None]
        filled.append(estimate.clip(0., 9.3))

    # Transfer two multiplicative predictions, mL and grams. Energy density comes from the incumbent.
    new_shape = filled[1] - direct[1][..., :2]
    old_shape = filled[0] - direct[0][..., :2]
    deltas = {'fill-over-direct': new_shape.clip(-.5, .5),
              'incremental-area-discrepancy': (new_shape - old_shape).clip(-.5, .5)}
    return direct, filled, deltas


def learn_plan(weak_anchor, corrections, targets):
    log_reference = np.log1p(weak_anchor)
    options, plans = {}, []
    for slot, label in enumerate(('volume', 'mass_for_energy')):
        trials = []
        for method in METHODS:
            for amount in common.STRENGTHS:
                prediction = np.expm1(np.maximum(0., log_reference[..., slot] + amount * corrections[method][..., slot]))
                mae = float(np.abs(targets[:, None, slot] - prediction).mean())
                trials.append({'method': method, 'strength': float(amount), 'oof_mae': mae})
        plans.append(min(trials, key=lambda row: row['oof_mae']))
        options[label] = trials
    return plans, options


def locked_anchor(data, path):
    results = read_json(path.parent / 'results.json')
    protocol = read_json(path.parent / 'training-lock.json')
    recorded = results['candidates']['dense3-over-base2']
    if (results['dataset'] != data.fingerprint or results['images_per_prediction'] != 1
            or results['test_evaluations'] != 0 or results['seed'] != common.SEED
            or results['training_lock_sha256'] != sha256(path.parent / 'training-lock.json')
            or recorded['ledger_sha256'] != sha256(path)):
        raise ValueError('The frozen 27.143% stage cannot be traced to the verified training-only selection.')
    return protocol['oof_locked_strengths']['dense3-over-base2']


def run(args):
    data = Development.load(common.PREPARED)
    caches, b2, v3, specification = comparison.geometry(data, common.BASE, comparison.DENSE)
    rgb, outline, dino_hash = common.rgb_inputs(data)
    shift_weight = locked_anchor(data, ANCHOR)
    targets = np.zeros((len(data.objects), 3), dtype=np.float64)
    volume, energy = data.targets[data.train].T
    mass = training_mass(data)[data.train]
    targets[data.train] = np.log1p(np.column_stack((volume, mass, energy)))
    amount = np.column_stack((volume, mass))
    weak_anchor = np.full((len(data.train), VIEWS, 2), np.nan)
    shifts = {key: np.full_like(weak_anchor, np.nan) for key in METHODS}
    predictions = {key: np.full_like(weak_anchor, np.nan) for key in ('base2-standard', 'dense3-standard', 'base2-fill', 'dense3-fill')}
    folds = []
    for fit, held in data.folds(common.SEED):
        direct, filled, change = geometry_readout(rgb, outline, caches, fit, held, targets)
        slots = np.searchsorted(data.train, held)
        curves = np.asarray(shift_weight)
        # Approximate the already-executed relative geometry stage, using held training objects only.
        adjustment = (direct[1][..., :2] - direct[0][..., :2]).clip(-.5, .5)
        weak_anchor[slots] = np.expm1(np.maximum(0., direct[0][..., :2] + curves * adjustment))
        for key, delta in change.items():
            shifts[key][slots] = delta
        for key, raw in zip(predictions, (*direct, *filled), strict=True):
            predictions[key][slots] = np.expm1(raw[..., :2])
        folds.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
        print(f'Completed conditional geometry fold {len(folds)}/5.', flush=True)
    plans, options = learn_plan(weak_anchor, shifts, amount)
    args.output.mkdir(parents=True, exist_ok=False)
    lock = {'seed': common.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1, 'test_evaluations': 0,
            'folds': folds, 'source_sha256': sha256(Path(__file__)), 'matched_source_sha256': sha256(Path(common.__file__)),
            'reference_sha256': sha256(ANCHOR), 'dino_sha256': dino_hash, 'outline_sha256': sha256(common.FOREGROUND),
            'base2': b2, 'dense3': v3, 'dense3_extraction': specification, 'locked_previous_relative_strengths': shift_weight,
            'measured_training_weight_workbook_sha256': read_json(data.root / 'dataset.json')['audit']['workbook_sha256'],
            'oof_volume_mass_mae': {n: np.abs(x - amount[:, None, :]).mean((0, 1)).tolist() for n, x in
                                    {**predictions, 'approximate_stage_anchor': weak_anchor}.items()},
            'oof_options': options, 'selected_volume_mass': plans, 'energy_correction': 'same relative factor as weight'}
    atomic_json(args.output / 'training-lock.json', lock)

    reference = open_ledger(ANCHOR, data)
    _, _, change = geometry_readout(rgb, outline, caches, data.train, data.val, targets)
    delta = np.stack([p['strength'] * change[p['method']][..., i] for i, p in enumerate(plans)], axis=-1)
    corrected = np.expm1(np.maximum(0., np.log1p(reference) + delta))
    if not np.any(delta):
        corrected = reference.copy()
    path = args.output / 'locked-area-mass.csv'
    save_predictions(path, data, corrected, data.val)
    result = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
              'training_lock_sha256': sha256(args.output / 'training-lock.json'), 'reference_sha256': sha256(ANCHOR),
              'ledger_sha256': sha256(path), 'reference': metrics(data, reference, data.val),
              'locked': metrics(data, corrected, data.val), 'paired': paired(data, reference, corrected)}
    atomic_json(args.output / 'results.json', result)
    print(f'Matched {result["reference"]["selection_score"]:.6%} → {result["locked"]["selection_score"]:.6%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
