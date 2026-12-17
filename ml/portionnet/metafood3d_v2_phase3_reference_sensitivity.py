"""Repeat the ECUSTFD control with separate, unpenalized class and view effects."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase3_reference as main
from .common import atomic_json, read_json, sha256


OUTPUT = main.OUTPUT / 'class-offset-sensitivity'


def crossfit(group, values, truth, folds):
    prediction = np.full_like(truth, np.nan)
    for fold in range(main.FOLDS):
        fit, held = folds != fold, folds == fold
        continuous = ((values - values[fit].mean(0)) / values[fit].std(0).clip(.05)).clip(-5., 5.)
        features = np.column_stack((group, continuous))
        count = continuous.shape[1]
        penalty = np.column_stack((np.zeros((count, group.shape[1])), np.sqrt(main.PENALTY * fit.sum()) * np.eye(count)))
        weights, *_ = np.linalg.lstsq(np.vstack((features[fit], penalty)),
                                     np.vstack((np.log1p(truth[fit]), np.zeros((count, 2)))), rcond=None)
        prediction[held] = np.expm1((features[held] @ weights).clip(0.))
    if not np.isfinite(prediction).all():
        raise ValueError('The class-effect readout omitted a held-out specimen.')
    return prediction


def run(stage):
    lock_path = OUTPUT / 'protocol.json'
    result_path = OUTPUT / 'results.json'
    destination = lock_path if stage == 'lock' else result_path
    if destination.exists():
        raise FileExistsError(f'Immutable experiment artifact already exists: {destination}')
    rows, _, _ = main.read_manifest()
    ledger = main.OUTPUT / 'held-out-predictions.csv'
    parent_lock = main.OUTPUT / 'protocol.json'
    previous = read_json(main.OUTPUT / 'results.json')
    if previous['prediction_ledger_sha256'] != sha256(ledger) or previous['training_lock_sha256'] != sha256(parent_lock):
        raise ValueError('The matched cohort or measured image features changed since the main comparison.')
    plan = {'source_sha256': sha256(Path(__file__)), 'parent_protocol_sha256': sha256(parent_lock),
            'parent_prediction_ledger_sha256': sha256(ledger), 'methods': list(main.ARMS), 'metafood_evaluations': 0,
            'change': 'Unpenalized class and view indicators; preserve earlier ridge penalty for the geometric features.',
            'status': 'Sensitivity analysis motivated by the previously scored class median baseline.'}
    if stage == 'lock':
        atomic_json(lock_path, plan)
        return
    if read_json(lock_path) != plan:
        raise ValueError('The declared sensitivity analysis changed after locking.')
    with ledger.open(encoding='utf-8', newline='') as stream:
        saved = list(csv.DictReader(stream))
    folds = np.asarray(read_json(parent_lock)['folds'])
    if (len(saved) != len(rows) or any(not all(a[k] == b[k] for k in ('specimen_id', 'image_blob_sha1', 'mass_g', 'volume_ml'))
                                     for a, b in zip(saved, rows, strict=True)) or
            not np.array_equal(folds, [int(row['fold']) - 1 for row in saved])):
        raise ValueError('The sensitivity analysis requires the same cohort and folds.')
    keys = ('frame_scale_px', 'food_w_px', 'food_h_px', 'coin_box_gmean_px', 'coin_ellipse_major_px',
            'food_mask_width_px', 'food_mask_height_px', 'food_mask_area_px')
    measures = [{key: float(row[key]) for key in keys} for row in saved]
    truth = np.asarray([[float(row['volume_ml']), float(row['mass_g'])] for row in rows])
    prediction = {'class_median': np.asarray([[float(row['class_median_volume_ml']), float(row['class_median_mass_g'])] for row in saved])}
    for name, (shape, scale) in main.ARMS.items():
        prediction[name] = crossfit(*main.design(rows, measures, shape, scale, 25), truth, folds)
    errors = {name: np.abs(value - truth) for name, value in prediction.items()}
    draw = main.class_bootstrap(rows)
    output = OUTPUT / 'held-out-predictions.csv'
    main.write_csv(output, [{**{key: row[key] for key in ('specimen_id', 'food_class', 'view', 'fold', 'volume_ml', 'mass_g')},
                            **{f'{name}_{key}': value[i, j] for name, value in prediction.items()
                               for j, key in enumerate(('volume_ml', 'mass_g'))}} for i, row in enumerate(saved)])
    atomic_json(result_path, {'training_lock_sha256': sha256(lock_path), 'prediction_ledger_sha256': sha256(output),
                              'methods': {name: err.mean(0).tolist() for name, err in errors.items()},
                              'paired': {f'{a}__{b}': main.differences(errors[a], errors[b], folds, draw) for a, b in main.COMPARISONS}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('lock', 'evaluate'))
    run(parser.parse_args().stage)
