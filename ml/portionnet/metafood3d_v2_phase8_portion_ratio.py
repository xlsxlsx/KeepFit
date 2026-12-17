"""Estimate what fraction remains when the complete and partial views share a fixed camera."""

import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase8_additivity as prior
from . import metafood3d_v2_phase8_component_gate as pair_io
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-portion-ratio-v1')
ARMS = ('half', 'area', 'area-power', 'depth-relief', 'fit-area', 'fit-geometry')


def sigmoid(x):
    return 1. / (1. + np.exp(-np.clip(x, -20., 20.)))


def measurements(pair_features):
    outline = pair_features['outline'][:, :2]
    geo = pair_features['geometry'][:, :2]
    area = outline[..., 0]
    parts = np.stack((area, geo[..., 19], geo[..., 18], geo[..., 20], geo[..., 17],
                      geo[..., 17] - geo[..., 15], outline[..., 3]), axis=-1)
    return (parts[:, 0] - parts[:, 1]).astype(np.float64)


def fit_difference(known, truth, query, indices, penalty):
    observed = known[..., indices]
    x = observed.reshape(-1, len(indices))
    percent = truth.clip(.01, .99)
    logit = np.log(percent) - np.log1p(-percent)
    labels = np.broadcast_to(logit[:, None], (*known.shape[:2], 2)).reshape(-1, 2)
    reference = np.zeros((len(indices), 2))
    reference[0] = 1.
    correlation = x.T @ x / len(x) + penalty * np.eye(len(indices))
    fit = reference + np.linalg.solve(correlation, x.T @ (labels - x @ reference) / len(x))
    return sigmoid(query[..., indices] @ fit)


def score(data, bank, panel):
    owners = bank['owners']
    y = prior.pair_targets(data, owners)
    truth = y[:, 0] / y[:, 2]
    measured = measurements(bank['paired_scene'])
    area = measured[..., 0]
    relief = measured[..., 3]
    estimates = {'half': np.full((*area.shape, 2), .5), 'area': np.repeat(sigmoid(area)[..., None], 2, axis=-1),
                 'area-power': np.repeat(sigmoid(1.5 * area)[..., None], 2, axis=-1),
                 'depth-relief': np.repeat(sigmoid(relief)[..., None], 2, axis=-1)}
    for mode in ('fit-area', 'fit-geometry'):
        estimates[mode] = np.full((*area.shape, 2), np.nan)
    for _, _, t, v in prior.object_folds(data, owners):
        estimates['fit-area'][v] = fit_difference(measured[t], truth[t], measured[v], [0], .2)
        estimates['fit-geometry'][v] = fit_difference(measured[t], truth[t], measured[v], list(range(measured.shape[-1])), .4)
    if not all(np.isfinite(x).all() for x in estimates.values()):
        raise ValueError('The fixed-camera portion ratios must cover all held pairs.')
    original_fraction = panel[:, 0] / panel[:, 2].clip(.01)
    draw = np.random.default_rng(7).integers(0, len(owners), size=(10000, len(owners)))
    nearly_half = (truth[:, 0] >= .45) & (truth[:, 0] <= .55)
    error_area = np.abs(estimates['area'] - truth[:, None])
    records = {}
    for name in ARMS:
        fraction = estimates[name]
        error = np.abs(fraction - truth[:, None])
        difference = (error - error_area).mean(1)
        predicted = np.stack((fraction, 1. - fraction), axis=1) * panel[:, 2:3]
        records[name] = {'fraction_mae_pp': (error.mean((0, 1)) * 100).tolist(),
                         'near_half_volume_fraction_mae_pp': (error[nearly_half].mean((0, 1)) * 100).tolist(),
                         'compared_to_area_mae_change_pp': (difference.mean(0) * 100).tolist(),
                         'paired_95_ci_vs_area_pp': (np.quantile(difference[draw].mean(1), (.025, .975), axis=0).T * 100).tolist(),
                         'allocated_absolute_mae_ml_kcal': np.abs(predicted - y[:, :2, None]).mean((0, 1, 2)).tolist()}
    records['independent-portion-vs-pair-readout'] = {'fraction_mae_pp': (np.abs(original_fraction - truth[:, None]).mean((0, 1)) * 100.).tolist(),
                                                    'absolute_mae_ml_kcal': np.abs(panel[:, :2] - y[:, :2, None]).mean((0, 1, 2)).tolist()}
    return truth, estimates, records


def run():
    data = Development.load(PREPARED)
    bank = prior.pairs.signed_inputs(data)
    lock_file = prior.OUTPUT / 'training-lock.json'
    signed = read_json(lock_file)
    source = prior.OUTPUT / 'held-pairs-additive-contrast.csv'
    pos = bank['owners']
    panel = pair_io.load_pair_ledger(source, data, pos, signed['ledger_sha256']['additive-contrast'])
    truth, estimates, records = score(data, bank, panel)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    evidence = OUTPUT / 'ratios.csv'
    with evidence.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['first', 'second', 'angle_index', 'true_volume_fraction', 'true_energy_fraction',
                         *[f'{name}_{dim}' for name in ARMS for dim in ('volume_fraction', 'energy_fraction')]])
        for i, shared in enumerate(pos):
            names = [data.objects[j]['object_id'] for j in shared]
            for v in range(panel.shape[2]):
                writer.writerow([*names, v, *truth[i], *[x for name in ARMS for x in estimates[name][i, v]]])
    result = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'parent_lock_sha256': sha256(lock_file),
              'parent_prediction_sha256': sha256(source), 'ledger_sha256': sha256(evidence), 'pairs': len(pos),
              'matched_views_per_pair': panel.shape[2], 'inputs': bank['proof'], 'scores': records,
              'capture_condition': 'Both separate parts are compared at the same camera position and scale.',
              'fixed_development_evaluations': 0, 'historical_test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', result)
    print({name: row['fraction_mae_pp'] for name, row in records.items()}, flush=True)


if __name__ == '__main__':
    run()
