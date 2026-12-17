"""Nested calibration of total estimates with the four scene partition sizes."""

import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase10_measured_groups as groups
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase10-group-calibration-v1')
STRENGTHS = (0., .25, .5, .75, 1.)


def total_guesses(block):
    group = np.asarray([c for c, _ in groups.GROUP_SLOTS])
    return np.stack([block[:, :, group == c].sum(2) for c in groups.COUNTS], axis=2)


def correction(prior, known, evaluation, actual):
    ratio = np.log((actual[:, None, None] + 1.) / (known + 1.))
    offset = np.median(ratio, axis=(0, 1))
    delta = np.log1p(known)
    packed = []
    norm = actual.mean(0)
    for j in range(2):
        transformed = [np.expm1(delta[..., j] + w * offset[:, j]) for w in STRENGTHS]
        errors = np.stack([np.abs(x - actual[:, j, None, None]).mean((0, 1)) for x in transformed])
        packed.append([STRENGTHS[x] for x in np.argmin(errors, axis=0)])
    applied = np.expm1(np.log1p(evaluation) + offset * np.array(packed).T)

    # Choose one common blend weight for a fair comparison of total scene estimates.
    best = None
    for slot in range(len(groups.COUNTS)):
        for w in STRENGTHS:
            mixed = (1. - w) * prior[:, :, 0] + w * prior[:, :, slot]
            score = (np.abs(mixed - actual[:, None]) / norm).mean()
            option = (float(score), slot, w)
            if best is None or option < best:
                best = option
    _, slot, amount = best
    mixture = (1. - amount) * evaluation[:, :, 0] + amount * evaluation[:, :, slot]
    return applied.clip(0.), mixture, {'weights_by_group_ml_kcal': np.array(packed).T.tolist(),
                                      'raw_offset_by_group_ml_kcal': offset.tolist(),
                                      'blend_group': groups.COUNTS[slot], 'blend_strength': amount}


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    signed = read_json(groups.OUTPUT / 'results.json')
    source = groups.OUTPUT / 'features.npz'
    if signed['features_sha256'] != sha256(source) or signed['dataset'] != data.fingerprint:
        raise ValueError('The measured group cache changed.')
    owners, assignment = groups.owners_and_folds(data)
    np.testing.assert_array_equal(signed['owners'], owners)
    with np.load(source, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['owners'], owners)
        scene = {name: z[name] for name in ('rgb', 'outline')}
    rgb, outline, _ = groups.common.rgb_inputs(data)
    image_bank = {'rgb': rgb[1], 'outline': outline}
    scene_truth = groups.labels(data, owners)
    target = data.targets.astype(np.float64)
    fold_inds = [np.flatnonzero(assignment[owners[:, 0]] == k) for k in range(5)]

    def predict(excluded, query):
        fit = data.train[~np.isin(assignment[data.train], excluded)]
        own = np.flatnonzero(~np.isin(assignment[owners[:, 0]], excluded))
        if np.intersect1d(fit, owners[query]).size:
            raise ValueError('Out-of-fold calibration included a held object.')
        panel = groups.fit_controls(image_bank, scene, fit, own, query, target, scene_truth)
        return total_guesses(panel['all-group-sizes-trained'])

    shape = (len(owners), len(groups.CAMERA_VIEWS), len(groups.COUNTS), 2)
    outer = np.empty(shape)
    signed_calibrated = np.empty(shape)
    mixed = np.empty(shape[:2] + (2,))
    nested = {k: np.zeros(shape) for k in range(5)}
    for i, j in combinations(range(5), 2):
        a, b = fold_inds[i], fold_inds[j]
        raw = predict([i, j], np.r_[a, b])
        nested[j][a], nested[i][b] = raw[:len(a)], raw[len(a):]
    rules = []
    for i, held in enumerate(fold_inds):
        fit = np.setdiff1d(np.arange(len(owners)), held)
        outer[held] = predict([i], held)
        signed_calibrated[held], mixed[held], rule = correction(nested[i][fit], nested[i][fit], outer[held], scene_truth[fit, 0])
        rules.append(rule)
    truth = scene_truth[:, 0, None]
    oracle = read_json(groups.OUTPUT / 'results.json')['results']['all-group-sizes-trained']
    prediction_banks = {'uncalibrated': outer, 'calibrated': signed_calibrated, 'whole-split-blend': mixed[:, :, None]}
    statistics = {}
    draws = np.random.default_rng(7).integers(len(owners), size=(10000, len(owners)))
    for method, panel in prediction_banks.items():
        labels = (0,) if method == 'whole-split-blend' else groups.COUNTS
        report = {}
        for i, count in enumerate(labels):
            errors = np.abs(panel[:, :, i] - truth)
            prior = signed_calibrated[:, :, 0] if method != 'uncalibrated' else outer[:, :, 0]
            change = (errors - np.abs(prior - truth)).mean(1)
            if method == 'uncalibrated':
                np.testing.assert_allclose(errors.mean((0, 1)), oracle[str(count)]['mae_ml_kcal'], atol=1.e-9, rtol=0.)
            report[str(count)] = {'mae_ml_kcal': errors.mean((0, 1)).tolist(),
                                  'mape_pct': ((errors / truth).mean((0, 1)) * 100.).tolist(),
                                  'delta_vs_within_calibration_whole_mae_ml_kcal': change.mean(0).tolist(),
                                  'paired_delta_ci95_ml_kcal': np.quantile(change[draws].mean(1), (.025, .975), axis=0).T.tolist()}
        statistics[method] = report
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ledger = OUTPUT / 'held-totals.csv'
    with ledger.open('w', encoding='utf-8', newline='') as file:
        lines = csv.writer(file)
        lines.writerow(['model', 'scene', 'view', 'group_count', 'true_ml', 'true_kcal', 'pred_ml', 'pred_kcal'])
        for name, panel in prediction_banks.items():
            labels = ('blend',) if name == 'whole-split-blend' else groups.COUNTS
            for i in range(len(owners)):
                for j, v in enumerate(groups.CAMERA_VIEWS):
                    for p, count in enumerate(labels):
                        lines.writerow([name, i, v, count, *truth[i, 0], *panel[i, j, p]])
    atomic_json(OUTPUT / 'results.json', {'source_sha256': sha256(__file__), 'scene_features_sha256': sha256(source),
                'dataset': data.fingerprint, 'fold_rules': rules, 'statistics': statistics, 'test_evaluations': 0,
                'development_evaluations': 0, 'ledger_sha256': sha256(ledger)})
    print({k: {c: a['mae_ml_kcal'] for c, a in v.items()} for k, v in statistics.items()}, flush=True)


if __name__ == '__main__':
    run()
