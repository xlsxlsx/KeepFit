"""Stress the fixed tail-veto scheme across held group allocations and individual specimens."""

import csv
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_selective_rgb as original
from . import metafood3d_v2_selective_rgb_tail as tail
from .common import atomic_json, read_json, sha256


FOLD_SEEDS = (7, 13, 53, 97, 121, 2023)
ENDPOINTS = ('volume_ml', 'energy_kcal')


def fitted_result(data, base, source, original_rules, veto_rules, splits):
    truth = data.targets[data.train].astype(np.float64)
    arms = []
    for j, (parent, selected) in enumerate(zip(original_rules, veto_rules, strict=True)):
        config = selected['config']
        volume = base[..., j]
        calibrated = np.full_like(volume, np.nan)
        masks = {key: np.zeros(len(base), bool) for key in original.bins(data, data.train, data.train, j)}
        outcomes = []
        for fit, held in splits:
            f, h = (np.searchsorted(data.train, x) for x in (fit, held))
            proposal = tail.proposals(base[f], source[f], truth[f], j, (base[h], source[h]), parent)
            corrected = tail.adjust(volume[h], proposal, np.quantile(volume[f], config[1]), config)
            calibrated[h] = corrected
            y = truth[h, j:j + 1]
            outcomes.append(float((np.abs(corrected - y) - np.abs(volume[h] - y)).mean()))
            for tag, mask in original.bins(data, fit, held, j).items():
                masks[tag][h] = mask
        if not np.isfinite(calibrated).all():
            raise ValueError('The held outcome was not estimated for each training specimen.')
        axes = original.quantify(calibrated, volume, truth[:, j:j + 1], masks)
        arms.append({**axes, 'fold_changes': outcomes, 'folds_improved': sum(n < 0. for n in outcomes)})
    return dict(zip(ENDPOINTS, arms, strict=True))


def remove_outliers(data, baseline, candidate):
    y = data.targets[data.val, None].astype(np.float64)
    areas = data.targets[data.train].mean(0, dtype=np.float64)
    signed = (np.abs(candidate - y) - np.abs(baseline - y)).mean(1)
    composite = 100. * (signed / areas).mean(1)
    stats = {}
    for key, effects in zip((*ENDPOINTS, 'joint_pp'), (*signed.T, composite), strict=True):
        rank = np.argsort(effects)
        big, bad = rank[0], rank[-1]
        by_object = lambda index: data.objects[data.val[index]]['object_id']
        stats[key] = {'without_most_helped_specimen': float(np.delete(effects, big).mean()),
                      'without_five_most_helped_specimens': float(effects[rank[5:]].mean()),
                      'most_helped': {'specimen': by_object(big), 'delta': float(effects[big])},
                      'most_harmed': {'specimen': by_object(bad), 'delta': float(effects[bad])},
                      'objects_better': int((effects < 0.).sum()), 'objects_worse': int((effects > 0.).sum()),
                      'objects_tied': int((effects == 0.).sum())}
    stats['both_endpoints'] = {'improve': int((signed < 0.).all(1).sum()), 'worsen': int((signed > 0.).all(1).sum())}
    stats['without_highest_baseline_composite_error'] = np.delete(composite, int((np.abs(baseline - y) / areas).mean((1, 2)).argmax())).mean().item()
    return stats


def camera_shape_groups(data, before, after):
    from .metafood3d_v2_seed7_moge_capacity import FOREGROUND

    with np.load(FOREGROUND, allow_pickle=False) as cache:
        if cache['fingerprint'].item() != data.fingerprint:
            raise ValueError('The silhouette features must address the signed RGB images.')
        features = cache['features']
    silhouette = features[..., 0].mean(1)
    elongation = np.abs(features[..., 1] - features[..., 2]).mean(1)
    raw = {'small_footprint': silhouette <= np.quantile(silhouette[data.train], .25),
           'large_footprint': silhouette >= np.quantile(silhouette[data.train], .75),
           'more_elongated': elongation >= np.quantile(elongation[data.train], .75),
           'less_elongated': elongation <= np.quantile(elongation[data.train], .25)}
    truth = data.targets[data.val, None].astype(np.float64)
    diff = np.abs(after - truth) - np.abs(before - truth)
    sizes = {key: {'objects': int(mask[data.val].sum()), 'mae_delta_ml_kcal': diff[mask[data.val]].mean((0, 1)).tolist()}
             for key, mask in raw.items() if mask[data.val].any()}
    return sizes, sha256(FOREGROUND)


def independently_verify(data, before, after, path, summary):
    def rows(file):
        with file.open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))

    p, q = [rows(source) for source in (original.frozen.REFERENCE, path)]
    identifiers = ('object_id', 'rgb_member', 'class_name', 'true_volume_ml', 'true_energy_kcal')
    for a, b in zip(p, q, strict=True):
        if tuple(a[key] for key in identifiers) != tuple(b[key] for key in identifiers):
            raise ValueError('The two fixed dev ledgers must preserve every true label and view identity.')
    expected = data.targets[data.val, None].astype(np.float64)
    metrics = summary['development']
    np.testing.assert_allclose(np.abs(after - expected).mean((0, 1)), (metrics['volume_mae_ml'], metrics['energy_mae_kcal']),
                               rtol=0., atol=1e-11)
    y = np.broadcast_to(expected, after.shape)
    errors = np.divide(np.abs(after - y), y, where=y > 0., out=np.zeros_like(y))
    mape = [100. * errors[..., j][y[..., j] > 0.].mean() for j in (0, 1)]
    np.testing.assert_allclose(mape, (metrics['volume_mape_pct'], metrics['energy_mape_pct']), rtol=0., atol=1e-11)
    if len(p) != before.shape[0] * before.shape[1] or len(q) != len(p):
        raise ValueError('One result per original evaluation image is required.')
    return len(p)


def compare_previous_development(data, after):
    folder = Path('research/portionnet/metafood3d-v2-phase7-gate-extension-v1')
    path = folder / 'high-primary-control-predictions.csv'
    record = read_json(folder / 'results.json')
    if record['results']['high-primary-control']['ledger_sha256'] != sha256(path):
        raise ValueError('Previous exploratory comparator no longer matches its ledger hash.')
    before = original.open_ledger(path, data)
    return {'previous_ledger_sha256': sha256(path), 'previous_score': original.metrics(data, before, data.val),
            'candidate_minus_previous_paired': original.paired(data, before, after)}


def run():
    torch.set_num_threads(2)
    data = original.Development.load(original.PREPARED)
    prior = read_json(original.OUTPUT / 'training-lock.json')
    location = tail.OUTPUT / 'training-lock.json'
    final = read_json(location)
    summary = read_json(tail.OUTPUT / 'results.json')
    path = tail.OUTPUT / 'locked-predictions.csv'
    if (sha256(location) != summary['lock_sha256'] or final['dataset'] != data.fingerprint
            or sha256(path) != summary['ledger_sha256'] or final['parent_lock_sha256'] != sha256(original.OUTPUT / 'training-lock.json')):
        raise ValueError('The selected method and its original lock must match.')
    bank, slots, _ = original.measurement.fold_reference(data)
    direct, observed = original.frozen.base_oof(data)
    np.testing.assert_array_equal(slots, observed)
    bank[..., 0] = direct
    source, _, certificate = original.source_predictions(data, slots)
    if certificate != prior['training_inputs']:
        raise ValueError('The upstream base outputs changed.')
    repeated = {seed: fitted_result(data, bank, source, prior['selection'], final['decision'], data.folds(seed))
                for seed in FOLD_SEEDS}
    first = original.open_ledger(original.frozen.REFERENCE, data)
    next_design = original.open_ledger(path, data)
    total = independently_verify(data, first, next_design, path, summary)
    masks, silhouette_hash = camera_shape_groups(data, first, next_design)
    response = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'parent_lock_sha256': sha256(location),
                'verified_ledger_sha256': sha256(path), 'verified_development_images': total, 'test_evaluations': 0,
                'repeated_second_stage_oof': repeated, 'robustness_development_by_specimen': remove_outliers(data, first, next_design),
                'development_silhouette_controls': masks, 'silhouette_sha256': silhouette_hash,
                'previous_exploratory_comparison': compare_previous_development(data, next_design),
                'interpretation': 'The upstream frozen predictions and the selected configuration are unchanged. '
                                  'Only the correction coefficients and training-prediction cutoffs are refit within each allocation.'}
    atomic_json(tail.OUTPUT / 'stress-results.json', response)
    print({k: {arm: (v['overall'], v['folds_improved']) for arm, v in out.items()} for k, out in repeated.items()}, flush=True)
    print(response['robustness_development_by_specimen'], masks, flush=True)


if __name__ == '__main__':
    run()
