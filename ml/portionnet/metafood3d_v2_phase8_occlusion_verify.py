"""Independently replay each original RGB and its exact cut-image predictions."""

import csv

import numpy as np

from . import metafood3d_v2_phase8_occlusion as experiment
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, VIEWS


def read_ledger(data):
    path = experiment.OUTPUT / 'paired-cut-predictions.csv'
    stamp = read_json(experiment.OUTPUT / 'results.json')
    if (stamp['ledger_sha256'] != sha256(path) or stamp['dataset'] != data.fingerprint
            or stamp['source_sha256'] != sha256(experiment.__file__) or stamp['test_evaluations'] != 0):
        raise ValueError('The original signed occlusion ledger changed.')
    expected = {(data.objects[obj]['object_id'], view): (i, j)
                for i, obj in enumerate(data.val) for j, view in enumerate(data.objects[obj]['views'])}
    all_forms = ('full', *experiment.FORMS)
    out = {(key, form): np.full((len(data.val), VIEWS, 2), np.nan)
           for key in experiment.CONFIGS for form in all_forms}
    counts = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['object_id'], row['rgb_member']
            i, j = expected[key]
            label = np.asarray([float(row[k]) for k in ('truth_ml', 'truth_kcal')])
            np.testing.assert_array_equal(label, data.targets[data.val[i]])
            pred = out[row['model'], row['condition']]
            if np.isfinite(pred[i, j]).any():
                raise ValueError(f'Duplicate method and original RGB: {row["model"]}, {row["condition"]}, {key}.')
            pred[i, j] = [float(row[k]) for k in ('volume_ml', 'energy_kcal')]
            total, left, right = (int(row[f'foreground_{k}_pixels']) for k in ('full', 'left', 'right'))
            if left != total // 2 or left + right != total or counts.setdefault(key, (total, left, right)) != (total, left, right):
                raise ValueError(f'The two masks are not complementary equal-pixel halves: {key}.')
    if not all(np.isfinite(v).all() and (v >= 0).all() for v in out.values()):
        raise ValueError('The paired ledger is incomplete or has invalid predictions.')
    return out, stamp, len(expected)


def show_stats(out, stamp, truth):
    df = np.random.default_rng(7).integers(len(truth), size=(3000, len(truth)))
    values = {}
    for model in experiment.CONFIGS:
        table = stamp['results'][model]['condition']
        full = out[model, 'full']
        entries = {}
        for form in ('full', *experiment.FORMS):
            p = out[model, form]
            unchanged = np.abs(p - truth)
            nominal = np.abs(p - .5 * truth)
            difference = (unchanged - np.abs(full - truth)).mean(1)
            np.testing.assert_allclose(unchanged.mean((0, 1)), table[form]['mae_same_object_ml_kcal'], rtol=0, atol=1e-9)
            np.testing.assert_allclose(nominal.mean((0, 1)), table[form]['mae_hypothetical_half_ml_kcal'], rtol=0, atol=1e-9)
            entries[form] = {'changed_inputs': int(np.any(p != full, axis=-1).sum()),
                             'same_object_mae_delta_ci95_ml_kcal': np.quantile(difference[df].mean(1), (.025, .975), axis=0).T.tolist(),
                             'fraction_within_10_percent_of_half_of_full_prediction': ((p >= .45 * full) & (p <= .55 * full)).mean((0, 1)).tolist()}
        for condition, forms in (('pair_without_framing', ('left', 'right')), ('pair_with_framing', ('left-reframed', 'right-reframed'))):
            left, right = (out[model, name] for name in forms)
            paired_sum = (left + right) / full.clip(.001)
            baseline = stamp['results'][model][condition]['two_halves_sum_relative_to_uncut_prediction_median']
            np.testing.assert_allclose(np.median(paired_sum, axis=(0, 1)), baseline, rtol=0, atol=1e-9)
            entries[condition] = {'fraction_of_pair_sums_within_10_percent_of_full_prediction':
                                  ((paired_sum >= .9) & (paired_sum <= 1.1)).mean((0, 1)).tolist()}
        values[model] = entries
    return values


def run():
    data = Development.load(experiment.uni.common.PREPARED)
    out, stamp, count = read_ledger(data)
    if (len(data.train), len(data.val), count) != (456, 51, 1020):
        raise ValueError('The development split changed.')
    truth = data.targets[data.val, None]
    validated = show_stats(out, stamp, truth)
    atomic_json(experiment.OUTPUT / 'verification.json', {'dataset': data.fingerprint, 'verified_rows': count * len(out),
                'views_per_condition': count, 'ledger_sha256': stamp['ledger_sha256'], 'both_interpretations_replayed': True,
                'matched_half_foreground_identities': True, 'bootstrap_objects': len(data.val), 'test_evaluations': 0,
                'statistics': validated})
    print(f'Independently verified {count * len(out)} original-frame/model/withheld-foreground predictions.', flush=True)


if __name__ == '__main__':
    run()
