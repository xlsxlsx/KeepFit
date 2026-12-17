"""Replay first-photo identities, the extra-photo decision, and all view-fusion scores."""

import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256


ROOT = Path('research/portionnet')
MULTI = ROOT / 'metafood3d-v2-phase11-multiview-v1'
SELECT = ROOT / 'metafood3d-v2-phase11-selective-view-v1'
PHASE6 = ROOT / 'metafood3d-v2-phase6-tail-portion-gate-v1/volume-only-predictions.csv'
OUTPUT = ROOT / 'metafood3d-v2-phase11-verification-v1' / 'views.json'
MANIFEST = Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')


def ledger_points(file, expected):
    predictions = {}
    with file.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = row['object_id'], row['rgb_member']
            if key not in expected or key in predictions:
                raise ValueError('Unexpected or duplicate first photo identity.')
            np.testing.assert_array_equal([float(row['true_volume_ml']), float(row['true_energy_kcal'])], expected[key])
            predictions[key] = float(row['volume_ml']), float(row['energy_kcal'])
    if predictions.keys() != expected.keys():
        raise ValueError('A first-photo identity is missing.')
    panel = np.asarray([predictions[key] for key in expected]).reshape(-1, 20, 2)
    if not np.isfinite(panel).all() or (panel < 0.).any():
        raise ValueError('Negative or nonfinite quantity.')
    return panel


def qualified(folder, file_hash_key):
    data = read_json(folder / 'results.json')
    if data['test_evaluations'] != 0 or data['training_lock_sha256'] != sha256(folder / 'training-lock.json'):
        raise ValueError('Training lock or historical score changed.')
    if data[file_hash_key] != sha256(folder / ('predictions.npz' if folder == MULTI else 'selection-ledger.csv')):
        raise ValueError('The saved evaluation changed.')
    return data


def run():
    manifest = read_json(MANIFEST)
    records = [x for x in manifest['objects'] if x['split'] in ('train', 'val')]
    dev_ids = np.flatnonzero([x['split'] == 'val' for x in records])
    dev = [records[i] for i in dev_ids]
    training = np.array([x['targets'] for x in records if x['split'] == 'train'], dtype=np.float32).astype(float)
    truth = np.array([x['targets'] for x in dev], dtype=np.float32).astype(float)
    expected = {(x['object_id'], img): y for x, y in zip(dev, truth, strict=True) for img in x['views']}
    if (len(training), len(dev), len(expected)) != (456, 51, 1020):
        raise ValueError('The original data split changed.')
    source = ledger_points(PHASE6, expected)
    multi = qualified(MULTI, 'prediction_archive_sha256')
    selected = multi['selected']
    rule = read_json(MULTI / 'training-lock.json')['selected']
    target = np.array([x['first_view'] for x in dev])[:, None] + np.arange(20)
    with np.load(MULTI / 'predictions.npz', allow_pickle=False) as ar:
        np.testing.assert_array_equal(ar['objects'], dev_ids)
        np.testing.assert_array_equal(ar['views'], target)
        np.testing.assert_array_equal(ar['single'], source)
        two = ar[selected]
        np.testing.assert_array_equal(two, .5 * (source + np.roll(source, -rule['frame_offset'], axis=1)))
        panels = {k: ar[k] for k in multi['results']}
    pair_map = {(x['object_id'], view): x['views'][(j + rule['frame_offset']) % 20]
                for x in dev for j, view in enumerate(x['views'])}
    pair_ledger = MULTI / 'locked-paired-rgb.csv'
    if multi['results'][selected]['all_pair_ids_sha256'] != sha256(pair_ledger):
        raise ValueError('The two actual image identities changed.')
    with pair_ledger.open(encoding='utf-8', newline='') as f:
        saved = {(x['object_id'], x['first_rgb']): x['second_rgb'] for x in csv.DictReader(f)}
    if saved != pair_map or multi['results'][selected]['ledger_sha256'] != sha256(MULTI / 'locked-two-view-predictions.csv'):
        raise ValueError('The paired camera identity does not agree with the training lock.')
    np.testing.assert_array_equal(ledger_points(MULTI / 'locked-two-view-predictions.csv', expected), two)

    selective = qualified(SELECT, 'selection_ledger_sha256')
    with (SELECT / 'selection-ledger.csv').open(encoding='utf-8', newline='') as f:
        flags = {(x['object_id'], x['first_rgb']): x for x in csv.DictReader(f)}
    denom = training.mean(0)
    draw = np.random.default_rng(7).integers(0, len(dev), size=(10000, len(dev)))
    score_two = (np.abs(two - truth[:, None]) / denom).mean((1, 2)) * 100.

    def verify_prediction(predicted, evidence):
        loss = (np.abs(predicted - truth[:, None]) / denom).mean((1, 2)) * 100.
        np.testing.assert_allclose(loss.mean(), 100. * evidence['metrics']['selection_score'], rtol=0., atol=1.e-10)
        gap = loss - score_two
        return {'composite_pct': float(loss.mean()), 'absolute_ci95_pct': np.quantile(loss[draw].mean(1), (.025, .975)).tolist(),
                'delta_vs_always_two_pp': float(gap.mean()), 'paired_ci95_vs_always_two_pp': np.quantile(gap[draw].mean(1), (.025, .975)).tolist()}

    verified_selective = {}
    for k, v in selective['results'].items():
        if k.startswith('always'):
            continue
        picked = np.array([int(flags[key][f'request_budget_{k}']) for key in expected], dtype=bool).reshape(-1, 20)
        if v['second_photo_count'] != int(picked.sum()):
            raise ValueError('The request count differs from the first-image flag ledger.')
        path = SELECT / f'budget-{k}.csv'
        if v['ledger_sha256'] != sha256(path):
            raise ValueError('The adjusted single/double predictions differ from their signed ledger.')
        prediction = ledger_points(path, expected)
        np.testing.assert_array_equal(prediction, np.where(picked[..., None], two, source))
        verified_selective[k] = {**verify_prediction(prediction, v), 'second_photo_count': int(picked.sum())}
    results = {k: verify_prediction(v, multi['results'][k]) for k, v in panels.items()}
    atomic_json(OUTPUT, {'dataset': manifest['fingerprint'], 'evaluations_per_condition': len(expected), 'test_evaluations': 0,
                         'selected_two_view_rule': rule, 'multiview': results, 'selective': verified_selective})
    print(f'Replayed {len(results)} full-image panels and {len(verified_selective)} selective panels × {len(expected)} rows.')


if __name__ == '__main__':
    run()
