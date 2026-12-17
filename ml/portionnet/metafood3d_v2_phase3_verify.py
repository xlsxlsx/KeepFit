"""Independently replay Phase 3 development ledgers and check historical replay coverage."""

import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_phase3_nested_readout import OUTPUT as NESTED
from .metafood3d_v2_phase3_view_kernel import ANCHOR, strong_reference
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS
from .validate_collection import validate


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-phase3-verification-v1' / 'verification.json'
SOURCES = {
    'phase2_baseline': (ANCHOR, ANCHOR.parent / 'positive-gate-results.json', 'prediction_ledger_sha256'),
    'closed_mesh': (ROOT / 'metafood3d-v2-phase3-closed-mesh-v1/locked-closed-mesh.csv',
                    ROOT / 'metafood3d-v2-phase3-closed-mesh-v1/results.json', 'prediction_ledger_sha256'),
    'local_patch_mean': (ROOT / 'metafood3d-v2-phase3-patch-distribution-v1/locked-predictions.csv',
                         ROOT / 'metafood3d-v2-phase3-patch-distribution-v1/results.json', 'prediction_sha256'),
}


def replay(path, expected, scale):
    errors = []
    visited = set()
    with path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            key = row['object_id'], row['rgb_member']
            if key in visited or key not in expected:
                raise ValueError(f'Unexpected RGB identity {key}.')
            visited.add(key)
            claimed = np.array([float(row[name]) for name in ('true_volume_ml', 'true_energy_kcal')])
            np.testing.assert_array_equal(claimed, expected[key])
            forecast = np.array([float(row[name]) for name in ('volume_ml', 'energy_kcal')])
            if not np.isfinite(forecast).all() or (forecast < 0).any():
                raise ValueError(f'Invalid prediction for {key}.')
            errors.append(np.abs(forecast - claimed))
    if visited != expected.keys():
        raise ValueError('A development ledger missed original RGB identities.')
    average = np.mean(errors, axis=0)
    return {'volume_mae_ml': float(average[0]), 'energy_mae_kcal': float(average[1]),
            'normalized_mae': float((average / scale).mean()), 'images': len(visited), 'sha256': sha256(path)}


def nested_gate(data, scale):
    signed = read_json(NESTED / 'results.json')
    archive = NESTED / 'nested-oof.npz'
    if signed['prediction_sha256'] != sha256(archive) or signed['plan_sha256'] != sha256(NESTED / 'plan.json'):
        raise ValueError('The nested prediction archive changed.')
    held_groups = []
    for row, (fit, held) in zip(signed['folds'], data.folds(7), strict=True):
        np.testing.assert_array_equal(row['outer_fit_ids'], fit)
        np.testing.assert_array_equal(row['outer_held_ids'], held)
        inner_cover = []
        for fold in row['inner_folds']:
            known, query = fold['fit_ids'], fold['held_ids']
            if set(known) & set(query) or set(known) | set(query) != set(fit):
                raise ValueError('Nested folds contain missing, repeated or outer-held objects.')
            inner_cover.extend(query)
        np.testing.assert_array_equal(np.sort(inner_cover), fit)
        held_groups.append(np.searchsorted(data.train, held))
    anchor, slots, energy, _ = strong_reference(data)
    with np.load(archive, allow_pickle=False) as values:
        np.testing.assert_array_equal(values['ids'], data.train)
        np.testing.assert_array_equal(values['frames'], data.view_indices[data.train])
        baseline, proposal = values['pooled'], values['nested']
    truth = data.targets[data.train, None, :]
    for key, pred in (('pooled', baseline), ('nested', proposal)):
        np.testing.assert_allclose((np.abs(pred - truth).mean((0, 1)) / scale).mean(), signed[f'{key}_normalized_mae'], rtol=1e-12)
    drift = np.clip(np.log1p(proposal) - np.log1p(baseline), -.5, .5)
    energy_delta = drift[np.arange(len(data.train))[:, None], slots, 1]
    grid = []
    for strength in (.125, .25, .5, .75, 1.):
        row = {'strength': strength}
        for key, prediction, shift, target in (('strong_20_views', anchor, drift, truth),
                                              ('strong_energy_3_views', energy, energy_delta, truth[..., 1])):
            adjusted = np.expm1(np.log1p(prediction) + strength * shift).clip(0.)
            delta = (np.abs(adjusted - target) - np.abs(prediction - target)).mean(1)
            by_fold = np.stack([delta[group].mean(0) for group in held_groups])
            row[key] = {'mae_change': delta.mean(0).tolist(), 'fold_wins': (by_fold < 0.).sum(0).tolist()}
        grid.append(row)
    return {'independent_outer_groups_checked': len(held_groups), 'inner_groups_checked': 4 * len(held_groups),
            'transfer_oof': grid, 'selected_strength': [0., 0.], 'development_evaluations': 0}


def run():
    data = Development.load(PREPARED)
    index = read_json(PREPARED / 'dataset.json')
    training = [row for row in index['objects'] if row['split'] == 'train']
    development = [row for row in index['objects'] if row['split'] == 'val']
    historical = [row for row in index['objects'] if row['split'] == 'test']
    scale = np.mean(np.asarray([row['targets'] for row in training], dtype=np.float32).astype(np.float64), axis=0)
    expected = {(row['object_id'], image): np.asarray(row['targets'], dtype=np.float32).astype(np.float64)
                for row in development for image in row['views']}
    if (len(training), len(development), len(historical), len(expected)) != (456, 51, 127, 1020):
        raise ValueError('Original dataset identity or cardinality changed.')
    scores = {}
    for name, (path, results, hash_field) in SOURCES.items():
        declared = read_json(results)
        computed = replay(path, expected, scale)
        if declared[hash_field] != computed['sha256'] or declared['test_evaluations'] != 0:
            raise ValueError(f'Ledger provenance changed: {name}')
        scores[name] = computed
    dino = read_json(ROOT / 'metafood3d-v2-dino-large-v1/dinov2-large-features.json')['inputs']
    moge = read_json(ROOT / 'metafood3d-v2-moge3-dense-v1/feature-summary.json')
    depthpro_folder = ROOT / 'metafood3d-v2-seed7-depthpro-features-v1'
    historic_frames = sum(len(row['views']) for row in historical)
    raw_frames = len(np.load(PREPARED / 'rgb.npy', mmap_mode='r', allow_pickle=False))
    if raw_frames != (len(training) + len(development)) * VIEWS + historic_frames:
        raise ValueError('The prepared archive no longer has all historical raw RGBs.')
    history_ledger = ROOT / 'metafood3d-v2-mesh-scale-v1/single-rgb-predictions.csv'
    with history_ledger.open(encoding='utf-8', newline='') as handle:
        archived = {row['object_id'] for row in csv.DictReader(handle) if row['split'] != 'development'}
    best_name = min(scores, key=lambda name: scores[name]['normalized_mae'])
    result = {'dataset': data.fingerprint, 'fixed_denominators_ml_kcal': scale.tolist(), 'development_scores': scores,
              'best_candidate': best_name, 'at_or_below_25_percent': scores[best_name]['normalized_mae'] <= .25,
              'nested_gate': nested_gate(data, scale), 'independent_collection': validate(ROOT / 'data-readiness-20261117/collection'),
              'historical_replay_preflight': {'historical_objects': len(historical), 'historical_raw_rgb_frames': historic_frames,
                  'current_dino_large_historical_features_in_archive': dino['test_views'],
                  'current_moge_historical_features_in_archive': moge['test_images'],
                  'depthpro_historical_feature_archive_exists': (depthpro_folder / 'test-features.npz').is_file(),
                  'older_mesh_ledger_non_development_objects': len(archived), 'full_recipe_historical_scores': 0}}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTPUT, result)
    print(f'Verified {len(scores)} × {len(expected)} rows. Best {scores[best_name]["normalized_mae"]:.8%}.', flush=True)


if __name__ == '__main__':
    run()
