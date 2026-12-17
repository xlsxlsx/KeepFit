"""Check Phase 7 original RGB ledgers, invariant kcal outputs, and object-level sensitivity."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256


ROOT = Path('research/portionnet')
MANIFEST = Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')
PHASE5 = ROOT / 'metafood3d-v2-phase5-unidepth-v1/locked-predictions.csv'
PHASE6 = ROOT / 'metafood3d-v2-phase6-tail-portion-gate-v1/volume-only-predictions.csv'
OUTPUT = ROOT / 'metafood3d-v2-phase7-verification-v1'
PANEL = {'depth-consensus': ('results', 'metrics'), 'depth-relative': ('results', 'metrics'),
         'gate': ('results', 'metrics'), 'gate-extension': ('results', 'metrics'),
         'size-consensus': ('variants', 'candidate'), 'size-donors': ('variants', 'candidate'),
         'scale-pairs': (None, 'candidate'), 'signed-volume': (None, 'candidate')}


def read_ledger(path, expected):
    predictions = {}
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = row['object_id'], row['rgb_member']
            if key in predictions or key not in expected:
                raise ValueError(f'Unexpected original RGB identity at {path}: {key}.')
            volume, heat = float(row['volume_ml']), float(row['energy_kcal'])
            truth = [float(row['true_volume_ml']), float(row['true_energy_kcal'])]
            np.testing.assert_array_equal(truth, expected[key])
            if not np.isfinite([volume, heat]).all() or min(volume, heat) < 0.:
                raise ValueError(f'Invalid volume or heat at {path}: {key}.')
            predictions[key] = volume, heat
    if predictions.keys() != expected.keys():
        raise ValueError(f'The original 1,020 single RGB images are required at {path}.')
    return np.asarray([predictions[key] for key in expected]).reshape(-1, 20, 2)


def summarize(before, after, truth, names, low, high, normalization, draws):
    error_before, error_after = (np.abs(p - truth[:, None, :]) for p in (before, after))
    difference = (error_after - error_before)[..., 0]
    per_object = difference.mean(1)
    score = (error_after.mean((0, 1)) / normalization).mean()
    volume_ci = np.quantile(per_object[draws].mean(1), (.025, .975))
    best = int(np.argmin(per_object))
    masks = {'above_class_volume_max': truth[:, 0] > high, 'below_class_volume_min': truth[:, 0] < low,
             'within_class_volume_range': (truth[:, 0] >= low) & (truth[:, 0] <= high),
             'actual_at_least_1000_ml': truth[:, 0] >= 1000.}
    groups = {}
    for name, mask in masks.items():
        values = after[mask, :, 0]
        groups[name] = {'objects': int(mask.sum()), 'baseline_mae_ml': float(error_before[mask, :, 0].mean()),
                        'volume_mae_ml': float(error_after[mask, :, 0].mean()),
                        'changed_images': int(np.count_nonzero(values != before[mask, :, 0]))}
    changed = after[..., 0] != before[..., 0]
    mape = (error_after[..., 0] / truth[:, 0, None]).mean() * 100.
    return {'score': float(score), 'volume_mae_ml': float(error_after[..., 0].mean()),
            'energy_mae_kcal': float(error_after[..., 1].mean()), 'volume_mape_pct': float(mape),
            'paired_volume_delta_ml': float(per_object.mean()), 'paired_volume_ci95_ml': volume_ci.tolist(),
            'paired_composite_delta_pp': float(per_object.mean() / normalization[0] * 50.),
            'paired_composite_ci95_pp': (volume_ci / normalization[0] * 50.).tolist(),
            'volumes_edited': int(changed.sum()), 'edited_up': int((after[..., 0] > before[..., 0]).sum()),
            'edited_down': int((after[..., 0] < before[..., 0]).sum()),
            'edited_helped': int((difference < 0).sum()), 'edited_hurt': int((difference > 0).sum()),
            'object_mae_improved': int((per_object < 0).sum()), 'object_mae_worsened': int((per_object > 0).sum()),
            'groups': groups, 'largest_gain': {'object_id': names[best], 'volume_delta_ml': float(per_object[best]),
                                               'volume_delta_without_object_ml': float(np.delete(per_object, best).mean())},
            'per_object_volume_deltas': dict(zip(names, per_object.tolist(), strict=True))}


def run(plot):
    data = read_json(MANIFEST)
    train, dev = ([row for row in data['objects'] if row['split'] == name] for name in ('train', 'val'))
    y_train, y = (np.asarray([row['targets'] for row in group], dtype=np.float32).astype(np.float64) for group in (train, dev))
    normalization = y_train.mean(0)
    expected = {(row['object_id'], view): truth for row, truth in zip(dev, y, strict=True) for view in row['views']}
    if (len(train), len(dev), len(expected)) != (456, 51, 1020) or (y[:, 0] <= 0).any():
        raise ValueError('The original benchmark cohort changed.')
    phase5, phase6 = (read_ledger(path, expected) for path in (PHASE5, PHASE6))
    np.testing.assert_array_equal(phase5[..., 1], phase6[..., 1])
    training_classes = np.asarray([x['class_name'] for x in train])
    peers = [y_train[training_classes == x['class_name'], 0] for x in dev]
    low, high = (np.asarray([operation(v) for v in peers]) for operation in (np.min, np.max))
    ids = [row['object_id'] for row in dev]
    draws = np.random.default_rng(7).integers(len(dev), size=(10000, len(dev)))
    scores = {'phase5-unidepth': summarize(phase6, phase5, y, ids, low, high, normalization, draws),
              'phase6-volume-only': summarize(phase6, phase6, y, ids, low, high, normalization, draws)}
    for name, (registry, content) in PANEL.items():
        directory = ROOT / f'metafood3d-v2-phase7-{name}-v1'
        result = read_json(directory / 'results.json')
        if result['test_evaluations'] != 0:
            raise ValueError('Phase 7 documents only the original development score.')
        lock_digest = result.get('training_lock_sha256', result.get('lock_sha256'))
        if lock_digest != sha256(directory / 'training-lock.json'):
            raise ValueError(f'The training lock changed for {name}.')
        variants = {'default': result} if registry is None else result[registry]
        for key, record in variants.items():
            ledger = directory / ('locked-predictions.csv' if registry is None else f'{key}-predictions.csv')
            if record['ledger_sha256'] != sha256(ledger):
                raise ValueError(f'The prediction ledger changed at {ledger}.')
            prediction = read_ledger(ledger, expected)
            np.testing.assert_array_equal(prediction[..., 1], phase6[..., 1])
            stats = summarize(phase6, prediction, y, ids, low, high, normalization, draws)
            np.testing.assert_allclose(stats['score'], record[content]['selection_score'], rtol=0., atol=1e-12)
            scores[name if registry is None else f'{name}/{key}'] = {**stats, 'ledger_sha256': record['ledger_sha256']}

    gain = np.abs(phase5[..., 0] - y[:, 0, None]) - np.abs(phase6[..., 0] - y[:, 0, None])
    oracle = phase5.copy()
    oracle[..., 0] = np.where(gain > 0., phase6[..., 0], phase5[..., 0])
    result = {'dataset': data['fingerprint'], 'normalization_ml_kcal': normalization.tolist(),
              'development_images': len(expected), 'development_objects': len(dev), 'paired_object_bootstrap_draws': len(draws),
              'unchanged_energy_all_ledgers': True, 'test_evaluations': 0, 'variants': scores,
              'lowest_observed': min(scores, key=lambda key: scores[key]['score']),
              'phase6_edits': {'help': int((gain > 0).sum()), 'hurt': int((gain < 0).sum()),
                               'oracle_volume_mae_ml': float(np.abs(oracle[..., 0] - y[:, 0, None]).mean())}}
    if plot:
        draw_plot(scores['gate-extension/scale-rescue'])
    atomic_json(OUTPUT / 'verification.json', result)
    print(f"Verified {len(scores)} x {len(expected)} rows and every kcal prediction. Lowest observed: {result['lowest_observed']}.")


def draw_plot(preferred):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    ranking = sorted(preferred['per_object_volume_deltas'].items(), key=lambda item: abs(item[1]), reverse=True)
    shown = ranking[:9] + [('All other specimens (sum)', sum(v for _, v in ranking[9:]))]
    names = [name.split('/')[0].replace('_', ' ') for name, _ in shown]
    volume = [value for _, value in shown]
    fig, ax = plt.subplots(figsize=(7.9, 4.4), layout='constrained')
    ax.barh(names, volume, color=['#137e82' if v < 0 else '#c46432' for v in volume], height=.67)
    ax.axvline(0, color='#394651', lw=.8)
    ax.invert_yaxis()
    ax.set_xlabel('Change in volume MAE vs. Phase 6 (mL)')
    ax.set_title('Most of the observed gain came from one specimen', loc='left', weight='bold')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.grid(axis='x', alpha=.18)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / 'volume-gain-by-specimen.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', action='store_true')
    run(parser.parse_args().plot)
