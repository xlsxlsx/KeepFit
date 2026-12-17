"""Recompute interval fusion over a dense error grid and specimen-wise measurement errors."""

import numpy as np
import torch

from . import metafood3d_v2_selective_volume_bounds as control
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


def estimate(anchor, truth, active, tolerance, use_energy, style):
    delta = np.linspace(-tolerance, tolerance, 401)
    measured = (1. + delta[:, None]) * truth[None, :, 0]
    p = np.stack([control.adjusted(anchor, reading, active, tolerance, use_energy, style) for reading in measured])
    error = np.abs(p - truth[None, :, None])
    return delta, error


def describe(delta, error, base, scale, old_error, picks):
    half = 100 * ((error - old_error[None]) / scale).mean(-1).mean(-1)
    all_errors = base + half.mean(-1)
    worst = int(all_errors.argmax())
    by_object = (error - old_error[None]).mean(2)
    rows = np.arange(len(picks.T))[None, :]
    simulated = base + 100 * (by_object[picks, rows] / scale).mean((1, 2))
    stress = base + half.max(0).mean()
    return {'exact_composite_pct': float(all_errors[len(delta) // 2]),
            'worst_shared_bias': float(delta[worst]), 'worst_shared_bias_composite_pct': float(all_errors[worst]),
            'worst_per_specimen_bias_composite_pct': float(stress),
            'random_per_specimen_composite_pct_quantiles': np.quantile(simulated, (.05, .5, .95)).tolist(),
            'grid_points_with_any_extra_volume_error': int((error[..., 0] - old_error[None, ..., 0] > 1.e-9).any((1, 2)).sum()),
            'view_count_with_any_possible_in_bounds_volume_worsening': int((error[..., 0] - old_error[None, ..., 0] > 1.e-9).any(0).sum()),
            'worst_possible_energy_mae_with_independent_biases': float(old_error[..., 1].mean() + by_object[..., 1].max(0).mean())}


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    lock_path = control.OUTPUT / 'training-lock.json'
    lock = read_json(lock_path)
    old = read_json(control.OUTPUT / 'results.json')
    if (lock['dataset'] != data.fingerprint or old['training_lock_sha256'] != sha256(lock_path)
            or lock['source_sha256'] != sha256(control.__file__)):
        raise ValueError('Tolerance choices must replay the measurement trial unchanged.')
    anchor, _, risk, _, proof = control.prior.observed(data, lock['inputs'])
    if proof != old['dev_inputs']:
        raise ValueError('Measurement development provenance changed.')
    active = control.prior.triage.top(risk, lock['budget'])
    truth = data.targets[data.val].astype(np.float64)
    scale = data.targets[data.train].mean(0, dtype=np.float64)
    abs_error = np.abs(anchor - truth[:, None])
    composite = float(100 * (abs_error / scale).mean())
    rng = np.random.default_rng(71)
    offsets = rng.integers(401, size=(4000, len(truth)))
    trials = {}
    volume_rank = control.prior.triage.top(anchor[..., 0], lock['budget'])
    simple = {}
    for tolerance in control.TOLERANCES:
        weight = lock['train_only_selection'][f'{tolerance:g}']['selected']['energy_part']
        for name, adjust_kcal, style in [('direct', .5, 'measured'), ('half-blend', 0., 'half'),
                                         ('interval-volume', 0., 'interval'), ('interval-coupled', weight, 'interval')]:
            delta, error = estimate(anchor, truth, active, tolerance, adjust_kcal, style)
            row = describe(delta, error, composite, scale, abs_error, offsets)
            if style == 'interval' and row['view_count_with_any_possible_in_bounds_volume_worsening']:
                raise ValueError('Interval projection should preserve the volume error of every sample.')
            trials.setdefault(f'{tolerance:g}', {})[name] = row
            print(tolerance, name, row, flush=True)
        delta, error = estimate(anchor, truth, volume_rank, tolerance, weight, 'interval')
        simple[f'{tolerance:g}'] = describe(delta, error, composite, scale, abs_error, offsets)
        print(tolerance, 'rank-only-by-estimated-volume', simple[f'{tolerance:g}'], flush=True)
    atomic_json(control.OUTPUT / 'stress-results.json', {'dataset': data.fingerprint, 'lock_sha256': sha256(lock_path),
                'source_sha256': sha256(__file__), 'exact_same_view_budget': int(active.sum()),
                'phase6_composite_pct': composite, 'bias_grid_points': 401, 'independent_trials': len(offsets),
                'scenarios': trials, 'cheap_proxy_without_extra_risk_inputs': simple,
                'ranking_overlap_views': int((active & volume_rank).sum()), 'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
