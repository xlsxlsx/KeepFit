"""Fully nested audit of a lightweight fixed-feature single-image regression recipe."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase3_view_kernel as view
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = common.ROOT / 'metafood3d-v2-phase3-nested-readout-v1'
SHRINKAGES = (0., .5, 1.)
FRACTIONS = (.25, .5, .75, 1.)


def subfolds(data, ids):
    rng = np.random.default_rng(common.SEED)
    parts = [[] for _ in range(4)]
    cursor = 0
    for label in np.unique(data.classes[ids]):
        for i in rng.permutation(ids[data.classes[ids] == label]):
            parts[cursor % len(parts)].append(i)
            cursor += 1
    return [(np.setdiff1d(ids, held), np.asarray(held)) for held in parts]


def fit_rules(panels, truth):
    """Fit blend and additive physical offset using only predictions held within this training set."""
    base = panels['pooled']
    rules = []
    for t in (0, 1):
        options = [('pooled', 0.)] + [(arm, w) for arm in view.ARMS[1:] for w in FRACTIONS]
        ranking = []
        for arm, w in options:
            blend = ((1 - w) * base + w * panels[arm])[..., t]
            full_adjustment = (truth[:, None, t] - blend).ravel()
            for shrink in SHRINKAGES:
                offset = float(shrink * np.median(full_adjustment))
                shifted = (blend + offset).clip(0.)
                mae = float(np.abs(shifted - truth[:, None, t]).mean())
                ranking.append({'arm': arm, 'fraction': w, 'offset': offset, 'offset_shrinkage': shrink, 'inner_mae': mae})
        rules.append(min(ranking, key=lambda item: item['inner_mae']))
    return rules


def apply_rules(predictions, rules):
    out = predictions['pooled'].copy()
    for t, rule in enumerate(rules):
        w = rule['fraction']
        out[..., t] = ((1. - w) * out[..., t] + w * predictions[rule['arm']][..., t] + rule['offset']).clip(0.)
    return out


def run():
    data = Development.load(common.PREPARED)
    features, outline, rgb_sha = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    device = torch.device('cuda')
    bank = features, outline, geometry
    OUTPUT.mkdir(parents=True, exist_ok=False)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'source_sha256': sha256(__file__),
            'base_implementation_sha256': sha256(view.__file__), 'rgb_sha256': rgb_sha,
            'outline_sha256': sha256(common.FOREGROUND), 'geometry_sha256': stamp['features_sha256'],
            'images_per_prediction': 1, 'folds': [5, 4], 'development_evaluations': 0,
            'test_evaluations': 0, 'fractions': FRACTIONS, 'median_offset_shrinkages': SHRINKAGES}
    atomic_json(OUTPUT / 'plan.json', plan)
    rows = (len(data.train), VIEWS, 2)
    control, candidate = np.full(rows, np.nan), np.full(rows, np.nan)
    proof = []
    for outer, (fit, held) in enumerate(data.folds(common.SEED), 1):
        inner_oof = {name: np.full((len(fit), VIEWS, 2), np.nan) for name in view.ARMS}
        coverage = []
        for nested_fit, nested_held in subfolds(data, fit):
            if np.intersect1d(np.r_[nested_fit, nested_held], held).size:
                raise ValueError('Outer-held labels or specimen pixels leaked into the inner selection.')
            panels = view.predict(data, bank, nested_fit, nested_held, device)
            indices = np.searchsorted(fit, nested_held)
            for name, values in panels.items():
                inner_oof[name][indices] = values
            coverage.append({'fit_ids': nested_fit.tolist(), 'held_ids': nested_held.tolist()})
        if not all(np.isfinite(v).all() for v in inner_oof.values()):
            raise ValueError('Inner OOF did not score the entire outer fitting cohort.')
        rules = fit_rules(inner_oof, data.targets[fit])
        outer_predictions = view.predict(data, bank, fit, held, device)
        within_full_training = np.searchsorted(data.train, held)
        control[within_full_training] = outer_predictions['pooled']
        candidate[within_full_training] = apply_rules(outer_predictions, rules)
        proof.append({'outer_fit_ids': fit.tolist(), 'outer_held_ids': held.tolist(), 'inner_folds': coverage, 'rules': rules})
        print(f'Nested outer fold {outer}/5 complete.', flush=True)
    if not np.isfinite(control).all() or not np.isfinite(candidate).all():
        raise ValueError('Outer OOF coverage is incomplete.')
    y = data.targets[data.train, None].astype(np.float64)
    scale = y[:, 0].mean(0)
    before = np.abs(control - y).mean(1)
    after = np.abs(candidate - y).mean(1)
    delta = after - before
    sample = np.random.default_rng(common.SEED).integers(0, len(delta), (10000, len(delta)))
    interval = np.quantile((delta / scale).mean(1)[sample].mean(1) * 100., (.025, .975))
    source = OUTPUT / 'nested-oof.npz'
    np.savez_compressed(source, ids=data.train, frames=data.view_indices[data.train], pooled=control, nested=candidate)
    result = {'plan_sha256': sha256(OUTPUT / 'plan.json'), 'prediction_sha256': sha256(source),
              'images': len(data.train) * VIEWS, 'objects': len(data.train),
              'pooled_mae_ml_kcal': before.mean(0).tolist(), 'nested_mae_ml_kcal': after.mean(0).tolist(),
              'pooled_normalized_mae': float((before.mean(0) / scale).mean()),
              'nested_normalized_mae': float((after.mean(0) / scale).mean()),
              'paired_95_ci_percentage_points': interval.tolist(), 'folds': proof,
              'development_evaluations': 0, 'test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', result)
    print(f"Nested OOF: {result['pooled_normalized_mae']:.6%} → {result['nested_normalized_mae']:.6%}.", flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    run()
