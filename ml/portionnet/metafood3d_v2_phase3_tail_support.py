"""Test within-class allometric size extrapolation from training support."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase3_tail as tail
from . import metafood3d_v2_seed7_depthpro_compare as features
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = tail.OUTPUT / 'within-class-allometry'
MODES = ('within-class', 'outside-support', 'shared-within-class')
SHRINKAGE = 4.


def softmax(scores):
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    return weights / weights.sum(-1, keepdims=True)


def size_descriptor(outline, geometry):
    # Both areas scale with squared linear size at fixed depth and pose.
    return .75 * (outline[..., 0].astype(np.float64) + geometry[..., 19])


def supported_allometry(data, size, fit, held, posterior):
    categories = np.unique(data.classes[fit])
    target = np.log1p(data.targets[fit].astype(np.float64))
    per_object = np.median(size[fit], axis=1)
    center = np.empty(len(categories))
    top = np.empty(len(categories))
    label_center = np.empty((len(categories), 2))
    cov = np.empty_like(label_center)
    variance = np.empty_like(center)
    n = np.empty_like(center)
    for k, category in enumerate(categories):
        group = data.classes[fit] == category
        s, y = per_object[group], target[group]
        n[k] = len(s)
        center[k] = np.median(s)
        top[k] = np.max(s)
        label_center[k] = np.median(y, axis=0)
        centered_size = (s - center[k]).clip(-1.5, 1.5)
        cov[k] = centered_size @ (y - label_center[k]).clip(-2., 2.)
        variance[k] = centered_size @ centered_size
    # Use within-class variation only. Per-class shrinkage protects sparse categories.
    within = (cov.sum(0) / max(variance.sum(), .1)).clip(0., 1.5)
    prior = SHRINKAGE * max(variance.sum() / len(fit), .04)
    local = (cov + prior * within) / (variance + prior)[:, None]
    local = local.clip(0., 1.5)
    ordered = posterior[:, categories]
    if not np.allclose(ordered.sum(1), 1., atol=1.e-7, rtol=0.):
        raise ValueError('The category posterior assigns mass to unsupported training classes.')
    query = size[held].reshape(-1, 1)
    log_median = ordered @ label_center
    response = (query - center).clip(-1.25, 1.25)
    outside = (query > top + .15) & (n >= 3)
    delta = {'within-class': response[..., None] * local,
             'outside-support': response.clip(0.)[..., None] * local * outside[..., None],
             'shared-within-class': response[..., None] * within}
    readings = {'baseline': log_median}
    for name in MODES:
        readings[name] = log_median + np.einsum('nc,ncy->ny', ordered, delta[name])
    return {name: np.expm1(v.clip(0., 9.3)).reshape(len(held), VIEWS, 2) for name, v in readings.items()}, {
        'classes': categories.tolist(), 'training_support_counts': n.astype(int).tolist(),
        'pooled_exponents': within.tolist(), 'per_class_exponents': local.tolist(),
        'outside_posterior_mean': float(np.sum(ordered * outside, axis=1).mean())}


def forecast(data, bank, fit, held):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('Held objects cannot contribute category support or target slopes.')
    rgb, outline, geometry = bank
    kernel, cross = common.visual_kernel(rgb, fit, held)
    one_hot = np.eye(len(data.labels))[data.classes[fit]]
    fitted = np.linalg.solve(kernel.astype(np.float64) + .14 * np.eye(len(fit)), one_hot)
    class_scores = 12. * (cross @ fitted)
    class_scores[:, one_hot.sum(0) == 0] = -np.inf
    posterior = softmax(class_scores)
    return supported_allometry(data, size_descriptor(outline, geometry), fit, held, posterior)


def run(stage):
    data = Development.load(common.PREPARED)
    bank, inputs = features.inputs(data)
    views, strong, references = tail.references.strongest(data)
    folds = data.folds(common.SEED)
    source = Path(__file__)
    protocol = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
                'source_sha256': sha256(source), 'gate_source_sha256': sha256(Path(tail.__file__)),
                'inputs': inputs, 'references': references, 'modes': list(MODES), 'shrinkage': SHRINKAGE,
                'fit_ids': [fit.tolist() for fit, _ in folds], 'held_ids': [held.tolist() for _, held in folds],
                'measurements': 'single-image RGB silhouette and MoGe-3 projected area; training labels only'}
    plan = OUTPUT / 'plan.json'
    lock = OUTPUT / 'training-lock.json'
    cache = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        OUTPUT.mkdir(parents=True, exist_ok=True)
        if lock.exists():
            raise ValueError('The training-only choice is locked already.')
        atomic_json(plan, protocol)
        oof = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ('baseline', *MODES)}
        states = []
        for fit, held in folds:
            result, state = forecast(data, bank, fit, held)
            mask = np.searchsorted(data.train, held)
            for name, value in result.items():
                oof[name][mask] = value
            states.append(state)
        if not all(np.isfinite(v).all() for v in oof.values()):
            raise ValueError('Incomplete original image ledger.')
        selected, sweep, cohort = tail.choose(data, oof, views, strong, folds)
        np.savez_compressed(cache, ids=data.train, views=views, **oof)
        atomic_json(lock, {'plan_sha256': sha256(plan), 'oof_sha256': sha256(cache), 'selected': selected,
                           'stress_counts': cohort, 'sweep': sweep, 'states': states, 'development_evaluations': 0,
                           'train_metrics': {name: metrics(data, v, data.train) for name, v in oof.items()}})
        print(f'Allometry training lock {[(x["arm"], x["strength"]) for x in selected]}.', flush=True)
        return

    record = read_json(lock)
    if read_json(plan) != protocol or record['plan_sha256'] != sha256(plan) or record['oof_sha256'] != sha256(cache):
        raise ValueError('The allometry decision or inputs changed.')
    with np.load(cache, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['ids'], data.train)
        np.testing.assert_array_equal(saved['views'], views)
        oof = {k: saved[k] for k in ('baseline', *MODES)}
    selected, sweep, cohort = tail.choose(data, oof, views, strong, folds)
    if (selected, sweep, cohort) != (record['selected'], record['sweep'], record['stress_counts']):
        raise ValueError('Training qualification did not replay.')
    baseline = open_ledger(tail.ANCHOR, data)
    evaluate = any(r['strength'] for r in selected)
    result = {'dataset': data.fingerprint, 'seed': common.SEED, 'test_evaluations': 0, 'images_per_prediction': 1,
              'lock_sha256': sha256(lock), 'training_gate_replayed': True, 'selected': selected,
              'candidate_development_evaluations': int(evaluate), 'reference': tail.score(data, baseline, baseline)}
    if evaluate:
        reading, states = forecast(data, bank, data.train, data.val)
        candidate = baseline.copy()
        for j, row in enumerate(selected):
            if row['strength']:
                prediction = common.transfer(baseline, reading['baseline'], reading[row['arm']], row['strength'])
                candidate[..., j] = prediction[..., j]
        path = OUTPUT / 'locked-allometry.csv'
        save_predictions(path, data, candidate, data.val)
        restored = open_ledger(path, data)
        np.testing.assert_array_equal(restored, candidate)
        result['candidate'] = {'ledger_sha256': sha256(path), **tail.score(data, restored, baseline)}
        result['fit_states'] = states
    atomic_json(OUTPUT / 'results.json', result)
    print(f'Development composite {result.get("candidate", result["reference"])["metrics"]["selection_score"]:.8%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
