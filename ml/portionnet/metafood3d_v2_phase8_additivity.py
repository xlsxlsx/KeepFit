"""Learn measured additivity from pairs of two independently portioned food components."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_seed7_additive_compare as pairs
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-additivity-v1')
ARMS = ('original-only', 'absolute-pair-augmentation', 'additive-contrast')
PAIR_WEIGHT = .4


def object_folds(data, owners):
    assignment = np.full(len(data.objects), -1, dtype=int)
    for i, (_, held) in enumerate(data.folds(7)):
        assignment[held] = i
    assignment[owners[:, 1]] = assignment[owners[:, 0]]
    return [(data.train[assignment[data.train] != i], data.train[assignment[data.train] == i],
             np.flatnonzero(assignment[owners[:, 0]] != i), np.flatnonzero(assignment[owners[:, 0]] == i)) for i in range(5)]


def kernels(real, paired, fit, query, pair_fit, pair_query):
    gram, cross = 0., 0.
    for name, weight in zip(('crop', 'full', 'parts', 'outline', 'geometry'), (.5, .25, .25, .4, .3), strict=True):
        a, b = real[name], paired[name]
        tail = a.shape[-1]
        real_rows = a[fit].reshape(-1, tail)
        if name in ('outline', 'geometry'):
            q = np.quantile(real_rows, (.05, .5, .95), axis=0).astype(np.float32)
            scale = ((q[2] - q[0]) / 3.2897).clip(.025)

            def normalize(x):
                return ((x - q[1]) / scale).clip(-5., 5.)

            shape_fit = np.concatenate((np.median(normalize(a[fit]), axis=1), np.median(normalize(b[pair_fit]), axis=2).reshape(-1, tail)))
            shape_query = normalize(np.concatenate((a[query].reshape(-1, tail), b[pair_query].reshape(-1, tail))))
            fn = pairs.prior.virtual.geometry_kernel
        else:
            center = real_rows.mean(0)
            shape_fit = common.unit(np.concatenate((a[fit].mean(1), b[pair_fit].mean(2).reshape(-1, tail))) - center)
            shape_query = common.unit(np.concatenate((a[query].reshape(-1, tail), b[pair_query].reshape(-1, tail))) - center)
            fn = pairs.prior.rgb_kernel
        gram += weight * fn(shape_fit, shape_fit)
        cross += weight * fn(shape_query, shape_fit)
    return gram.astype(np.float64), cross.astype(np.float64)


def solve(gram, cross, labels, weights):
    system = gram.copy()
    system.flat[::len(system) + 1] += common.PENALTY / weights
    center = np.average(labels, weights=weights)
    estimate = cross @ np.linalg.solve(system, labels - center) + center
    return np.expm1(estimate.clip(0., 9.3))


def additive_fit(gram, cross, original_labels, pair_labels, dim):
    n = len(original_labels)
    labels = np.log1p(np.r_[original_labels[:, dim], pair_labels[..., dim].ravel()])
    weights = np.r_[np.ones(n), np.full(3 * len(pair_labels), PAIR_WEIGHT)]
    result = {'original-only': solve(gram[:n, :n], cross[:, :n], labels[:n], weights[:n]),
              'absolute-pair-augmentation': solve(gram, cross, labels, weights)}

    # Add one training contrast per measured pair in log units. Its coefficients
    # sum to zero, so an intercept contributes to absolute labels only.
    begin = n + 3 * np.arange(len(pair_labels))
    frac = pair_labels[:, 0, dim] / pair_labels[:, 2, dim].clip(1.e-4)
    size = len(labels)
    contrast = np.zeros((len(pair_labels), size))
    for k, field in enumerate((-frac, -(1. - frac), np.ones(len(frac)))):
        contrast[np.arange(len(frac)), begin + k] = field
    design = np.concatenate((np.eye(size), contrast))
    system = design @ gram @ design.T
    q = cross @ design.T
    center = np.average(labels, weights=weights)
    y = np.r_[labels - center, contrast @ labels]
    precisions = np.r_[weights, np.full(len(frac), 1.)]
    system.flat[::len(system) + 1] += common.PENALTY / precisions
    result['additive-contrast'] = np.expm1((q @ np.linalg.solve(system, y) + center).clip(0., 9.3))
    return result


def forecast(data, bank, fit, query, pair_fit, pair_query):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, query).size:
        raise ValueError('A held real object cannot contribute training labels.')
    owners = bank['owners']
    if not np.isin(owners[pair_fit], fit).all() or np.intersect1d(owners[pair_query], fit).size:
        raise ValueError('Both objects in a rendered pair must stay in the same fold.')
    real = {**bank['rgb'], 'outline': bank['outline'], 'geometry': bank['geo']}
    gram, cross = kernels(real, bank['paired_scene'], fit, query, pair_fit, pair_query)
    labels = data.targets[fit].astype(np.float64)
    y = pair_targets(data, owners[pair_fit])
    answers = [additive_fit(gram, cross, labels, y, dim) for dim in (0, 1)]
    all_rows = {name: np.column_stack([a[name] for a in answers]) for name in ARMS}
    n = len(query) * VIEWS
    angles = bank['paired_scene']['crop'].shape[2]
    return {name: (values[:n].reshape(len(query), VIEWS, 2), values[n:].reshape(len(pair_query), 3, angles, 2))
            for name, values in all_rows.items()}


def pair_targets(data, owners):
    individual = data.targets[owners].astype(np.float64)
    return np.concatenate((individual, individual.sum(1, keepdims=True)), axis=1)


def score_panels(panel, truth):
    actual = truth[..., None, :]
    real_fraction = actual[:, :2] / actual[:, 2:3].clip(.01)
    observed_fraction = panel[:, :2] / panel[:, 2:3].clip(.01)
    almost_half = ((real_fraction[:, :, 0] >= .45) & (real_fraction[:, :, 0] <= .55)).all(1)[:, 0]
    gap = np.abs(panel[:, 2] - panel[:, :2].sum(1))
    return {'single_mae_ml_kcal': np.abs(panel[:, :2] - actual[:, :2]).mean((0, 1, 2)).tolist(),
            'pair_mae_ml_kcal': np.abs(panel[:, 2] - actual[:, 2]).mean((0, 1)).tolist(),
            'predicted_fraction_median_pct': (np.median(observed_fraction, axis=(0, 1, 2)) * 100.).tolist(),
            'fraction_mae_pp': ((np.abs(observed_fraction - real_fraction)).mean((0, 1, 2)) * 100.).tolist(),
            'fraction_mae_pp_near_half_volume': ((np.abs(observed_fraction[almost_half] - real_fraction[almost_half])).mean((0, 1, 2)) * 100.).tolist(),
            'near_half_volume_pairs': int(almost_half.sum()), 'mean_additivity_gap_ml_kcal': gap.mean((0, 1)).tolist()}


def export_pairs(path, data, owners, panel):
    y = pair_targets(data, owners)
    fields = ('first', 'second', 'state', 'view', 'true_volume_ml', 'true_energy_kcal', 'volume_ml', 'energy_kcal')
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for i, group in enumerate(owners):
            names = [data.objects[j]['object_id'] for j in group]
            for j, label in enumerate(('first-alone', 'second-alone', 'two-together')):
                for k, row in enumerate(panel[i, j]):
                    writer.writerow([*names, label, k, *y[i, j], *row])


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    bank = pairs.signed_inputs(data)
    owners = bank['owners']
    targets = pair_targets(data, owners)
    plan = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': bank['proof'],
            'pairs': owners.tolist(), 'paired_weight': PAIR_WEIGHT, 'arms': list(ARMS), 'query_images': 1,
            'test_evaluations': 0}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        shaped = bank['paired_scene']['crop'].shape[:3]
        panels = {name: np.full((*shaped, 2), np.nan) for name in ARMS}
        original = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        fold_rows = []
        for i, (fit, query, a, b) in enumerate(object_folds(data, owners), 1):
            for name, (points, paired) in forecast(data, bank, fit, query, a, b).items():
                original[name][np.searchsorted(data.train, query)] = points
                panels[name][b] = paired
            fold_rows.append({'fit_ids': fit.tolist(), 'held_ids': query.tolist(), 'fit_pairs': a.tolist(), 'held_pairs': b.tolist()})
            print(f'Paired amounts fold {i}/5, {len(b)} held pairs.', flush=True)
        if not all(np.isfinite(x).all() for x in (*panels.values(), *original.values())):
            raise ValueError('Each original and rendered row must be scored exactly once out of fold.')
        scored = {name: score_panels(out, targets) for name, out in panels.items()}
        component = panels['original-only'].copy()
        component[:, 2] = component[:, :2].sum(1)
        scored['known-masks-component-sum'] = score_panels(component, targets)
        ledgers = {}
        for name, values in {**panels, 'known-masks-component-sum': component}.items():
            p = OUTPUT / f'held-pairs-{name}.csv'
            export_pairs(p, data, owners, values)
            ledgers[name] = sha256(p)
        atomic_json(lock_path, {**plan, 'folds': fold_rows, 'pair_scores': scored, 'ledger_sha256': ledgers,
                               'original_oof_scores': {name: metrics(data, x, data.train) for name, x in original.items()},
                               'fixed_development_evaluations': 0})
        print(scored, flush=True)
        return
    lock = read_json(lock_path)
    if any(lock[k] != v for k, v in plan.items()):
        raise ValueError('The training/evaluation protocol changed.')
    bundle = forecast(data, bank, data.train, data.val, np.arange(len(owners)), np.zeros(0, dtype=int))
    results = {}
    for name, (points, _) in bundle.items():
        p = OUTPUT / f'development-{name}.csv'
        if p.exists():
            raise FileExistsError(p)
        save_predictions(p, data, points, data.val)
        results[name] = {'metrics': metrics(data, points, data.val), 'ledger_sha256': sha256(p)}
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock_path),
                                         'development': results, 'historical_test_evaluations': 0})
    print({name: row['metrics']['selection_score'] for name, row in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
