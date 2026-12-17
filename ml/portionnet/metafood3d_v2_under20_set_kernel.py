"""Fit multiview set kernels on original training foods before scoring development."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_multiview_retrieval as retrieval
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-under20-set-kernel-v1')
PLANS = ((0, 6, 13), (0, 4, 8, 12, 16), tuple(range(VIEWS)))
SEEDS = (7, 19)
LAYOUTS = {'visual': (1., 0., 0.), 'joint': (1., .45, .35), 'physical': (.2, 1., .6),
           'interaction': (1., .45, .35), 'quantity': (.2, .15, 1.)}
PENALTIES = (.2, 1., 5.)
STRENGTHS = (.125, .25, .5, 1.)
FORMS = ('physical-residual', 'log-residual', 'direct-volume-density', 'density-residual')


def pack(values, offsets):
    indices = (np.arange(values.shape[1])[:, None] + offsets) % values.shape[1]
    return values[:, indices]


def signed(values, slots):
    return values[np.arange(len(values))[:, None], slots]


def inputs(data, base, bank, indices, offsets):
    images, outline, depth = bank
    volume_energy = pack(base, offsets)
    anchor = volume_energy.mean(2)
    log = np.log1p(volume_energy)
    density = log[..., 1:2] - log[..., :1]
    sizes = np.concatenate((log, density), axis=-1)
    shape = np.concatenate((outline[indices][..., [0, 1, 2, 3, 5, 9, 11]],
                            depth[indices][..., [0, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]]), axis=-1)
    geometry = pack(shape, offsets)
    return (anchor, [pack(retrieval.bank_reader.common.unit(x[indices]), offsets).mean(2) for x in images],
            np.concatenate((geometry.mean(2), geometry.std(2)), axis=-1),
            np.concatenate((sizes.mean(2), sizes.std(2)), axis=-1))


def part(data, ids, slots=None):
    anchor, visual, shape, size = data
    take = lambda a: a[ids] if slots is None else signed(a[ids], slots[ids])
    return take(anchor), [take(x) for x in visual], take(shape), take(size)


def numeric_kernel(training, queries):
    length = training.shape[-1]
    low, center, high = np.quantile(training.reshape(-1, length), [.05, .5, .95], axis=0).astype(np.float32)
    scale = ((high - low) / 3.2897).clip(.025)
    values = ((training - center) / scale).clip(-4., 4.).mean(1)
    queries = ((queries - center) / scale).clip(-4., 4.).reshape(-1, length)

    def kernel(a, b):
        dot = (a @ b.T) / length
        distance = (np.square(a).mean(1)[:, None] + np.square(b).mean(1) - 2. * dot).clip(0.)
        return np.exp(-.6 * distance)

    return kernel(values, values), kernel(queries, values)


def visual_kernel(fit, held):
    unit = retrieval.bank_reader.common.unit
    pair_train, pair_held = 0., 0.
    for a, b, weight in zip(fit, held, (.5, .25, .25), strict=True):
        center = a.mean((0, 1))
        a = unit(a.mean(1) - center)
        b = unit(b.reshape(-1, b.shape[-1]) - center)

        def kernel(x, y):
            similarity = (x @ y.T).clip(-1., 1.)
            return .40 * similarity + .60 * np.exp(3. * (similarity - 1.))

        pair_train += weight * kernel(a, a)
        pair_held += weight * kernel(b, a)
    return pair_train, pair_held


def kernel_set(fit, held):
    _, rgb, shape, size = fit
    _, test_rgb, test_shape, test_size = held
    modalities = [visual_kernel(rgb, test_rgb), numeric_kernel(shape, test_shape), numeric_kernel(size, test_size)]
    for mode, weights in LAYOUTS.items():
        training, query = (sum(weight * value for weight, value in zip(weights, pair, strict=True))
                           for pair in zip(*modalities, strict=True))
        if mode == 'interaction':
            training += .75 * modalities[0][0] * modalities[1][0]
            query += .75 * modalities[0][1] * modalities[1][1]
        yield mode, training.astype(np.float64), query.astype(np.float64)


def labels(fit, truth, scale):
    observed = np.log1p(truth)
    estimated = np.log1p(fit)
    log_change = np.median(observed[:, None] - estimated, axis=1)
    result = {
        'physical-residual': ((truth - np.median(fit, axis=1)) / scale).clip(-.9, .9),
        'log-residual': log_change.clip(-1., 1.),
        'direct-volume-density': np.column_stack((observed[:, 0], observed[:, 1] - observed[:, 0])),
        'density-residual': np.column_stack((log_change[:, 0], log_change[:, 1] - log_change[:, 0])).clip(-1., 1.),
    }
    return np.column_stack([result[key] for key in FORMS])


def compute_estimates(fit, held, truth, force=None):
    scale = truth.mean(0)
    z = labels(fit[0], truth, scale)
    mu = np.median(z, axis=0)
    primary = held[0]
    for mode, training, query in kernel_set(fit, held):
        for penalty in PENALTIES:
            if force is not None and not any(k[:2] == (mode, penalty) for k in force):
                continue
            system = training + penalty * np.eye(len(training))
            predictions = mu + query @ cho_solve(cho_factor(system, check_finite=False), z - mu, check_finite=False)
            prediction_shape = (*primary.shape[:-1], len(FORMS), 2)
            for j, form in enumerate(FORMS):
                estimate = predictions.reshape(prediction_shape)[..., j, :]
                for strength in STRENGTHS:
                    key = mode, penalty, form, strength
                    if force is not None and key not in force:
                        continue
                    if form == 'physical-residual':
                        output = primary + strength * estimate.clip(-.5, .5) * scale
                    elif form == 'log-residual':
                        output = np.expm1(np.log1p(primary) + strength * estimate.clip(-.45, .45))
                    elif form == 'direct-volume-density':
                        direct = np.expm1(np.stack((estimate[..., 0], estimate.sum(-1)), axis=-1).clip(0., 9.3))
                        output = primary + strength * (direct - primary)
                    else:
                        increments = np.stack((estimate[..., 0], estimate.sum(-1)), axis=-1).clip(-.45, .45)
                        output = np.expm1(np.log1p(primary) + strength * increments)
                    yield key, output.clip(0.)


def choose(data, panel, slots, truth):
    all_results = {key: [] for key in product(LAYOUTS, PENALTIES, FORMS, STRENGTHS)}
    scale = truth.mean(0)
    start = signed(panel[0], slots)
    original = np.abs(start - truth[:, None]) / scale
    for seed in SEEDS:
        for fit_ids, held_ids in data.folds(seed):
            fit, held = (np.searchsorted(data.train, ids) for ids in (fit_ids, held_ids))
            target = truth[held, None]
            for key, estimate in compute_estimates(part(panel, fit), part(panel, held, slots), truth[fit]):
                change = (np.abs(estimate - target) / scale - original[held]).mean((0, 1)) * 100.
                all_results[key].append(change)
    entries = []
    for key, effects in all_results.items():
        effects = np.asarray(effects).reshape(len(SEEDS), -1, 2)
        support = (effects < 0).sum(1).min(0)
        worst = effects.mean(1).max(0)
        entries.append({'key': key, 'fold_delta_pp': effects.tolist(), 'weakest_seed_pp': worst.tolist(),
                        'qualified': np.flatnonzero((support >= 4) & (worst < 0.)).tolist()})
    best = [min((r for r in entries if j in r['qualified']), key=lambda r: r['weakest_seed_pp'][j], default=None)
            for j in range(2)]
    return best, entries


def run(stage):
    data = Development.load(PREPARED)
    retrieval.multi.verify_order(data)
    bank, checksums = retrieval.bank_reader.inputs(data)
    before, slots, approximate = retrieval.multi.train_reference(data)
    precise, slot_check = retrieval.phase6.base_oof(data)
    np.testing.assert_array_equal(slots, slot_check)
    before[np.arange(len(slots))[:, None], slots, 0] = precise
    truth = data.targets[data.train].astype(np.float64)
    signature = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), **checksums,
                 'phase6_ledger_sha256': sha256(retrieval.phase6.REFERENCE), 'train_approximation_sha256': approximate,
                 'historical_test_evaluations': 0, 'training_specimens': len(truth), 'locked_first_views': int(slots.size),
                 'supplemental_training_views_use_approximation': True}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        decisions, diagnostics = {}, {}
        for plan in PLANS:
            key = str(len(plan))
            panel = inputs(data, before, bank, data.train, plan)
            decisions[key], diagnostics[key] = choose(data, panel, slots, truth)
            print(key, [(r['key'], r['weakest_seed_pp']) if r else None for r in decisions[key]], flush=True)
        atomic_json(lock_path, {**signature, 'decisions': decisions, 'diagnostics': diagnostics, 'development_evaluations': 0})
        return

    lock = read_json(lock_path)
    if any(lock[key] != val for key, val in signature.items()):
        raise ValueError('The locked source or evidence changed.')
    dev_base = open_ledger(retrieval.phase6.REFERENCE, data)
    scores = {}
    for plan in PLANS:
        key = str(len(plan))
        fit = inputs(data, before, bank, data.train, plan)
        test = inputs(data, dev_base, bank, data.val, plan)
        choices = lock['decisions'][key]
        candidates = {tuple(entry['key']) for entry in choices if entry}
        results = dict(compute_estimates(fit, test, truth, force=candidates)) if candidates else {}
        anchor = test[0]
        selected = anchor.copy()
        for j, entry in enumerate(choices):
            if entry:
                selected[..., j] = results[tuple(entry['key'])][..., j]
        path = OUTPUT / f'{key}-predictions.csv'
        save_predictions(path, data, selected, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), selected)
        if key == '3':
            incumbent = open_ledger(retrieval.OUTPUT / '0-6-13-predictions.csv', data)
        else:
            incumbent = anchor
        scores[key] = {'offsets': plan, 'unmodified_multiview': metrics(data, anchor, data.val),
                       'selected': metrics(data, selected, data.val), 'relative_to_average': paired(data, anchor, selected),
                       'relative_to_incumbent': paired(data, incumbent, selected), 'predictions_sha256': sha256(path)}
        print(key, scores[key]['unmodified_multiview']['selection_score'], scores[key]['selected']['selection_score'], flush=True)
    atomic_json(OUTPUT / 'results.json', {**signature, 'development_evaluations': 1, 'training_lock_sha256': sha256(lock_path),
                                         'scores': scores})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
