"""Test shared portion distributions across inferred food categories."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase5_unidepth_reference as reference
from . import metafood3d_v2_phase6_local_calibration as local
from . import metafood3d_v2_seed7_moge_capacity as features
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase6-class-pool-v1')
MODES = ('class-only', 'hard-merge', 'partial-pool', 'partial-pool-upper')
STRENGTHS = (.125, .25, .5)


def weighted_middle(weights, values):
    order = np.argsort(values, axis=1)
    mass = np.take_along_axis(weights, order, axis=1)
    index = (np.cumsum(mass, axis=1) < .5 * mass.sum(1, keepdims=True)).sum(1)
    return values[np.arange(len(index)), order[np.arange(len(index)), index.clip(0, len(values[0]) - 1)]]


def proposals(data, bank, fit, held, baseline):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('The donor pool must contain original training objects only.')
    visual, outline = bank
    gram, cross = features.visual_kernel(visual, fit, held)
    _, class_index, counts = np.unique(data.classes[fit], return_inverse=True, return_counts=True)
    class_index = class_index.ravel()
    labels = np.eye(len(counts))[class_index]
    system = gram.astype(np.float64) + .14 * np.eye(len(fit))
    scores = cross @ np.linalg.solve(system, labels)
    predicted_class = scores.argmax(1)
    normalized = labels / counts
    group = normalized.T @ gram @ normalized
    norms = np.sqrt(np.diag(group)).clip(1.e-5)
    group = group / (norms[:, None] * norms)
    np.fill_diagonal(group, -np.inf)
    neighbors = np.argsort(-group, axis=1)[:, :3]
    own = predicted_class[:, None] == class_index
    donor_group = np.any(neighbors[predicted_class, :, None] == class_index[None, None, :], axis=1)

    values = data.targets[fit].astype(np.float64)
    logged = np.log1p(values)
    class_middle = np.stack([np.median(logged[class_index == c], axis=0) for c in range(len(counts))])
    bounds = np.stack([np.quantile(values[class_index == c], .75, axis=0) for c in range(len(counts))])
    _, shape = features.physical_kernel(outline[..., :9], fit, held)
    common = np.exp(.8 * (shape - shape.max(1, keepdims=True))) / counts[class_index]
    own_mass = common * own
    donor_mass = common * donor_group
    own_mass /= own_mass.sum(1, keepdims=True)
    donor_mass /= donor_mass.sum(1, keepdims=True)
    flat = baseline.reshape(-1, 2)
    out = {mode: np.empty_like(flat) for mode in MODES}
    for endpoint in (0, 1):
        own_and_raw = np.broadcast_to(values[:, endpoint], own.shape)
        relative = logged[:, endpoint] - class_middle[class_index, endpoint]
        recentered = np.expm1(relative[None] + class_middle[predicted_class, endpoint, None]).clip(0.)
        current = np.log1p(flat[:, endpoint, None])
        by_mode = {'class-only': (own_mass, own_and_raw),
                   'hard-merge': (.25 * own_mass + .75 * donor_mass, own_and_raw),
                   'partial-pool': (.75 * own_mass + .25 * donor_mass, recentered)}
        for mode, (prior, supported) in by_mode.items():
            closeness = np.exp(-.5 * np.square((np.log1p(supported) - current) / .55))
            out[mode][:, endpoint] = weighted_middle(prior * closeness.clip(1.e-20), supported)
        switch = flat[:, endpoint] >= bounds[predicted_class, endpoint]
        out['partial-pool-upper'][:, endpoint] = np.where(switch,
                                                        np.maximum(out['partial-pool'][:, endpoint], flat[:, endpoint]),
                                                        flat[:, endpoint])
    # Treat the priors as low-weight corrections to the original image-specific regression.
    shifts = {mode: (np.log1p(out[mode]) - np.log1p(flat)).clip(-.70, .70).reshape(baseline.shape) for mode in MODES}
    return shifts, predicted_class.reshape(baseline.shape[:2]), counts


def adjust(base, shift, strength):
    return np.where(shift == 0., base, np.expm1(np.log1p(base) + strength * shift).clip(0.))


def calibrate(data, bank, base, slots):
    truth = data.targets[data.train, None].astype(np.float64)
    panels = {mode: np.full_like(base, np.nan) for mode in MODES}
    partitions = []
    for fit, held in data.folds(7):
        pos = np.searchsorted(data.train, held)
        partitions.append(pos)
        shifts, _, _ = proposals(data, bank, fit, held, base[pos])
        for mode, values in shifts.items():
            panels[mode][pos] = values
    aligned = np.arange(len(slots))[:, None], slots
    trials = {mode: [[], []] for mode in MODES}
    for mode in MODES:
        for j in range(2):
            for strength in STRENGTHS:
                pred = adjust(base[..., j], panels[mode][..., j], strength)
                change = np.abs(pred - truth[..., j]) - np.abs(base[..., j] - truth[..., j])
                summary = {}
                for name, values in (('all', change), ('aligned', change[aligned])):
                    delta = values.mean(1)
                    by_fold = [float(delta[k].mean()) for k in partitions]
                    summary[name] = {'mae_delta': float(delta.mean()), 'fold_deltas': by_fold,
                                     'wins': int(np.count_nonzero(np.asarray(by_fold) < 0.))}
                trials[mode][j].append({'mode': mode, 'strength': strength, 'groups': summary,
                                        'worst_delta': max(v['mae_delta'] for v in summary.values()),
                                        'passes': all(v['mae_delta'] < 0. and v['wins'] >= 4 for v in summary.values())})
    options = {mode: [min(rows, key=lambda x: x['worst_delta']) for rows in endpoints] for mode, endpoints in trials.items()}
    qualified = [min((x for v in trials.values() for x in v[j] if x['passes']), key=lambda x: x['worst_delta'], default=None)
                 for j in range(2)]
    return options, qualified, trials


def run(stage):
    data = Development.load(PREPARED)
    rgb, outline, digest = features.rgb_inputs(data)
    bank = rgb, outline
    lock_path = OUTPUT / 'training-lock.json'
    protocol = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'rgb_sha256': digest,
                'outline_sha256': sha256(features.FOREGROUND), 'anchor_sha256': sha256(reference.ANCHOR),
                'test_evaluations': 0, 'images_per_prediction': 1,
                'comparison': 'Each prespecified arm is shown at its best training-only strength even if it fails the gate.'}
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        base, slots, energy = reference.updated_reference(data)
        base = local.with_exact_energy(base, slots, energy)
        options, qualified, trials = calibrate(data, bank, base, slots)
        atomic_json(lock_path, {**protocol, 'options': options, 'qualified': qualified, 'trials': trials})
        print('Qualified:', [(x['mode'], x['strength']) if x else None for x in qualified], flush=True)
        return
    lock = read_json(lock_path)
    if any(lock[k] != v for k, v in protocol.items()):
        raise ValueError('Scoring requires the original signed training lock.')
    before = open_ledger(reference.ANCHOR, data)
    shifts, classes, _ = proposals(data, bank, data.train, data.val, before)
    predicted = np.unique(data.classes[data.train])[classes]
    variants = {}
    arms = {**lock['options'], 'qualified': lock['qualified']}
    for label, config in arms.items():
        after = before.copy()
        for j, choice in enumerate(config):
            if choice:
                after[..., j] = adjust(before[..., j], shifts[choice['mode']][..., j], choice['strength'])
        ledger = OUTPUT / f'{label}-predictions.csv'
        if ledger.exists():
            raise FileExistsError(ledger)
        save_predictions(ledger, data, after, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), after)
        variants[label] = {'metrics': metrics(data, after, data.val), 'paired': paired(data, before, after),
                           'ledger_sha256': sha256(ledger), 'eligible_ends': [bool(x and x['passes']) for x in config]}
    result = {'baseline': metrics(data, before, data.val), 'variants': variants,
              'inferred_class_accuracy': float((predicted == data.classes[data.val, None]).mean()),
              'training_lock_sha256': sha256(lock_path), 'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(OUTPUT / 'results.json', result)
    print('Composite percentage:', {k: round(100 * v['metrics']['selection_score'], 6) for k, v in variants.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
