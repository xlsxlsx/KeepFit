"""Test physical-unit tail losses with a matched single-RGB kernel control."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_seed7_depthpro_compare as features
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_prediction_consistency as references
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase3-tail-v1'
ARMS = ('uniform', 'large-quantity', 'class-tail')
PENALTIES = (.04, .16)
WEIGHTS = (0., .125, .25, .5, .75, 1.)
HUBER_SCALE = .08
TAIL_QUANTILE = .75
TAIL_BOOST = .8
ANCHOR = references.ANCHOR


def class_thresholds(data, fit, query, q):
    labeled = data.targets[fit].astype(np.float64)
    fallback = np.quantile(labeled, q, axis=0)
    values = np.tile(fallback, (len(data.labels), 1))
    for category in np.unique(data.classes[fit]):
        samples = labeled[data.classes[fit] == category]
        n = len(samples)
        prior = np.median(samples, axis=0)
        in_class = np.quantile(samples, q, axis=0)
        general_excess = fallback / np.median(labeled, axis=0).clip(1.)
        values[category] = (n * in_class + 4. * prior * general_excess) / (n + 4.)
    return values[data.classes[query]]


def sample_weights(data, fit):
    truth = data.targets[fit].astype(np.float64)
    global_threshold = np.quantile(truth, TAIL_QUANTILE, axis=0)
    local_threshold = class_thresholds(data, fit, fit, TAIL_QUANTILE)
    weights = {'uniform': np.ones_like(truth)}
    for arm, threshold in (('large-quantity', global_threshold), ('class-tail', np.sqrt(global_threshold * local_threshold))):
        exceedance = (np.log1p(truth) - np.log1p(threshold)).clip(0., 1.)
        values = 1. + TAIL_BOOST * exceedance
        weights[arm] = values / values.mean(0, keepdims=True)
    return weights


def fit_candidates(data, bank, fit, held, fit_slots, arms):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('Original training objects must be disjoint from each scored object.')
    rgb, outline, geometry = bank
    queries = np.r_[fit, held]
    gram, cross = common.visual_kernel(rgb, fit, queries)
    for array, weight in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        left, right = common.physical_kernel(array, fit, queries)
        gram += weight * left
        cross += weight * right
    width = len(fit)
    cross = cross.reshape(len(queries), VIEWS, width).astype(np.float64)
    train_matrix = cross[np.arange(width)[:, None], fit_slots].reshape(-1, width)
    query_matrix = cross[width:].reshape(-1, width)
    truth = data.targets[fit].astype(np.float64)
    log_targets = np.log1p(truth)
    center = log_targets.mean(0)
    kernel = gram.astype(np.float64)
    baseline = np.linalg.solve(kernel + common.PENALTY * np.eye(width), log_targets - center)
    held_base = query_matrix @ baseline + center
    out = {'baseline': np.expm1(held_base.clip(0., 9.3)).reshape(len(held), VIEWS, 2)}
    if not arms:
        return out

    # Whiten the RKHS correction so its squared coefficients are the penalty.
    eigenvalues, basis = np.linalg.eigh((kernel + kernel.T) * .5)
    whitening = basis / np.sqrt(eigenvalues.clip(1.e-4))
    train_design = torch.from_numpy(np.column_stack((train_matrix @ whitening, np.ones(len(train_matrix)))))
    held_design = np.column_stack((query_matrix @ whitening, np.ones(len(query_matrix))))
    train_base = torch.from_numpy(train_matrix @ baseline + center)
    scale = torch.from_numpy(truth.mean(0))
    response = torch.from_numpy(np.repeat(truth, fit_slots.shape[1], axis=0)) / scale
    sample_weight = sample_weights(data, fit)
    for name, penalty in arms:
        weight = torch.from_numpy(np.repeat(sample_weight[name], fit_slots.shape[1], axis=0))
        coefficients = torch.zeros((width + 1, 2), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([coefficients], max_iter=50, line_search_fn='strong_wolfe')

        def closure():
            optimizer.zero_grad(set_to_none=True)
            forecast = (train_base + train_design @ coefficients).clamp(0., 9.3).expm1() / scale
            residual = (forecast - response) / HUBER_SCALE
            loss = (weight * HUBER_SCALE * (torch.sqrt(1. + residual.square()) - 1.)).mean()
            loss += penalty * coefficients.square().sum() / 2.
            loss.backward()
            return loss

        optimizer.step(closure)
        log_quantity = held_base + held_design @ coefficients.detach().numpy()
        out[arm_name(name, penalty)] = np.expm1(log_quantity.clip(0., 9.3)).reshape(len(held), VIEWS, 2)
    return out


def arm_name(arm, penalty):
    return f'{arm}-{penalty:g}'


def stress_masks(data, folds):
    rows = np.zeros((len(data.train), 2), dtype=bool)
    above_support = rows.copy()
    for fit, held in folds:
        group = np.searchsorted(data.train, held)
        rows[group] = data.targets[held] >= np.quantile(data.targets[fit], TAIL_QUANTILE, axis=0)
        for category in np.unique(data.classes[held]):
            same = fit[data.classes[fit] == category]
            matches = data.classes[held] == category
            if len(same) >= 2:
                above_support[group[matches]] = data.targets[held[matches]] > data.targets[same].max(0)
    return rows, above_support


def comparison(reference, control, candidate, level, target, folds, tail, outside):
    prediction = common.transfer(reference, control, candidate, level)
    before = reference - target
    after = prediction - target
    delta = (np.abs(after) - np.abs(before)).mean(1)
    by_fold = np.stack([delta[held].mean(0) for held in folds])

    def group(values, mask):
        return [float(values[mask[:, j], j].mean()) for j in range(2)]

    return {'mean_mae_change': delta.mean(0).tolist(), 'fold_mae_change': by_fold.tolist(),
            'fold_wins': (by_fold < 0.).sum(0).tolist(), 'upper_quartile_mae_change': group(delta, tail),
            'upper_quartile_signed_change': group((after - before).mean(1), tail),
            'above_class_max_mae_change': group(delta, outside)}


def choose(data, oof, slots, strong, original_folds):
    order = np.arange(len(data.train))[:, None]
    control = oof['baseline'][order, slots]
    actual = data.targets[data.train, None, :]
    folds = [np.searchsorted(data.train, held) for _, held in original_folds]
    tail, outside = stress_masks(data, original_folds)
    evidence = [[], []]
    for candidate_name, all_views in oof.items():
        weights = (0.,) if candidate_name == 'baseline' else WEIGHTS[1:]
        candidate = all_views[order, slots]
        for level in weights:
            same = comparison(control, control, candidate, level, actual, folds, tail, outside)
            latest = comparison(strong, control, candidate, level, actual, folds, tail, outside)
            for j in range(2):
                objective = max(same['mean_mae_change'][j], latest['mean_mae_change'][j])
                passed = level == 0. or (objective < 0. and min(same['fold_wins'][j], latest['fold_wins'][j]) >= 4
                                        and latest['upper_quartile_mae_change'][j] < 0.)
                evidence[j].append({'arm': candidate_name, 'strength': level, 'eligible': bool(passed),
                                    'worst_mean_mae_change': objective, 'matched': same, 'strong': latest})
    selected = [min((row for row in grid if row['eligible']), key=lambda row: row['worst_mean_mae_change']) for grid in evidence]
    return selected, evidence, {'upper_quartile': tail.sum(0).tolist(), 'above_fit_class_max': outside.sum(0).tolist()}


def score(data, predictions, anchor):
    truth = data.targets[data.val]
    upper = truth >= np.quantile(data.targets[data.train], TAIL_QUANTILE, axis=0)
    signed = (predictions - truth[:, None, :]).mean(1)
    absolute = np.abs(predictions - truth[:, None, :]).mean(1)
    return {'metrics': metrics(data, predictions, data.val), 'paired_vs_anchor': paired(data, anchor, predictions),
            'upper_quartile_counts': upper.sum(0).tolist(),
            'upper_quartile_mae': [float(absolute[upper[:, j], j].mean()) for j in range(2)],
            'upper_quartile_signed_error': [float(signed[upper[:, j], j].mean()) for j in range(2)]}


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(common.PREPARED)
    bank, input_hashes = features.inputs(data)
    slots, strong, reference_hashes = references.strongest(data)
    fold_specs = data.folds(common.SEED)
    arms = [(name, alpha) for name in ARMS for alpha in PENALTIES]
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'inputs': input_hashes, 'reference_hashes': reference_hashes,
            'fold_fit_ids': [fit.tolist() for fit, _ in fold_specs], 'fold_held_ids': [held.tolist() for _, held in fold_specs],
            'loss': 'pseudo-Huber in normalized physical units, residual RKHS norm around the frozen log1p KRR',
            'hub_scale': HUBER_SCALE, 'tail_quantile': TAIL_QUANTILE, 'tail_boost': TAIL_BOOST,
            'arms': list(ARMS), 'penalties': list(PENALTIES), 'transfer_strengths': list(WEIGHTS),
            'gate': 'negative pooled MAE at both references, four wins/5 at both, negative tail MAE at strong proxy'}
    plan_path = OUTPUT / 'experiment-plan.json'
    lock_path = OUTPUT / 'training-lock.json'
    oof_path = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        OUTPUT.mkdir(parents=True, exist_ok=True)
        if lock_path.exists():
            raise ValueError('The training choices are already locked.')
        atomic_json(plan_path, plan)
        keys = ('baseline', *(arm_name(name, penalty) for name, penalty in arms))
        oof = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in keys}
        for k, (fit, held) in enumerate(fold_specs, 1):
            values = fit_candidates(data, bank, fit, held, slots[np.searchsorted(data.train, fit)], arms)
            for name, eligible in values.items():
                oof[name][np.searchsorted(data.train, held)] = eligible
            print(f'Physical-unit readout, training fold {k}/5.', flush=True)
        if not all(np.isfinite(values).all() for values in oof.values()):
            raise ValueError('The five-fold ledger missed original held views.')
        selected, trials, counts = choose(data, oof, slots, strong, fold_specs)
        np.savez_compressed(oof_path, ids=data.train, slots=slots, strong=strong, **oof)
        lock = {'plan_sha256': sha256(plan_path), 'training_oof_sha256': sha256(oof_path),
                'all_view_oof_metrics': {name: metrics(data, value, data.train) for name, value in oof.items()},
                'stress_case_counts': counts, 'selected': selected, 'trials': trials, 'development_evaluations': 0}
        atomic_json(lock_path, lock)
        print(f'Locked: {[(row["arm"], row["strength"]) for row in selected]}', flush=True)
        return

    lock = read_json(lock_path)
    if read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path) or lock['training_oof_sha256'] != sha256(oof_path):
        raise ValueError('The original training-only decision or inputs changed.')
    with np.load(oof_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        np.testing.assert_array_equal(archive['slots'], slots)
        np.testing.assert_array_equal(archive['strong'], strong)
        oof = {key: archive[key] for key in archive.files if key not in ('ids', 'slots', 'strong')}
    selected, trials, counts = choose(data, oof, slots, strong, fold_specs)
    if selected != lock['selected'] or trials != lock['trials'] or counts != lock['stress_case_counts']:
        raise ValueError('The training-only gate failed independent archived replay.')
    anchor = open_ledger(ANCHOR, data)
    chosen = {r['arm'] for r in selected if r['strength']}
    report = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
              'training_lock_sha256': sha256(lock_path), 'reference': score(data, anchor, anchor),
              'selected': selected, 'training_gate_replayed': True, 'candidate_development_evaluations': int(bool(chosen))}
    if chosen:
        readings = fit_candidates(data, bank, data.train, data.val, slots,
                                  [arm for arm in arms if arm_name(*arm) in chosen])
        adjusted = anchor.copy()
        for j, row in enumerate(selected):
            if row['strength']:
                after = common.transfer(anchor, readings['baseline'], readings[row['arm']], row['strength'])
                adjusted[..., j] = after[..., j]
        ledger = OUTPUT / 'locked-tail.csv'
        save_predictions(ledger, data, adjusted, data.val)
        replay = open_ledger(ledger, data)
        np.testing.assert_array_equal(replay, adjusted)
        report['candidate'] = {'ledger_sha256': sha256(ledger), **score(data, replay, anchor)}
    atomic_json(OUTPUT / 'results.json', report)
    print(f'Development composite {report.get("candidate", report["reference"])["metrics"]["selection_score"]:.8%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
