"""Regularize the portion readout against same-object variation across training RGBs."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_depthpro_compare as depth_comparison
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


ROOT = common.ROOT
OUTPUT = ROOT / 'metafood3d-v2-seed7-prediction-consistency-v1'
MASS = ROOT / 'metafood3d-v2-seed7-depthpro-mass-energy-v1'
RIDGE = ROOT / 'metafood3d-v2-seed7-depthpro-ridge-replication-v1'
ANCHOR = MASS / 'positive-gate-mass-energy.csv'
VARIANCE_PENALTIES = {'baseline': 0., 'small': .25, 'medium': 1., 'large': 4.}
TRANSFER = (0., .0625, .125, .25, .5, .75)


def fit_candidates(data, bank, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Only disjoint original-training views may contribute to the regularizer.')
    rgb, outline, geometry = bank
    queries = np.r_[fit, held]
    centered_fit, centered_query = common.visual_kernel(rgb, fit, queries)
    for array, weight in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        left, right = common.physical_kernel(array, fit, queries)
        centered_fit += weight * left
        centered_query += weight * right
    pivot = len(fit) * VIEWS
    fit_features = centered_query[:pivot].reshape(len(fit), VIEWS, len(fit)).astype(np.float64)
    differences = (fit_features - fit_features.mean(1, keepdims=True)).reshape(-1, len(fit))
    variance = differences.T @ differences / VIEWS
    targets = np.log1p(data.targets[fit].astype(np.float64))
    middle = targets.mean(0)
    kernel = centered_fit.astype(np.float64)
    normal = kernel @ kernel + common.PENALTY * kernel
    rhs = kernel @ (targets - middle)
    out = {}
    for name, penalty in VARIANCE_PENALTIES.items():
        beta = np.linalg.solve(normal + penalty * variance, rhs)
        forecast = centered_query[pivot:] @ beta + middle
        out[name] = np.expm1(forecast.clip(0., 9.3)).reshape(len(held), VIEWS, 2)
    original, _ = common.readout(centered_fit, centered_query[pivot:], targets)
    if not np.allclose(out['baseline'].reshape(-1, 2), np.expm1(original.clip(0., 9.3)), atol=1.e-7, rtol=0.):
        raise ValueError('Unregularized readout did not reproduce the matched KRR control.')
    return out


def strongest(data):
    mass_oof, ridge_oof = (p / 'training-oof.npz' for p in (MASS, RIDGE))
    mass_lock, ridge_lock = (read_json(p / 'training-lock.json') for p in (MASS, RIDGE))
    result = read_json(MASS / 'positive-gate-results.json')
    proof = read_json(MASS / 'positive-gate-verification.json')
    if (mass_lock['held_predictions_sha256'] != sha256(mass_oof) or ridge_lock['held_prediction_sha256'] != sha256(ridge_oof)
            or result['prediction_ledger_sha256'] != sha256(ANCHOR)
            or result['training_rule_sha256'] != sha256(MASS / 'positive-gate-lock.json')
            or proof['candidate_ledger_sha256'] != result['prediction_ledger_sha256'] or result['test_evaluations']):
        raise ValueError('Frozen mass-based anchor or its signed training proxy changed.')
    views = depth_comparison.train_view_slots(data)
    with np.load(mass_oof, allow_pickle=False) as physical, np.load(ridge_oof, allow_pickle=False) as direct:
        for source in (physical, direct):
            if not np.array_equal(source['ids'], data.train) or not np.array_equal(source['view_slots'], views):
                raise ValueError('Strong training reference must have the exact three views for each held object.')
        choice = result['chosen']
        e = common.transfer(physical['strong_energy'], physical['energy_moge3'], physical[f'energy_{choice["arm"]}'], choice['strength'])
        volume = direct['strong'][..., 0]
    return views, np.stack((volume, e), axis=-1), {'mass': sha256(mass_oof), 'ridge': sha256(ridge_oof), 'anchor': sha256(ANCHOR)}


def choice(data, oof, slots, strong):
    positions = np.arange(len(data.train))[:, None]
    control = oof['baseline'][positions, slots]
    truth = data.targets[data.train, None, :]
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    trials = [[], []]
    for name, value in oof.items():
        for strength in (TRANSFER if name != 'baseline' else (0.,)):
            forecast = value[positions, slots]
            residuals = []
            for reference in (control, strong):
                absolute = np.abs(common.transfer(reference, control, forecast, strength) - truth)
                delta = (absolute - np.abs(reference - truth)).mean(1)
                residuals.append((delta.mean(0), np.stack([delta[fold].mean(0) for fold in folds])))
            for endpoint in (0, 1):
                wins = [int((by_fold[:, endpoint] < 0.).sum()) for _, by_fold in residuals]
                average = [float(mean[endpoint]) for mean, _ in residuals]
                trials[endpoint].append({'arm': name, 'strength': strength, 'mean_mae_change': average, 'folds_improved': wins,
                                         'worst': max(average), 'eligible': strength == 0. or (max(average) < 0. and min(wins) >= 4)})
    selected = [min((row for row in rows if row['eligible']), key=lambda row: row['worst']) for rows in trials]
    return selected, trials


def run(stage):
    data = Development.load(common.PREPARED)
    slots, strong, proof = strongest(data)
    bank, input_hashes = depth_comparison.inputs(data)
    plan = {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'strong_input': proof, 'model_input': input_hashes,
            'training_covariance': 'all 20 original training views per fitting object, centered within object',
            'same_view_loss_weights': VARIANCE_PENALTIES, 'transfer_weights': list(TRANSFER),
            'rule': 'four fold wins and negative mean on both matched and strongest three-view training reference'}
    plan_path = OUTPUT / 'experiment-plan.json'
    lock_path = OUTPUT / 'training-lock.json'
    verify = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        OUTPUT.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
        oof = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in VARIANCE_PENALTIES}
        for fold, (fit, held) in enumerate(data.folds(common.SEED), 1):
            predictions = fit_candidates(data, bank, fit, held)
            for name, value in predictions.items():
                oof[name][np.searchsorted(data.train, held)] = value
            print(f'Within-object readout variance fold {fold}/5.', flush=True)
        if not all(np.isfinite(value).all() for value in oof.values()):
            raise ValueError('Regularization comparison missed held original RGBs.')
        selected, trials = choice(data, oof, slots, strong)
        np.savez_compressed(verify, ids=data.train, slots=slots, strong=strong, **oof)
        lock = {**plan, 'experiment_plan_sha256': sha256(plan_path), 'oof_sha256': sha256(verify), 'selected': selected, 'trials': trials,
                'eligible_for_development': any(row['strength'] > 0. for row in selected),
                'metrics': {name: metrics(data, value, data.train) for name, value in oof.items()},
                'within_object_std_medians': {name: np.median(value.std(1), axis=0).tolist() for name, value in oof.items()}}
        atomic_json(lock_path, lock)
        print(f'Consistency qualification {lock["selected"]}.', flush=True)
        return
    lock = read_json(lock_path)
    if (read_json(plan_path) != plan or lock['experiment_plan_sha256'] != sha256(plan_path) or lock['oof_sha256'] != sha256(verify)
            or not lock['eligible_for_development']):
        raise ValueError('Development scoring requires a qualified and unchanged training-only choice.')
    predictions = fit_candidates(data, bank, data.train, data.val)
    anchor = open_ledger(ANCHOR, data)
    adjusted = anchor.copy()
    for i, selected in enumerate(lock['selected']):
        if selected['strength']:
            adjusted[..., i] = common.transfer(anchor, predictions['baseline'], predictions[selected['arm']], selected['strength'])[..., i]
    ledger = OUTPUT / 'locked-view-consistency.csv'
    save_predictions(ledger, data, adjusted, data.val)
    replay = open_ledger(ledger, data)
    if not np.allclose(adjusted, replay, atol=1.e-8, rtol=0.):
        raise ValueError('Original single-image ledger replay changed.')
    score = metrics(data, replay, data.val)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
                'training_lock_sha256': sha256(lock_path), 'replayed_rows': len(data.val) * VIEWS,
                'candidates': {ledger.stem: {'metrics': score, 'ledger_sha256': sha256(ledger), 'paired': paired(data, anchor, replay)}}})
    print(f'View consistency locked development result {score["selection_score"]:.6%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
