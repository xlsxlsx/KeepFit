"""Cross-fit a high-quantity residual mixture for single-view estimates at seed 7."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, sha256
from .metafood3d_v2_break25_crossfit import MOGE
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_density_gate import INCUMBENT, SEED, inputs
from .metafood3d_v2_seed7_usda_portions import visual_weights
from .metafood3d_v2_under30 import Development, OUTPUT as UNDER30, VIEWS, foreground_cache, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-tail-router-v1')
RECIPES = ('appearance', 'class_appearance')
QUANTILES = (.35, .50, .65)


def covariates(data):
    shape = foreground_cache(data, UNDER30)
    moge = np.load(MOGE, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
    return np.stack((shape[..., 0], shape[..., 1] - shape[..., 2], shape[..., 3], moge[..., 19],
                     moge[..., 18], moge[..., 11]), -1)


def design(base, shape):
    amounts = np.log(base.clip(.01))
    return np.concatenate((amounts, amounts[..., 1:2] - amounts[..., :1], shape), -1)


def logistic(train, held, labels):
    spread = train.std((0, 1)).clip(.01)
    center = train.mean((0, 1))
    tf, vf = ((x.reshape(-1, x.shape[-1]) - center) / spread for x in (train, held))
    train_matrix, val_matrix = (np.column_stack((np.ones(len(a)), a.clip(-6, 6))) for a in (tf, vf))
    design_label = np.repeat(labels.astype(np.float64), VIEWS)
    coefficients = np.zeros(train_matrix.shape[-1])
    penalty = np.eye(len(coefficients)) * 18.
    penalty[0, 0] = 1.e-5
    for _ in range(15):
        probability = 1. / (1. + np.exp(-(train_matrix @ coefficients).clip(-9, 9)))
        weight = probability * (1 - probability)
        delta = np.linalg.solve(train_matrix.T @ (weight[:, None] * train_matrix) + penalty,
                                train_matrix.T @ (design_label - probability) - penalty @ coefficients)
        coefficients += delta
        if np.linalg.norm(delta) < 1.e-6:
            break
    return 1. / (1. + np.exp(-(val_matrix @ coefficients).clip(-9, 9)))


def volume_energy_signals(data, features, shape, base_train, base_query, fit, query):
    pos = np.searchsorted(data.train, fit)
    x_train, x_held = design(base_train[pos], shape[fit]), design(base_query, shape[query])
    y = data.targets[fit]
    weights = visual_weights(data, features, fit, query)
    reference_oof = np.log(base_train[pos].clip(.01))
    residual = np.log(y.clip(.01)) - np.median(reference_oof, axis=1)
    query_scale = np.log(base_query.clip(.01)).reshape(-1, 2)
    reference_scale = np.median(reference_oof, axis=1)
    distance = np.abs(query_scale[:, None] - reference_scale[None]).mean(-1).clip(0, 3)
    outputs, stats = {}, []
    for amount in range(2):
        cutoff = float(np.quantile(y[:, amount], .75))
        high = y[:, amount] >= cutoff
        learned_tail = logistic(x_train, x_held, high)
        ordered = residual[:, amount].argsort()
        stats.append({'target_q75': cutoff, 'mean_probability': float(learned_tail.mean()),
                      'predictive_tail_probabilities': learned_tail.reshape(len(query), VIEWS)})
        for kind, prior in weights.items():
            weighted = prior.astype(np.float64) * np.exp(-1.25 * distance)
            weighted /= weighted.sum(1, keepdims=True)
            positive = weighted[:, high].sum(1).clip(1.e-10, 1. - 1.e-10)
            for conditioning in (0., .5, 1.):
                tail = (1 - conditioning) * positive + conditioning * learned_tail
                group_factor = np.where(high[None, :], (tail / positive)[:, None],
                                        ((1 - tail) / (1 - positive))[:, None])
                mixture = weighted * group_factor
                cdf = np.cumsum(mixture[:, ordered], axis=1)
                for q in QUANTILES:
                    ranks = (cdf < q).sum(1).clip(0, len(fit) - 1)
                    outputs[amount, kind, conditioning, q] = residual[ordered[ranks], amount].reshape(len(query), VIEWS)
    return outputs, stats


def corrected(original, signal, amount, strength):
    return original[..., amount] * np.exp(strength * signal.clip(-np.log(2), np.log(2)))


def run(output):
    data = Development.load(PREPARED)
    features, _, base = inputs(data)
    shape = covariates(data)
    records = {}
    output.mkdir(parents=True, exist_ok=True)
    for k, (fit, query) in enumerate(data.folds(SEED), 1):
        rows = np.searchsorted(data.train, query)
        estimators, _ = volume_energy_signals(data, features, shape, base, base[rows], fit, query)
        for key, value in estimators.items():
            records.setdefault(key, np.full(base.shape[:2], np.nan))[rows] = value
        print(f'Seed 7: fit tail mixture and extracted residuals for fold {k}/5.', flush=True)
    if any(not np.isfinite(v).all() for v in records.values()):
        raise ValueError('Train OOF is incomplete.')
    truth = data.targets[data.train, None, :]
    selected, baseline = {}, np.abs(base - truth).mean((0, 1))
    for amount, label in enumerate(('volume', 'energy')):
        scan = [{'settings': [amount, 'appearance', 0., .5], 'strength': 0., 'mae': float(baseline[amount])}]
        for key, signal in records.items():
            if key[0] != amount:
                continue
            for strength in (.125, .25, .5, .75):
                error = np.abs(corrected(base, signal, amount, strength) - truth[..., amount]).mean()
                scan.append({'settings': list(key), 'strength': strength, 'mae': float(error)})
        selected[label] = {'winner': min(scan, key=lambda row: row['mae']), 'scan': scan}
    atomic_json(output / 'training-lock.json', {'seed': SEED, 'dataset': data.fingerprint, 'folds': 5,
                'training_uses_measured_food_quantities': True, 'test_evaluations': 0,
                'development_used_for_selection': False, 'source_sha256': sha256(Path(__file__)),
                'baseline_oof': metrics(data, base, data.train), 'selected': selected})
    incumbent = open_ledger(INCUMBENT, data)
    estimates, eval_gate = volume_energy_signals(data, features, shape, base, incumbent, data.train, data.val)
    changed = incumbent.copy()
    for amount, label in enumerate(('volume', 'energy')):
        winner = selected[label]['winner']
        changed[..., amount] = corrected(incumbent, estimates[tuple(winner['settings'])], amount, winner['strength'])
        print(f'{label} training MAE {baseline[amount]:.3f} -> {winner["mae"]:.3f} with {winner["settings"]}.', flush=True)
    cases = {'incumbent': incumbent, 'locked_tail_mixture': changed,
             'locked_volume_only': np.stack((changed[..., 0], incumbent[..., 1]), -1),
             'locked_energy_only': np.stack((incumbent[..., 0], changed[..., 1]), -1)}
    scores = {}
    for key, estimate in cases.items():
        path = output / f'{key}.csv'
        save_predictions(path, data, estimate, data.val)
        score = metrics(data, estimate, data.val)
        scores[key] = {'metrics': score, 'ledger_sha256': sha256(path), 'paired_vs_incumbent': paired(data, incumbent, estimate)}
        print(f'{key}: {score["selection_score"]:.6%} ({score["volume_mae_ml"]:.3f} mL, {score["energy_mae_kcal"]:.3f} kcal).', flush=True)
    atomic_json(output / 'results.json', {'seed': SEED, 'dataset': data.fingerprint, 'test_evaluations': 0,
                'inference_images': 1, 'scores': scores, 'training_lock_sha256': sha256(output / 'training-lock.json'),
                'reference_sha256': sha256(INCUMBENT), 'gate': [{k: x[k] for k in ('target_q75', 'mean_probability')}
                                                           for x in eval_gate]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
