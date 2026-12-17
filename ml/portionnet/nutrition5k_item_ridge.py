"""Matched strongly regularized linear controls for the frozen RGB item-weight head."""

import argparse
import csv
import math
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .common import atomic_json, fingerprint, read_json, sha256
from .compare_subset import save_csv
from .nutrition5k_item_geometry_distill import fit as fit_fold_mlp
from .nutrition5k_item_region_ablation import CLASS_INDEX, EPOCHS, GRAM_COEFFICIENT, RUN as BASELINE
from .nutrition5k_item_weight import SEEDS, head
from .nutrition5k_item_weight_bias import individual_losses
from .stability_study import log


DATA = Path('research/portionnet/item-ridge-v1')
RUN = Path('models/portionnet/runs/nutrition5k-item-ridge-v1')
PENALTIES = (.03, .1, .3, 1., 3., 10., 30., 100.)
LINEAR = ('ridge', 'linear_matched_loss')
ARMS = {'whole_rgb_mlp': list(SEEDS), 'ridge': [0], 'linear_matched_loss': [0], 'training_class_median': [0]}
CLASS_SHARED_FRACTION = .5


def read_input(directory):
    metadata = directory / 'rows.json'
    features = directory / 'features.npz'
    audit = read_json(directory / 'feature-audit.json')
    assert audit['rows_sha256'] == sha256(metadata) and audit['output_sha256'] == sha256(features)
    rows = read_json(metadata)['rows']
    with np.load(features, allow_pickle=False) as archive:
        assert archive['sample_ids'].tolist() == [row['sample_id'] for row in rows]
        rgb = archive['full_rgb']
    assert rgb.shape == (len(rows), 1280) and np.isfinite(rgb).all()
    assert len({row['sample_id'] for row in rows}) == len(rows)
    by_split = {key: [i for i, row in enumerate(rows) if row['split'] == key]
                for key in ('train', 'val', 'coverage_holdout', 'ranking_holdout')}
    assert [len(ids) for ids in by_split.values()] == [68, 23, 12, 32]
    for left, right in combinations(by_split.values(), 2):
        assert not {rows[i]['date_group'] for i in left} & {rows[i]['date_group'] for i in right}
        assert not {rows[i]['dish_id'] for i in left} & {rows[i]['dish_id'] for i in right}
    return rows, rgb, by_split


def grams(log_weights):
    return np.expm1(log_weights).clip(min=0)


def matched_loss_solution(basis, target_g, prior_g, alpha, initial):
    design, truth, prior = (torch.from_numpy(value) for value in (basis, target_g, prior_g))
    prior_log = prior.log1p()
    coefficients = torch.tensor(initial, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coefficients], max_iter=100, tolerance_grad=1e-9,
                                  tolerance_change=1e-13, line_search_fn='strong_wolfe')
    penalty = alpha / len(prior)

    def closure():
        optimizer.zero_grad(set_to_none=True)
        log_mass = prior_log + design @ coefficients
        _, log_loss, gram_loss = individual_losses(log_mass, truth, prior)
        objective = (log_loss + GRAM_COEFFICIENT * gram_loss).mean()
        regularized = objective + .5 * penalty * coefficients.square().sum()
        regularized.backward()
        return regularized

    optimizer.step(closure)
    objective = float(closure().detach())
    gradient = float(coefficients.grad.abs().max())
    assert math.isfinite(objective) and gradient < 5e-6, (alpha, objective, gradient)
    return coefficients.detach().numpy(), objective, gradient


def evaluate_linear(rgb, truth, classes, train, query, penalties):
    train, query = np.asarray(train), np.asarray(query)
    present = set(classes[train])
    medians = {int(key): float(np.median(truth[train][classes[train] == key])) for key in present}
    q3 = {int(key): float(np.quantile(truth[train][classes[train] == key], .75)) for key in present}
    query = query[np.isin(classes[query], list(present))]
    center = rgb[train].mean(axis=0)
    scale = rgb[train].std(axis=0).clip(min=.1)
    z = (rgb[train] - center) / scale
    query_z = (rgb[query] - center) / scale
    appearance = z @ z.T + 1.
    baseline_scale = np.diag(appearance).mean()
    class_kernel = CLASS_SHARED_FRACTION + (1 - CLASS_SHARED_FRACTION) * (classes[train, None] == classes[train])
    query_class_kernel = CLASS_SHARED_FRACTION + (1 - CLASS_SHARED_FRACTION) * (classes[query, None] == classes[train])
    kernel = appearance * class_kernel / baseline_scale
    cross = (query_z @ z.T + 1.) * query_class_kernel / baseline_scale
    s, u = np.linalg.eigh(kernel)
    supported = s > 1e-10
    assert s.min() > -1e-8 and supported.any()
    s, u = s[supported], u[:, supported]
    basis = u * np.sqrt(s)
    maps = cross @ (u / np.sqrt(s))
    train_prior = np.array([medians[int(key)] for key in classes[train]])
    query_prior = np.array([medians[int(key)] for key in classes[query]])
    residual = np.log1p(truth[train]) - np.log1p(train_prior)
    outputs, fitted = {}, {}
    for alpha in penalties:
        coef = np.sqrt(s) * (u.T @ residual) / (s + alpha)
        w, objective, gradient = matched_loss_solution(basis, truth[train], train_prior, alpha, coef)
        expected = basis @ coef
        np.testing.assert_allclose(expected, kernel @ np.linalg.solve(kernel + alpha * np.eye(len(train)), residual),
                                   rtol=1e-8, atol=1e-9)
        outputs[alpha] = dict(zip(LINEAR, (grams(np.log1p(query_prior) + maps @ coef),
                                          grams(np.log1p(query_prior) + maps @ w)), strict=True))
        fitted[alpha] = {'kernel_effective_df_for_ridge': float((s / (s + alpha)).sum()),
                         'rank': int(len(s)), 'solver_objective': objective, 'solver_max_gradient': gradient}
    return {'ids': query, 'predictions': outputs, 'median': medians, 'q3': q3, 'fit': fitted}


def date_scores(fits, outer_date, dates, truth, by_date):
    scores = {arm: {} for arm in LINEAR}
    absent = []
    for alpha in PENALTIES:
        for arm in LINEAR:
            losses = {}
            for date in dates:
                if date == outer_date:
                    continue
                key = tuple(sorted((outer_date, date))) if outer_date else (date,)
                fitted = fits[key]
                ids = fitted['ids']
                mask = np.isin(ids, by_date[date])
                missing = set(by_date[date]) - set(ids[mask])
                if missing:
                    absent.extend((date, int(i)) for i in missing)
                if mask.any():
                    errors = fitted['predictions'][alpha][arm][mask] - truth[ids[mask]]
                    losses[date] = float(np.abs(errors).mean())
            assert losses
            scores[arm][alpha] = {'date_equal_mae_g': mean(losses.values()), 'held_date_mae_g': losses}
    choice = {arm: min(values, key=lambda a: (values[a]['date_equal_mae_g'], -a)) for arm, values in scores.items()}
    return choice, scores, sorted(set(absent))


def predict_mlp(padded, classes):
    archives = {}
    cfg = read_json(BASELINE / 'config.json')
    with (BASELINE / 'checkpoint-predictions.csv').open(encoding='utf-8', newline='') as source:
        old = [r for r in csv.DictReader(source) if r['arm'] == 'whole_rgb' and int(r['epoch']) == EPOCHS]
    for seed in SEEDS:
        path = BASELINE / f'whole_rgb-seed{seed}.pt'
        stored = torch.load(path, map_location=padded.device, weights_only=True)
        assert (stored['arm'], stored['seed'], stored['epoch']) == ('whole_rgb', seed, EPOCHS)
        assert stored['config_fingerprint'] == fingerprint(cfg)
        model = head(padded.shape[1]).to(padded.device).eval()
        model.load_state_dict(stored['weight'])
        tags = torch.tensor(classes, device=padded.device)
        median = torch.tensor([stored['training_class_medians_g'][key] for key in CLASS_INDEX], device=padded.device)
        with torch.inference_mode():
            log_mass = model((padded - stored['mean']) / stored['scale']).gather(1, tags[:, None]).squeeze(1)
            prediction = torch.expm1(log_mass + median[tags].log1p()).clamp_min(0).cpu().numpy()
        archives[seed] = (prediction, sha256(path))
    return archives, old


def prediction_row(row, arm, seed, prediction, median, q3, split):
    return {
        'arm': arm, 'seed': seed, 'split': split, 'sample_id': row['sample_id'], 'dish_id': row['dish_id'],
        'date_group': row['date_group'], 'class_key': row['class_key'], 'truth_g': row['weight_g'],
        'prediction_g': float(prediction), 'train_class_median_g': median, 'train_class_q3_g': q3,
        'pair_id': row.get('pair_id', ''), 'pair_side': row.get('pair_side', ''),
    }


def run(args):
    torch.set_num_threads(2)
    rows, raw, splits = read_input(args.data)
    rgb = raw.astype(np.float64)
    truth = np.array([row['weight_g'] for row in rows], dtype=np.float64)
    classes = np.array([CLASS_INDEX[row['class_key']] for row in rows])
    train = splits['train']
    dates = sorted({rows[i]['date_group'] for i in train})
    by_date = {date: [i for i in train if rows[i]['date_group'] == date] for date in dates}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    full = torch.from_numpy(raw).to(device)
    padded = torch.cat((full, full.new_zeros((len(rows), 1281))), dim=1)
    config = {
        'rows': rows, 'arms': ARMS, 'epochs': EPOCHS, 'seeds': list(SEEDS), 'penalty_grid': list(PENALTIES),
        'official_test_evaluations': 0, 'data_sha256': sha256(args.data / 'features.npz'),
        'rows_sha256': sha256(args.data / 'rows.json'), 'trainer_sha256': sha256(Path(__file__)),
        'criterion': 'Minimum mean gram MAE with capture dates equally weighted; ties favor stronger penalty.',
        'feature_kernel': 'linear kernel with regularized intercept; .5 shared and .5 matching class; normalized mean diagonal.',
        'targets': 'log1p grams relative to class training median, std floor .1 and train-only population mean/scale.',
        'objectives': {'ridge': 'mean(half squared error of log1p grams)',
                       'linear_matched_loss': 'existing log and normalized-grams SmoothL1 combined loss',
                       'penalty': '.5 * alpha / n * squared norm of kernel coefficient in orthonormal feature space'},
        'mlp': 'Frozen E50 weights for final score; rerun same architecture and 50 epoch loss/schedule in outer train date folds.',
    }
    args.run.mkdir(parents=True, exist_ok=False)
    atomic_json(args.run / 'config.json', config)
    log('强正则线性对照开始，用 9 个训练日期选择正则并执行双层逐日留出。')
    fits = {}
    for days in [(date,) for date in dates] + list(combinations(dates, 2)):
        query = sorted(i for d in days for i in by_date[d])
        keep = sorted(set(train) - set(query))
        fits[days] = evaluate_linear(rgb, truth, classes, keep, query, PENALTIES)
    chosen, cv, final_skips = date_scores(fits, None, dates, truth, by_date)
    assert not final_skips
    final = evaluate_linear(rgb, truth, classes, train, list(range(len(rows))), sorted(set(chosen.values())))
    assert final['ids'].tolist() == list(range(len(rows)))
    mlp, archived = predict_mlp(padded, classes)
    index = {row['sample_id']: i for i, row in enumerate(rows)}
    errors = [abs(float(r['prediction_g']) - float(mlp[int(r['seed'])][0][index[r['sample_id']]]))
              for r in archived]
    assert len(errors) == (len(train) + len(splits['val'])) * len(SEEDS) and max(errors) < .003
    predictions, oof, nested = [], [], {}
    for i, row in enumerate(rows):
        prior, q3 = (final[key][classes[i]] for key in ('median', 'q3'))
        choices = [('whole_rgb_mlp', seed, pred[0][i]) for seed, pred in mlp.items()]
        choices += [(arm, 0, final['predictions'][chosen[arm]][arm][i]) for arm in LINEAR]
        choices.append(('training_class_median', 0, prior))
        predictions.extend(prediction_row(row, arm, seed, value, prior, q3, row['split'])
                           for arm, seed, value in choices)
    for date in dates:
        inner, scores, rejected = date_scores(fits, date, dates, truth, by_date)
        outer = fits[(date,)]
        held = by_date[date]
        remaining = sorted(set(train) - set(held))
        assert outer['ids'].tolist() == held
        estimates = {seed: grams(fit_fold_mlp(padded, rows, remaining, held, seed)[0].astype(np.float64))
                     for seed in SEEDS}
        for k, i in enumerate(held):
            prior, q3 = (outer[key][classes[i]] for key in ('median', 'q3'))
            choices = [('whole_rgb_mlp', seed, pred[k]) for seed, pred in estimates.items()]
            choices += [(arm, 0, outer['predictions'][inner[arm]][arm][k]) for arm in LINEAR]
            choices.append(('training_class_median', 0, prior))
            oof.extend(prediction_row(rows[i], arm, seed, value, prior, q3, 'oof') for arm, seed, value in choices)
        nested[date] = {'selected_alphas': inner, 'grid': scores,
                        'inner_rows_without_class_support': [{'date': d, 'sample_id': rows[i]['sample_id']}
                                                             for d, i in rejected]}
        log(f'强正则线性对照完成训练日 {date} 的外层留出，{len(held)} 项。')
    save_csv(args.run / 'predictions.csv', predictions)
    save_csv(args.run / 'oof-predictions.csv', oof)
    atomic_json(args.run / 'regularization-audit.json', {
        'chosen': chosen, 'train_only_grid': cv, 'nested_folds': nested,
        'final_fit': {arm: final['fit'][chosen[arm]] for arm in LINEAR},
        'baseline_checkpoint_sha256': {str(seed): pair[1] for seed, pair in mlp.items()},
        'baseline_max_prediction_difference_g': max(errors),
        'verified_prediction_rows': len(predictions), 'verified_oof_rows': len(oof),
    })
    log(f'强正则线性对照完成，岭回归 α={chosen["ridge"]}，原损失线性头 α={chosen["linear_matched_loss"]}。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--data', type=Path, default=DATA)
    run(parser.parse_args())
