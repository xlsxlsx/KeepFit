"""Evaluate the smallest useful second-view budget using matched specimen pairs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase11_multiview as multi
from . import metafood3d_v2_paper_scale_transfer as phase6
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-selective-view-next-v1')
BUDGETS = (.05, .10, .20, .30)
OFFSETS = (3, 5, 7, 10, 13, 15, 17)
FUSIONS = ((.25, .50), (.50, .25), (.50, .50), (.50, .75), (.75, .50))
ACTIONS = [(a, *b) for a in OFFSETS for b in FUSIONS]
CORE = ACTIONS.index((10, .50, .50))
MIDWEIGHT = [i for i, action in enumerate(ACTIONS) if action[1:] == (.50, .50)]


def candidates(available):
    return np.stack([available * (1 - np.array((v, e))) + np.roll(available, -offset, axis=1) * np.array((v, e))
                     for offset, v, e in ACTIONS], axis=2)


def features(full, contour):
    base = multi.design(full, contour)
    log = base[..., :2]
    area = base[..., 3]
    details = np.stack((log[..., 0] ** 2, log[..., 1] ** 2, area ** 2,
                        log[..., 0] * area, log[..., 1] * area, log[..., 0] * log[..., 1]), -1)
    return np.concatenate((base, details), -1)


def regression(x, y, queries, penalty):
    z = x.reshape(-1, x.shape[-1])
    y = y.reshape(-1, y.shape[-1])
    center = np.median(z, axis=0)
    spread = z.std(0).clip(.04)
    z = ((z - center) / spread).clip(-5., 5.)
    intercept = y.mean(0)
    coefficient = np.linalg.solve(z.T @ z + penalty * len(z) * np.eye(z.shape[-1]), z.T @ (y - intercept))
    return ((queries - center) / spread).clip(-5., 5.) @ coefficient + intercept


def gain_model(x, quantities, all_actions, y, normalizer, query_x):
    errors = np.abs(quantities - y[:, None, :]) / normalizer
    gain = (errors[:, :, None] - np.abs(all_actions - y[:, None, None, :]) / normalizer).mean(-1) * 100.
    first_error = np.log1p(errors.mean(-1) * 100.)[..., None]
    cap = np.quantile(np.abs(gain), .95, axis=(0, 1))
    forecast = {'current-error': regression(x, first_error, query_x, .12)[..., 0]}
    for name, alpha in [('relaxed', .08), ('regularized', .35)]:
        forecast[name] = regression(x, gain.clip(-cap, cap), query_x, alpha)
    return forecast


def search_scores(model, starting, fixed_winner):
    rows = {'high-volume': (starting[..., 0], np.full(starting.shape[:2], CORE)),
            'current-error': (model['current-error'], np.full(starting.shape[:2], CORE))}
    for name in ('relaxed', 'regularized'):
        value = model[name]
        rows[f'{name}-opposite'] = (value[..., CORE], np.full(starting.shape[:2], CORE))
        rows[f'{name}-fixed-action'] = (value[..., fixed_winner], np.full(starting.shape[:2], fixed_winner))
        for key, actions in [('direction', MIDWEIGHT), ('direction-and-mix', np.arange(len(ACTIONS)))]:
            score = value[..., actions]
            action = np.asarray(actions)[score.argmax(-1)]
            rows[f'{name}-{key}'] = (score.max(-1), action)
    return rows


def pick(score, fraction):
    order = np.argsort(-score.ravel(), kind='stable')
    mask = np.zeros(score.size, bool)
    mask[order[:round(score.size * fraction)]] = True
    return mask.reshape(score.shape)


def outcome(start, candidates, requested, asked):
    i, j = np.indices(requested.shape)
    replacements = candidates[i, j, requested]
    return np.where(asked[..., None], replacements, start)


def ranges(data, fit, held):
    upper, inside = np.zeros((2, len(held), 2), bool)
    for label in np.unique(data.classes[held]):
        found = data.classes[held] == label
        donors = data.targets[fit[data.classes[fit] == label]]
        if len(donors):
            actual = data.targets[held[found]]
            upper[found] = actual > donors.max(0)
            inside[found] = (actual >= donors.min(0)) & (actual <= donors.max(0))
    return upper, inside


def strata(truth, initial, prediction, ask, scales, upper, inside):
    error = np.abs(prediction - truth[:, None])
    delta = error - np.abs(initial - truth[:, None])
    result = {'moved_rows': int(ask.sum()), 'extra_images_pct': float(100. * ask.mean()),
              'mae_ml_kcal': error.mean((0, 1)).tolist(), 'mae_delta_ml_kcal': delta.mean((0, 1)).tolist(),
              'composite_pct': float(100. * (error / scales).mean()), 'delta_pp': float(100. * (delta / scales).mean()),
              'mape_pct': [], 'mape_delta_pp': [], 'above_class_max': [], 'within_class_range': []}
    improved = (delta / scales).mean(-1) < 0
    result['edits_that_improved_each_food_view_fraction'] = float(improved[ask].mean()) if ask.any() else None
    impact = (delta / scales).mean((1, 2)) * 100.
    if len(impact) > 1:
        largest = int(np.abs(impact).argmax())
        result['delta_excluding_largest_object_pp'] = float(np.delete(impact, largest).mean())
    for t in range(2):
        valid = truth[:, t] > 0.
        result['mape_pct'].append(float(100. * (error[valid, :, t] / truth[valid, t, None]).mean()))
        result['mape_delta_pp'].append(float(100. * (delta[valid, :, t] / truth[valid, t, None]).mean()))
        for kind, subset in [('above_class_max', upper), ('within_class_range', inside)]:
            keep = subset[:, t]
            result[kind].append({'objects': int(keep.sum()), 'mae': float(error[keep, :, t].mean()) if keep.any() else None,
                                 'mae_delta': float(delta[keep, :, t].mean()) if keep.any() else None})
    return result


def fixed_action(candidate, truth, normalizer):
    labels = (np.abs(candidate - truth[:, None, None]) / normalizer).mean((0, 1, 3))
    return int(np.argmin(labels))


def fit_policies(data, aligned, options, x, normalizer):
    y = data.targets[data.train].astype(np.float64)
    oof = {}
    ranges_high, ranges_inside = np.zeros((2, len(y), 2), bool)
    groups = []
    for fit, held in data.folds(7):
        k, h = (np.searchsorted(data.train, ids) for ids in (fit, held))
        assert not np.intersect1d(k, h).size
        groups.append(h)
        ranges_high[h], ranges_inside[h] = ranges(data, fit, held)
        model = gain_model(x[k], aligned[k], options[k], y[k], normalizer, x[h])
        one = fixed_action(options[k], y[k], normalizer)
        scored = search_scores(model, aligned[h], one)
        for arm, (score, action) in scored.items():
            a, b = oof.setdefault(arm, (np.full(aligned.shape[:2], np.nan), np.full(aligned.shape[:2], -1)))
            a[h], b[h] = score, action
    if not all(np.isfinite(s).all() and np.min(a) >= 0 for s, a in oof.values()):
        raise ValueError('Missing sample in held training results.')
    table = {}
    for budget in BUDGETS:
        variants = {}
        for arm, (score, action) in oof.items():
            request = np.zeros(score.shape, bool)
            for h in groups:
                request[h] = pick(score[h], budget)
            updated = outcome(aligned, options, action, request)
            report = strata(y, aligned, updated, request, normalizer, ranges_high, ranges_inside)
            e = (np.abs(updated - y[:, None]) - np.abs(aligned - y[:, None])) / normalizer
            group_delta = [float(100. * e[g].mean()) for g in groups]
            rule = (report['delta_pp'] < 0. and sum(v < 0. for v in group_delta) >= 4
                    and max(report['mae_delta_ml_kcal']) <= 0. and max(report['mape_delta_pp']) <= 0.
                    and all(x['mae_delta'] is not None and x['mae_delta'] <= 0. for x in report['within_class_range'] + report['above_class_max']))
            cutoff = float(np.quantile(score, 1. - budget, method='higher'))
            variants[arm] = {'numerically_safe': rule, 'fold_delta_pp': group_delta, 'threshold': cutoff, **report}
        accepted = [k for k in variants if variants[k]['numerically_safe']]
        best = min(accepted, key=lambda k: variants[k]['delta_pp'], default=None)
        table[str(budget)] = {'choice': best, 'methods': variants}
    return table, oof


def load(data):
    multi.verify_order(data)
    approximate, slots, older = multi.train_reference(data)
    precise, signed_slots = phase6.base_oof(data)
    np.testing.assert_array_equal(slots, signed_slots)
    row = np.arange(len(data.train))[:, None], slots
    difference = np.abs(approximate[row][..., 0] - precise)
    approximate[(*row, 0)] = precise
    panel = candidates(approximate)
    contour, checksum = multi.clean_features(data)
    exact = approximate[row]
    x = features(exact, contour[data.train][row])
    sources = {'dataset': data.fingerprint, 'script_sha256': sha256(__file__), 'phase6_ledger_sha256': sha256(phase6.REFERENCE),
               'older_train_reference_sha256': older, 'signed_outline_sha256': checksum, 'exact_first_slots': int(slots.size),
               'older_first_volume_delta_mae_ml': float(difference.mean()), 'train_unscored_views_per_object_are_proxy': 17,
               'view_count': VIEWS, 'action_indices': ACTIONS, 'budgets': BUDGETS, 'historical_test_evaluations': 0}
    return exact, panel[row], x, contour, sources


def run(stage):
    data = Development.load(PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, options, train_x, contour, inputs = load(data)
    scale = data.targets[data.train].mean(0, dtype=np.float64)
    lock = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        decision, oof = fit_policies(data, train, options, train_x, scale)
        archive = OUTPUT / 'training-oof.npz'
        np.savez_compressed(archive, training_ids=data.train, **{k + name: arr for name, val in oof.items()
                           for k, arr in zip(('score_', 'action_'), val, strict=True)})
        atomic_json(lock, {**inputs, 'decisions': decision, 'oof_sha256': sha256(archive), 'development_evaluations': 0})
        print({budget: row['choice'] for budget, row in decision.items()}, flush=True)
        return

    signed = read_json(lock)
    if any(signed[k] != value for k, value in {**inputs, 'action_indices': [list(i) for i in ACTIONS], 'budgets': list(BUDGETS)}.items()) or sha256(OUTPUT / 'training-oof.npz') != signed['oof_sha256']:
        raise ValueError('The training-only decision or the input artifacts changed.')
    base = open_ledger(phase6.REFERENCE, data)
    staged = candidates(base)
    y = data.targets[data.val].astype(np.float64)
    truth = data.targets[data.train].astype(np.float64)
    model = gain_model(train_x, train, options, truth, scale, features(base, contour[data.val]))
    action_fixed = fixed_action(options, truth, scale)
    scored = search_scores(model, base, action_fixed)
    upper, inside = ranges(data, data.train, data.val)
    comparison = {'always-one': metrics(data, base, data.val), 'always-opposite': metrics(data, staged[:, :, CORE], data.val),
                  'strongest_fixed_action_from_training': ACTIONS[action_fixed], 'budgets': {}}
    results = []
    for budget, policies in signed['decisions'].items():
        budget = float(budget)
        key = str(budget)
        comparison['budgets'][key] = {'oof_choice': policies['choice'], 'diagnostic_by_policy_with_equal_count': {}}
        output = comparison['budgets'][key]
        for name, (score, action) in scored.items():
            asked = pick(score, budget)
            prediction = outcome(base, staged, action, asked)
            report = strata(y, base, prediction, asked, scale, upper, inside)
            report['paired_vs_phase6'] = paired(data, base, prediction)
            output['diagnostic_by_policy_with_equal_count'][name] = report
            if name != policies['choice']:
                continue
            for route, mask in [('equal-count', asked), ('training-threshold', score >= policies['methods'][name]['threshold'])]:
                update = outcome(base, staged, action, mask)
                np.testing.assert_array_equal(update[~mask], base[~mask])
                path = OUTPUT / f'{route}-{key}.csv'
                save_predictions(path, data, update, data.val)
                np.testing.assert_array_equal(open_ledger(path, data), update)
                result = strata(y, base, update, mask, scale, upper, inside)
                result.update({'paired_vs_phase6': paired(data, base, update), 'ledger_sha256': sha256(path),
                               'offset_use': {str(d): sum(ACTIONS[a][0] == d for a in action[mask]) for d in OFFSETS}})
                output[route] = result
                for i, index in enumerate(data.val):
                    specimen = data.objects[index]
                    for j, image in enumerate(specimen['views']):
                        offset, v, e = ACTIONS[action[i, j]] if mask[i, j] else (0, 0., 0.)
                        second = specimen['views'][(j + offset) % VIEWS] if offset else ''
                        results.append((specimen['object_id'], image, second, key, route, offset, v, e))
    ledger = OUTPUT / 'selected-view-pairs.csv'
    with ledger.open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('object_id', 'first_rgb', 'second_rgb', 'budget', 'route', 'offset', 'volume_weight', 'energy_weight'))
        writer.writerows(results)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'training_lock_sha256': sha256(lock),
                'paired_view_ledger_sha256': sha256(ledger), 'comparison': comparison,
                'development_evaluations': 1, 'historical_test_evaluations': 0})
    print({b: {'winner': r['oof_choice'], 'equal': r.get('equal-count', {}).get('composite_pct'),
               'locked': r.get('training-threshold', {}).get('composite_pct'),
               'extra': r.get('training-threshold', {}).get('extra_images_pct')} for b, r in comparison['budgets'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
