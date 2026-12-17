"""Evaluate selective measured mass on separately held ECUSTFD food specimens."""

import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase3_reference as source
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-selective-external-v1')
SIGNED = Path('research/portionnet/portionnet-camera-reference-v1')
BUDGETS = (.10, .20, .30)
BIASES = (-.20, -.10, -.05, 0., .05, .10, .20)
TRAIN_NOISE = (-.10, -.05, 0., .05, .10, 'rounded10')
EVALUATION_NOISE = (*BIASES, 'rounded5', 'rounded10', 'rounded25')
DENSITY = ('class-ratio', 'class-ratio-calibrated')
FUSIONS = (.5, .75, 1.)
POLICIES = ('largest-base', 'largest-frame', 'frame-disagreement', 'expected-gain')
SIMPLE = ('largest-base', 'class-ratio', 1.)


def load_signed():
    rows, _, hashes = source.read_manifest()
    folds = source.splits(rows)
    protocol = read_json(SIGNED / 'protocol.json')
    receipt = read_json(SIGNED / 'results.json')
    predictions = SIGNED / 'predictions.csv'
    if (protocol['manifest_sha256'] != hashes['manifest_sha256'] or
            protocol['specimens'] != [r['specimen_id'] for r in rows] or
            protocol['folds'] != folds.tolist() or receipt['ledger_sha256'] != sha256(predictions) or
            receipt['protocol_sha256'] != sha256(SIGNED / 'protocol.json')):
        raise ValueError('Expected the external real-photo manifest, predictions and original frozen folds.')
    with predictions.open(encoding='utf-8', newline='') as handle:
        ledger = {r['specimen_id']: r for r in csv.DictReader(handle) if float(r['zoom']) == 1.}
    expected = np.asarray([[float(r['volume_ml']), float(r['mass_g'])] for r in rows])
    reference = np.asarray([float(ledger[r['specimen_id']]['class-median_ml']) for r in rows])
    photo = []
    for i, row in enumerate(rows):
        audit = ledger[row['specimen_id']]
        if (int(audit['fold']) != folds[i] or float(audit['truth_ml']) != expected[i, 0] or
                float(audit['truth_g']) != expected[i, 1]):
            raise ValueError('Original photo labels and fold identity differ.')
        material = (source.DATASET / row['image_path']).read_bytes()
        if source.git_hash(material) != row['image_blob_sha1']:
            raise ValueError(f'Photo does not match the signed author blob: {row["specimen_id"]}')
        box = source.box(row, 'food')
        extent = box[2:] - box[:2]
        plane = float(row['image_width']) * float(row['image_height'])
        photo.append((np.log(np.prod(extent) / plane) / 2, np.log(extent[0] / extent[1]), row['view'] == 'top'))
    if not (expected > 0.).all():
        raise ValueError('Positive labels are required to calculate density and MAPE.')
    return rows, folds, expected, reference, np.asarray(photo), {**hashes, 'source_ledger_sha256': sha256(predictions),
                                  'source_protocol_sha256': sha256(SIGNED / 'protocol.json')}


def regress(x, y, q, penalty):
    center = x.mean(0)
    spread = x.std(0).clip(.05)
    x = ((x - center) / spread).clip(-5, 5)
    q = ((q - center) / spread).clip(-5, 5)
    shift = y.mean()
    weights = np.linalg.solve(x.T @ x + penalty * len(x) * np.eye(x.shape[1]), x.T @ (y - shift))
    return shift + q @ weights


def context(fit, held, truth, names, photo):
    class_prior = np.array([np.median(truth[fit[names[fit] == name], 0]) for name in names[held]])
    size = np.array([np.median(photo[fit[names[fit] == name], 0]) for name in names[held]])
    cutoff = np.array([np.quantile(truth[fit[names[fit] == name], 0], .75) for name in names[held]])
    categories, index = np.unique(names[fit], return_inverse=True)
    class_view = np.column_stack((np.eye(len(categories))[index], photo[fit, 2]))
    _, position = np.unique(np.r_[categories, names[held]], return_inverse=True)
    if not set(names[held]).issubset(categories):
        raise ValueError('An external test class had no training specimen.')
    held_classes = np.column_stack((np.eye(len(categories))[position[len(categories):]], photo[held, 2]))
    mean = photo[fit, 0].mean()
    spread = max(photo[fit, 0].std(), .05)
    x = np.column_stack((class_view, (photo[fit, 0] - mean) / spread))
    q = np.column_stack((held_classes, (photo[held, 0] - mean) / spread))
    l2 = np.zeros(x.shape[1])
    l2[-1] = np.sqrt(.1 * len(fit))
    w, *_ = np.linalg.lstsq(np.vstack((x, l2)), np.r_[np.log1p(truth[fit, 0]), 0.], rcond=None)
    frame = np.expm1((q @ w).clip(0.))
    log_difference = np.log1p(frame) - np.log1p(class_prior)
    density = np.array([np.median(np.log(truth[fit[names[fit] == name], 0] / truth[fit[names[fit] == name], 1]))
                        for name in names[held]])
    features = np.column_stack((np.log1p(class_prior), np.log1p(frame), log_difference, np.abs(log_difference),
                                photo[held, 0] - size, np.abs(photo[held, 0] - size), photo[held, 1:], density))
    return class_prior, frame, features, cutoff


def corrected(fit, held, truth, names, photo, noise, method, fraction, base):
    grams = truth[held, 1].copy()
    if isinstance(noise, str):
        step = float(noise.removeprefix('rounded'))
        grams = (np.round(grams / step) * step).clip(1.)
    else:
        grams *= 1. + noise
    ratios = np.log(truth[fit, 0] / truth[fit, 1])
    labels = names[fit]
    offsets = {name: (np.median(ratios[labels == name]), np.median(np.log(truth[fit[labels == name], 1])),
                      np.median(photo[fit[labels == name], 0])) for name in np.unique(labels)}
    to_array = lambda loc: np.asarray([offsets[names[i]] for i in loc])
    reference = to_array(held)
    log_estimate = np.log(grams) + reference[:, 0]
    if method == 'class-ratio-calibrated':
        known = to_array(fit)
        x = np.column_stack((np.log(truth[fit, 1]) - known[:, 1], photo[fit, 0] - known[:, 2], photo[fit, 2]))
        q = np.column_stack((np.log(grams) - reference[:, 1], photo[held, 0] - reference[:, 2], photo[held, 2]))
        log_estimate += regress(x, ratios - known[:, 0], q, .25)
    return base * (1. - fraction) + fraction * np.exp(log_estimate)


def gained(fit, held, truth, names, photo, method, weight, base):
    forecasts = np.stack([corrected(fit, held, truth, names, photo, n, method, weight, base) for n in TRAIN_NOISE])
    return np.abs(base - truth[held, 0]) - np.abs(forecasts - truth[held, 0]).mean(0)


def scores(fit, held, folds, truth, names, photo, method, fraction):
    base, frame, info, size = context(fit, held, truth, names, photo)
    known, label = [], []
    for fold in np.unique(folds[fit]):
        a, b = fit[folds[fit] != fold], fit[folds[fit] == fold]
        prior, _, attributes, _ = context(a, b, truth, names, photo)
        known.append(attributes)
        label.append(gained(a, b, truth, names, photo, method, fraction, prior))
    values = {
        'largest-base': base, 'largest-frame': frame, 'frame-disagreement': np.abs(frame - base),
        'expected-gain': regress(np.concatenate(known), np.concatenate(label), info, .35),
    }
    return base, values, size


def top(values, quota):
    selected = np.zeros(len(values), bool)
    if quota:
        selected[np.argsort(-values, kind='stable')[:quota]] = True
    return selected


def training_candidates(fit, folds, truth, names, photo):
    result = {b: [] for b in BUDGETS}
    for method in DENSITY:
        for weight in FUSIONS:
            fragments = []
            for i in np.unique(folds[fit]):
                inner, held = fit[folds[fit] != i], fit[folds[fit] == i]
                base, priorities, _ = scores(inner, held, folds, truth, names, photo, method, weight)
                fragments.append((priorities, gained(inner, held, truth, names, photo, method, weight, base)))
            for budget in BUDGETS:
                for policy in POLICIES:
                    gains = [float(np.where(top(s[policy], round(len(y) * budget)), y, 0.).mean()) for s, y in fragments]
                    result[budget].append({'rule': (policy, method, weight), 'mean_gain_ml': float(np.mean(gains)),
                                           'winning_inner_folds': sum(x > 0. for x in gains)})
    return result


def chosen(candidates):
    return max((x for x in candidates if x['winning_inner_folds'] >= 2), key=lambda r: r['mean_gain_ml'],
               default={'rule': SIMPLE, 'mean_gain_ml': 0., 'winning_inner_folds': 0})


def quotas(folds, budget):
    counts = np.bincount(folds)
    allocation = np.floor(counts * budget).astype(int)
    spare = int(round(len(folds) * budget) - allocation.sum())
    remainder = counts * budget - allocation
    allocation[np.argsort(-remainder, kind='stable')[:spare]] += 1
    return allocation


def main():
    rows, folds, truth, reference, photo, receipts = load_signed()
    names = np.asarray([r['food_class'] for r in rows])
    source_results = read_json(SIGNED / 'results.json')
    base_abs = np.abs(reference - truth[:, 0])
    if abs(float(base_abs.mean()) - source_results['study']['class-median']['by_zoom']['1.00']['mae_ml_g'][0]) > 1e-10:
        raise ValueError('Fold-local class median does not reproduce the signed prior.')
    labels = ('train-selected', 'simple-largest', 'uniform-random-expectation')
    predictions = {b: {arm: {str(n): np.full(len(rows), np.nan) for n in EVALUATION_NOISE} for arm in labels} for b in BUDGETS}
    selected = {b: {arm: np.zeros(len(rows), dtype=bool) for arm in labels[:2]} for b in BUDGETS}
    full = {str(n): np.full(len(rows), np.nan) for n in EVALUATION_NOISE}
    decisions, tail = {}, np.zeros(len(rows), dtype=bool)
    for fold in np.unique(folds):
        fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        candidates = training_candidates(fit, folds, truth, names, photo)
        decisions[str(fold)] = {str(b): {'selected': chosen(table), 'training_candidates': table} for b, table in candidates.items()}
        base, _, _, cutoff = context(fit, held, truth, names, photo)
        np.testing.assert_array_equal(base, reference[held])
        tail[held] = truth[held, 0] > cutoff
        for noise in EVALUATION_NOISE:
            full[str(noise)][held] = corrected(fit, held, truth, names, photo, noise, 'class-ratio', 1., base)
        for budget in BUDGETS:
            count = quotas(folds, budget)[fold]
            for arm, option in (('train-selected', chosen(candidates[budget])['rule']), ('simple-largest', SIMPLE)):
                policy, density, weight = option
                _, priorities, _ = scores(fit, held, folds, truth, names, photo, density, weight)
                flag = top(priorities[policy], count)
                selected[budget][arm][held] = flag
                for noise in EVALUATION_NOISE:
                    v = corrected(fit, held, truth, names, photo, noise, density, weight, base)
                    predictions[budget][arm][str(noise)][held] = np.where(flag, v, base)
            for noise in EVALUATION_NOISE:
                # The expected absolute error of a random no-replacement budget is a mixture of errors,
                # not the error of a weighted average of predicted volumes.
                predictions[budget]['uniform-random-expectation'][str(noise)][held] = ((1. - count / len(held)) * base_abs[held]
                            + count / len(held) * np.abs(full[str(noise)][held] - truth[held, 0]))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {**receipts, 'dataset': 'ECUSTFD original real photos', 'script_sha256': sha256(__file__),
                'folds': {r['specimen_id']: int(i) for r, i in zip(rows, folds, strict=True)}, 'budget': BUDGETS,
                'training_reading_error_scenarios': TRAIN_NOISE, 'evaluation_reading_error_scenarios': EVALUATION_NOISE,
                'training': decisions, 'known_inputs': 'Author food class, photo view and food rectangle. Mass only after requesting.',
                'true_labels_used_for_policy_prediction': False, 'historical_metafood_test_evaluations': 0})
    draws = source.class_bootstrap(rows)

    def metrics(error):
        if not np.isfinite(error).all():
            raise ValueError('A held real photograph was missed.')
        delta = error - base_abs
        return {'volume_mae_ml': float(error.mean()), 'volume_mape_pct': float(100 * (error / truth[:, 0]).mean()),
                'volume_mae_delta_ml': float(delta.mean()), 'specimen_paired_ci95_delta_ml':
                    np.quantile(delta[draws].mean(1), (.025, .975)).tolist(),
                'within_class_top_quartile_and_other_mae_ml': [float(error[mask].mean()) for mask in (tail, ~tail)],
                'fold_mae_delta_ml': [float(delta[folds == fold].mean()) for fold in np.unique(folds)]}

    all_scores, ledger = {}, []
    for b, arms in predictions.items():
        all_scores[str(b)] = {}
        for arm, profiles in arms.items():
            numeric = arm in selected[b]
            measures = {noise: metrics(np.abs(p - truth[:, 0]) if numeric else p) for noise, p in profiles.items()}
            all_scores[str(b)][arm] = {'prompt_count': int(round(len(rows) * b)), 'conditions': measures}
            if not numeric:
                continue
            mask = selected[b][arm]
            if int(mask.sum()) != int(round(len(rows) * b)):
                raise ValueError('Prompt counts must match in both paired controls.')
            for noise, values in profiles.items():
                np.testing.assert_array_equal(values[~mask], reference[~mask])
                for i, row in enumerate(rows):
                    ledger.append({'id': row['specimen_id'], 'fold': int(folds[i]), 'budget': b, 'method': arm, 'noise': noise,
                                   'reported_scale': bool(mask[i]), 'true_volume': truth[i, 0], 'original_volume': reference[i],
                                   'predicted_volume': values[i]})
    archive = OUTPUT / 'held-predictions.csv'
    source.write_csv(archive, ledger)
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'ledger_sha256': sha256(archive),
                'historical_metafood_test_evaluations': 0, 'test_existing_rows': len(rows),
                'volume_class_q75_outside': int(tail.sum()), 'untouched_class_median': metrics(base_abs),
                'all_photos_have_mass': {n: metrics(np.abs(p - truth[:, 0])) for n, p in full.items()},
                'study': all_scores})
    for budget, variants in all_scores.items():
        print(budget, {a: round(r['conditions']['0.0']['volume_mae_ml'], 4) for a, r in variants.items()}, flush=True)


if __name__ == '__main__':
    main()
