"""Cross-fit shared volume and calorie residuals on original single-image features."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor

from . import metafood3d_v2_camera_triage as triage
from . import metafood3d_v2_seed7_moge_capacity as visual_source
from . import metafood3d_v2_selective_rgb as stack
from . import metafood3d_v2_selective_rgb_tail as tail
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-target-joint-v1')
FEATURES = ('disagreement', 'photo-shape', 'depth-and-zoom', 'visual-pca')
MODELS = ('joint-extra-trees', 'boosted-physical', 'boosted-size-density', 'robust-size-density')
GATES = ('all', 'keep-large-decreases', 'keep-large-all')
STRENGTHS = ((.125, .125), (.25, .25), (.5, .5), (1., 1.), (0., .5), (.5, 0.), (.5, .25), (.25, .5))


def sources(data):
    initial, slots, train_hash = stack.measurement.fold_reference(data)
    volume, observed_slots = stack.frozen.base_oof(data)
    np.testing.assert_array_equal(slots, observed_slots)
    np.testing.assert_allclose(initial[..., 0], volume, atol=2e-5, rtol=0.)
    initial[..., 0] = volume
    models, weights, certificate = stack.source_predictions(data, slots)
    earlier = read_json(stack.OUTPUT / 'training-lock.json')
    tail_path = tail.OUTPUT / 'training-lock.json'
    protected = read_json(tail_path)
    frozen = read_json(tail.OUTPUT / 'results.json')
    ledger = tail.OUTPUT / 'locked-predictions.csv'
    if (certificate != earlier['training_inputs'] or sha256(tail_path) != frozen['lock_sha256']
            or sha256(ledger) != frozen['ledger_sha256'] or protected['dataset'] != data.fingerprint):
        raise ValueError('This residual experiment requires the original signed predictions.')
    return initial, slots, models, weights, earlier['selection'], protected['decision'], {'phase6_oof_sha256': train_hash,
                'baseline_lock_sha256': sha256(tail_path), 'baseline_development_sha256': sha256(ledger), 'oof_base_sources': certificate}


def protected(train, original, truth, f, h, parent, veto):
    outcome = train[h].copy()
    for i, decisions in enumerate(zip(parent, veto, strict=True)):
        original_rule, guard = decisions
        config = guard['config']
        delta = tail.proposals(train[f], original[f], truth[f], i, (train[h], original[h]), original_rule)
        outcome[..., i] = tail.adjust(outcome[..., i], delta, np.quantile(train[f, :, i], config[1]), config)
    return outcome


def nested_bases(data, initial, models, truth, parent, veto):
    folds = [(np.searchsorted(data.train, f), np.searchsorted(data.train, h)) for f, h in data.folds(7)]
    held = np.full_like(initial, np.nan)
    fit_predictions = []
    for f, h in folds:
        held[h] = protected(initial, models, truth, f, h, parent, veto)
        nested = np.full_like(initial, np.nan)
        for _, inner in folds:
            keep = np.intersect1d(f, inner)
            if len(keep):
                nested[keep] = protected(initial, models, truth, np.setdiff1d(f, keep), keep, parent, veto)
        if not np.isfinite(nested[f]).all():
            raise ValueError('No held labels may reach the protected training baseline.')
        fit_predictions.append(nested)
    if not np.isfinite(held).all():
        raise ValueError('Incomplete original training split.')
    return folds, held, fit_predictions


def photo_inputs(data, split, slots, models, visual, contours):
    ids = data.train if split == 'train' else data.val
    camera, hashes = triage.stable_inputs(data, split)
    altered = np.concatenate((camera['raw'], camera['canonical']), axis=0)
    zoom = np.moveaxis(altered, 0, -1)
    geometry = np.concatenate((camera['cues'], camera['valid'].astype(np.float64)), axis=-1)
    return {'models': models, 'outline': contours[ids[:, None], slots], 'zoom': zoom, 'geometry': geometry,
            'visual': [x[ids[:, None], slots] for x in (visual[0], visual[1])]}, hashes


def features(anchor, x, fit, held):
    y = np.log1p(anchor)
    source = np.log1p(x['models'])
    source_correction = source - y[..., None]
    portion = np.concatenate((y, (y[..., 1] - y[..., 0])[..., None], source_correction.reshape(*y.shape[:2], 8),
                              np.median(source_correction, axis=-1), np.ptp(source_correction, axis=-1)), axis=-1)
    outline = np.concatenate((portion, x['outline']), axis=-1)
    physical = np.concatenate((outline, x['geometry'], x['zoom']), axis=-1)
    projects = []
    for n, bank in enumerate(x['visual']):
        pca = PCA(n_components=16, svd_solver='randomized', random_state=7 + n, whiten=False)
        pca.fit(bank[fit].mean(1))
        z = pca.transform(bank.reshape(-1, bank.shape[-1])).reshape(*y.shape[:2], -1)
        projects.append(z)
    choices = (portion, outline, physical, np.concatenate((physical, *projects), axis=-1))
    return {key: [np.nan_to_num(z[ids], nan=0., neginf=0., posinf=0.) for ids in (fit, held)]
            for key, z in zip(FEATURES, choices, strict=True)}


def robust_linear(fit, target, query):
    median = np.median(fit, axis=0)
    interval = np.quantile(fit, (.05, .95), axis=0)
    spread = ((interval[1] - interval[0]) / 3.2897).clip(.02)
    scaled, held = [((x - median) / spread).clip(-4., 4.) for x in (fit, query)]
    design, output = [np.c_[np.ones(len(x)), x] for x in (scaled, held)]
    penalty = .06
    x0 = np.zeros(design.shape[1])
    estimates = []
    for y in target.T:
        def opt(w):
            errors = design @ w - y
            root = np.hypot(errors, .10)
            shrink = np.r_[0., w[1:]]
            return root.mean() + penalty * (shrink @ shrink) / 2., design.T @ (errors / root) / len(y) + penalty * shrink
        result = minimize(opt, x0, jac=True, method='L-BFGS-B', options={'maxiter': 250, 'gtol': 1.e-7})
        if not np.isfinite(result.x).all():
            raise ValueError('Non-finite robust residual solution.')
        estimates.append(output @ result.x)
    return np.stack(estimates, axis=-1)


def fit_model(name, x, q, old, new, y, scales):
    fit, query = [v.reshape(-1, v.shape[-1]) for v in (x, q)]
    labels = np.broadcast_to(y[:, None], old.shape)
    if name in ('boosted-physical', 'joint-extra-trees'):
        goals = ((labels - old) / scales).clip(-3., 3.)
    else:
        delta = np.log1p(labels) - np.log1p(old)
        goals = np.stack((delta.mean(-1), (delta[..., 1] - delta[..., 0]) / 2.), axis=-1).clip(-1.60, 1.60)
    target = goals.reshape(-1, 2)
    if name == 'joint-extra-trees':
        regressor = ExtraTreesRegressor(n_estimators=72, min_samples_leaf=22, max_features=.8, n_jobs=2, random_state=7)
        prediction = regressor.fit(fit, target).predict(query)
    elif name == 'robust-size-density':
        prediction = robust_linear(fit, target, query)
    else:
        forecasts = []
        for label in target.T:
            regressor = LGBMRegressor(objective='regression_l1', n_estimators=85, learning_rate=.04, num_leaves=8,
                                     min_child_samples=30, max_bin=63, reg_lambda=3., verbosity=-1, n_jobs=2, random_state=7)
            forecasts.append(regressor.fit(fit, label).booster_.predict(query, num_threads=2))
        prediction = np.stack(forecasts, -1)
    raw = prediction.reshape(*new.shape)
    if name in ('boosted-physical', 'joint-extra-trees'):
        return raw * scales
    z = np.stack((raw[..., 0] - raw[..., 1], raw[..., 0] + raw[..., 1]), -1)
    return np.expm1(np.log1p(new) + z.clip(-.6, .6)) - new


def join(fit, held):
    source = {key: np.concatenate((value, held[key])) for key, value in fit.items() if key != 'visual'}
    source['visual'] = [np.concatenate((x, y)) for x, y in zip(fit['visual'], held['visual'], strict=True)]
    return source


def cross_features(fit, held, fit_anchor, held_anchor):
    # The OOF side has three views per object. Only the feature construction is flattened.
    n_train, n_test = (len(v) * v.shape[1] for v in (fit_anchor, held_anchor))
    flat = lambda arr: arr.reshape(-1, 1, *arr.shape[2:])
    reform = lambda x: {key: [flat(z) for z in val] if key == 'visual' else flat(val) for key, val in x.items()}
    all_x = join(reform(fit), reform(held))
    all_a = np.concatenate((flat(fit_anchor), flat(held_anchor)))
    return {key: [z.reshape(*new.shape[:2], -1) for z, new in zip(group, (fit_anchor, held_anchor), strict=True)]
            for key, group in features(all_a, all_x, np.arange(n_train), np.arange(n_train, n_train + n_test)).items()}


def subset(source, ids):
    return {k: [a[ids] for a in x] if k == 'visual' else x[ids] for k, x in source.items()}


def revise(ref, proposal, cutoffs, strength, gate, scale):
    d = proposal * np.asarray(strength)
    cap = np.maximum(.22 * ref, .025 * scale)
    d = np.clip(d, -cap, cap)
    if gate == 'keep-large-decreases':
        d = np.where((d < 0) & (ref >= cutoffs), 0., d)
    if gate == 'keep-large-all':
        d = np.where(ref >= cutoffs, 0., d)
    return (ref + d).clip(0.)


def train_rules(data, oof, raw, train_photo, nested, folds, truth, scale):
    obj = len(data.train)
    configs = tuple(product(FEATURES, MODELS))
    choices = {part: np.full_like(oof, np.nan) for part in configs}
    cutoffs = np.full_like(oof, np.nan)
    masks = {key: np.zeros((obj, 2), bool) for key in stack.bins(data, data.train, data.train, 0)}
    for (f, h), inner in zip(folds, nested, strict=True):
        fitting = cross_features(subset(train_photo, f), subset(train_photo, h), inner[f], oof[h])
        for group, learner in configs:
            x, q = fitting[group]
            choices[group, learner][h] = fit_model(learner, x, q, inner[f], oof[h], truth[f], scale)
        cutoffs[h] = np.quantile(inner[f].reshape(-1, 2), .75, axis=0)
        for i in (0, 1):
            for name, keep in stack.bins(data, data.train[f], data.train[h], i).items():
                masks[name][h, i] = keep
    if not all(np.isfinite(a).all() for a in (*choices.values(), cutoffs)):
        raise ValueError('Unfilled fold outcome.')
    all_records, predictions = [], {}
    old = np.abs(oof - truth[:, None])
    for cfg, strength, gate in product(configs, STRENGTHS, GATES):
        p = revise(oof, choices[cfg], cutoffs, strength, gate, scale)
        new = np.abs(p - truth[:, None]) - old
        by_fold = [float(100. * (new[h] / scale).mean()) for _, h in folds]
        strata = [stack.quantify(p[..., j], oof[..., j], truth[:, j:j+1], {k: b[:, j] for k, b in masks.items()})
                  for j in (0, 1)]
        robust = all(k[limit] <= 0. for k in strata for limit in (*masks, 'overall', 'mape_pp') if k[limit] is not None)
        allowed = robust and sum(x < 0. for x in by_fold) >= 4
        i = len(all_records)
        results = {'config': cfg, 'steps': strength, 'gate': gate, 'eligible': allowed, 'by_fold_delta_pp': by_fold,
                   'wins': int(sum(d < 0. for d in by_fold)), 'composite_delta_pp': float(100. * (new / scale).mean()),
                   'endpoint_strata': strata, 'candidate_id': i}
        predictions[i] = p
        all_records.append(results)
    ordered = sorted(all_records, key=lambda m: m['composite_delta_pp'])
    pick = {'guarded': next((r for r in ordered if r['eligible']), None), 'lowest_oof': ordered[0],
            'best_shared_trees': next(r for r in ordered if r['config'][1] == 'joint-extra-trees'),
            'best_size_density': next(r for r in ordered if 'size-density' in r['config'][1]),
            'best_by_feature': {f: next(r for r in ordered if r['config'][0] == f) for f in FEATURES}}
    return ordered, pick, predictions


def run():
    torch.set_num_threads(2)
    data = stack.Development.load(stack.PREPARED)
    train, slots, predicted, weights, parent, veto, certificate = sources(data)
    truth = data.targets[data.train].astype(np.float64)
    scales = truth.mean(0)
    folds, oof, nested = nested_bases(data, train, predicted, truth, parent, veto)
    rgb, contour, dino = visual_source.rgb_inputs(data)
    train_photo, first = photo_inputs(data, 'train', slots, predicted, rgb, contour)
    trials, picked, all_outcomes = train_rules(data, oof, train, train_photo, nested, folds, truth, scales)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'sources': certificate,
                       'feature_hashes': first, 'dino_cache_sha256': dino, 'selection': picked, 'all_oof_trials': trials,
                       'historical_test_evaluations': 0, 'images_per_prediction': 1})
    print('Locked joint models', {k: v for k, v in picked.items() if k != 'best_by_feature'}, flush=True)
    anchor = stack.open_ledger(tail.OUTPUT / 'locked-predictions.csv', data)
    dev_sources, cert = stack.development_sources(data, weights)
    dev_slots = np.broadcast_to(np.arange(stack.camera.raw.VIEWS), anchor.shape[:2])
    dev_photo, second = photo_inputs(data, 'dev', dev_slots, dev_sources, rgb, contour)
    evaluation = cross_features(train_photo, dev_photo, oof, anchor)
    records = {}
    exported, oof_outcomes = {'protected': anchor}, {'protected': oof}
    requests = picked.copy()
    requests.update(requests.pop('best_by_feature'))
    for tag, info in requests.items():
        result = anchor.copy()
        if info:
            x, q = evaluation[info['config'][0]]
            raw = fit_model(info['config'][1], x, q, oof, anchor, truth, scales)
            largest = np.quantile(oof.reshape(-1, 2), .75, axis=0)
            result = revise(anchor, raw, largest, info['steps'], info['gate'], scales)
        ledger = OUTPUT / f'{tag}-predictions.csv'
        stack.save_predictions(ledger, data, result, data.val)
        np.testing.assert_array_equal(stack.open_ledger(ledger, data), result)
        reported = stack.metrics(data, result, data.val)
        endpoint_records = [stack.quantify(result[..., j], anchor[..., j], data.targets[data.val, j:j+1].astype(np.float64),
                            stack.bins(data, data.train, data.val, j)) for j in (0, 1)]
        records[tag] = {'development': reported, 'paired': stack.paired(data, anchor, result),
                        'groups': endpoint_records, 'ledger_sha256': sha256(ledger), 'selected_training': info}
        exported[tag] = result
        oof_outcomes[tag] = all_outcomes[info['candidate_id']] if info else oof
        print(tag, reported['selection_score'] * 100, reported['volume_mae_ml'], reported['energy_mae_kcal'], flush=True)
    archive = OUTPUT / 'review-predictions.npz'
    np.savez_compressed(archive, train_ids=data.train, dev_ids=data.val, train_slots=slots,
                        **{f'dev-{key}': val for key, val in exported.items()}, **{f'oof-{key}': val for key, val in oof_outcomes.items()})
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'raw_prediction_sha256': sha256(archive),
                'baseline': stack.metrics(data, anchor, data.val), 'development_input_hashes': second, 'dev_model_inputs': cert,
                'development': records, 'historical_test_evaluations': 0, 'images_per_prediction': 1,
                'joint_protected_oof_score_pct': float(100 * (np.abs(oof - truth[:, None]) / scales).mean())})


if __name__ == '__main__':
    run()
