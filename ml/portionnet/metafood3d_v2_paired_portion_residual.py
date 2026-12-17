"""Learn differences between separate portions, using leave-food-out anchors for each training pair."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.ensemble import HistGradientBoostingRegressor

from . import metafood3d_v2_patch_gallery as gallery
from . import metafood3d_v2_selective_rgb as stack
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase4_shape import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-paired-portion-residual-v1')
ARMS = ('neighbor', 'amount-difference', 'error-difference')
SEEDS = (7, 53)
VOTES = 8
PANELS = ('adjust', 'raise', 'agree', 'large-safe')


def normalized(raw, fit):
    x = raw[fit].reshape(-1, raw.shape[-1])
    return ((raw - np.median(x, axis=0)) / x.std(0).clip(.04)).clip(-5., 5.).astype(np.float32)


def representations(look, outline, depth, fit):
    # At most one view of a query is used in each inference. Only fit contributes PCA axes or centers.
    x = look[0]
    centers = x[fit].mean(1)
    center = centers.mean(0)
    _, _, axes = np.linalg.svd(centers - center, full_matrices=False)
    color = normalized((x - center) @ axes[:14].T, fit)
    geom = normalized(np.concatenate((outline[..., :16], depth[..., [0, 2, 6, 11, 13, 14, 15, 16, 17, 18, 19, 20]]), -1), fit)
    unit = gallery.visual.unit
    images = [unit(x - x[fit].mean((0, 1))) for x in (look[0], look[1])]
    return np.concatenate((geom, color), -1), images


def anchor_predictions(data, look, outline, depth, fit, held):
    kernels = (gallery.visual.visual_kernel(look, fit, np.r_[fit, held]),
               gallery.visual.physical_kernel(outline, fit, np.r_[fit, held]),
               gallery.visual.physical_kernel(depth, fit, np.r_[fit, held]))
    gram, query = [sum(w * k[s] for k, w in zip(kernels, (1., .4, .65))) for s in (0, 1)]
    gram = gram.astype(np.float64)
    query = query.reshape(-1, VIEWS, len(fit))
    y = np.log1p(data.targets[fit].astype(np.float64))
    def predict(f, h):
        sy = y[f].mean(0)
        matrix = gram[np.ix_(f, f)] + .40 * np.eye(len(f))
        beta = solve(matrix, y[f] - sy, assume_a='pos')
        return query[h][:, :, f] @ beta + sy
    result = np.empty((len(fit) + len(held), VIEWS, 2))
    rows = np.arange(len(fit))
    # Nested food-disjoint predictions supply baseline errors, so training label minus baseline
    # is observed under the same inference condition as a new test food.
    for h in np.array_split(np.random.default_rng(929).permutation(rows), 5):
        result[h] = predict(np.setdiff1d(rows, h), h)
    result[len(fit):] = predict(rows, np.arange(len(fit), len(result)))
    return result


def donors(images, fit, ids, slots, trained, categories):
    flat = ids[:, None], slots
    scores = 0.
    for weight, x in zip((.75, .25), images):
        choice = x[fit][:, ::4].reshape(len(fit) * 5, -1)
        scores = scores + weight * (x[flat].reshape(-1, x.shape[-1]) @ choice.T)
    scores = scores.reshape(slots.size, len(fit), 5)
    match = scores.argmax(2)
    best = np.take_along_axis(scores, match[..., None], 2)[..., 0]
    same_object = np.repeat(ids, slots.shape[1])[:, None] == fit[None]
    best[same_object] = -np.inf
    top = np.argsort(-best, axis=1)[:, :VOTES]
    if trained:
        # Add a distinct same-class reference to each eligible image, even if it looks different.
        same = np.repeat(categories[ids], slots.shape[1])[:, None] == categories[fit][None]
        same &= ~same_object
        preferred = np.where(same, best, -np.inf).argmax(1)
        top = np.column_stack((top, np.where(same.any(1), preferred, top[:, 0])))
    angles = np.take_along_axis(match, top, 1) * 4
    return top, angles, np.take_along_axis(best, top, 1)


def pair_panel(qx, dx, qprior, dprior, cosine):
    difference = qx[:, None] - dx
    middle = (qx[:, None] + dx) * .5
    return np.concatenate((difference, middle, qprior[:, None] - dprior,
                           .5 * (qprior[:, None] + dprior), cosine[..., None]), -1)


def symmetric(panel):
    backwards = panel.copy()
    dim = (panel.shape[-1] - 5) // 2
    backwards[..., :dim] *= -1
    backwards[..., 2*dim:2*dim + 2] *= -1
    return backwards


def regress(features, targets, weights, query):
    x = np.concatenate((features, symmetric(features)), 0).reshape(-1, features.shape[-1])
    y = np.concatenate((targets, -targets), 0).reshape(-1, 2)
    w = np.tile(weights.ravel(), 2)
    q = np.concatenate((query, symmetric(query)), 0).reshape(-1, query.shape[-1])
    columns = []
    for t in (0, 1):
        learner = HistGradientBoostingRegressor(loss='squared_error', max_iter=62, max_leaf_nodes=10,
                     min_samples_leaf=55, learning_rate=.075, l2_regularization=15., random_state=51,
                     early_stopping=False, max_bins=64)
        learner.fit(x, y[:, t].clip(-2.5, 2.5), sample_weight=w)
        f, b = np.split(learner.predict(q).reshape(2*len(query), query.shape[1]), 2)
        columns.append(.5 * (f - b))
    return np.stack(columns, -1)


def proposals(data, look, outline, depth, fit, held, held_slots):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Fit food must never be queried as a held food.')
    features, images = representations(look, outline, depth, fit)
    baseline = anchor_predictions(data, look, outline, depth, fit, held)
    slots = np.broadcast_to(np.arange(0, VIEWS, 4), (len(fit), 5))
    def panel(ids, qs, training, base):
        don, angle, cosine = donors(images, fit, ids, qs, training, data.classes)
        dq = np.log1p(data.targets[fit][don].astype(np.float64))
        dq_base = baseline[don, angle]
        ref = base[np.arange(len(ids))[:, None], qs].reshape(-1, 2)
        x = features[ids[:, None], qs].reshape(-1, features.shape[-1])
        xx = pair_panel(x, features[fit[don], angle], ref, dq_base, cosine)
        return xx, dq, dq_base, ref, don, cosine
    tx, ty, tb, ta, don, _ = panel(fit, slots, True, baseline[:len(fit)])
    qx, qy, qb, qa, _, cosine = panel(held, held_slots, False, baseline[len(fit):])
    y = np.repeat(np.log1p(data.targets[fit].astype(np.float64)), 5, 0)
    same = (np.repeat(data.classes[fit], 5)[:, None] == data.classes[fit][don])
    w = (1. + 2. * same)
    if np.any(fit[don] == np.repeat(fit, 5)[:, None]):
        raise ValueError('A training portion appeared on both sides of its own pair.')
    estimates = {'neighbor': qy}
    direct = regress(tx, y[:, None] - ty, w, qx)
    residual = regress(tx, (y - ta)[:, None] - (ty - tb), w, qx)
    estimates['amount-difference'] = direct + qy
    estimates['error-difference'] = qa[:, None] + (qy - qb) + residual
    weights = np.exp(10. * (cosine - cosine.max(1, keepdims=True)))
    weights /= weights.sum(1, keepdims=True)
    out = {'anchor': qa.reshape(*held_slots.shape, 2)}
    for key, amount in estimates.items():
        avg = np.stack([gallery.summarize(amount[..., j], weights) for j in (0, 1)], -1)
        out[key] = avg.reshape(*held_slots.shape, 2)
    out['agreement'] = ((np.sign(out['amount-difference'] - out['anchor']) ==
                         np.sign(out['error-difference'] - out['anchor'])))
    return out


def apply(p, base, cutoff, config, endpoint):
    arm, role, gate, w = config
    b = base[..., endpoint]
    control = p['anchor'][..., endpoint] if role == 'difference' else np.log1p(b)
    d = (p[arm][..., endpoint] - control).clip(-.4, .4)
    if gate == 'raise':
        d = d.clip(0.)
    elif gate == 'agree':
        d = np.where(p['agreement'][..., endpoint], d, 0.)
    elif gate == 'large-safe':
        d = np.where((b > cutoff) & (d < 0.), 0., d)
    return np.where(d != 0, np.expm1((np.log1p(b) + w * d).clip(0., 10.)), b)


def choose(data, forecasts, base, folds):
    result, all_trials = {}, {}
    for t in (0, 1):
        gold = data.targets[data.train, None, t]
        before = abs(base[..., t] - gold)
        trials = []
        for cfg in product(ARMS, ('difference', 'absolute'), PANELS, (.125, .375, .75)):
            audits = []
            for seed, splits in folds.items():
                cutoff = np.empty((len(base), 1))
                big = np.zeros(len(base), bool)
                for f, h in splits:
                    cutoff[h] = np.quantile(base[f, :, t], .75)
                    big[h] = gold[h, 0] >= np.quantile(gold[f, 0], .75)
                p = apply(forecasts[seed], base, cutoff, cfg, t)
                diff = abs(p - gold) - before
                fd = [float(diff[h].mean()) for f, h in splits]
                audits.append({'mae_change': float(diff.mean()), 'large_change': float(diff[big].mean()),
                               'wins': sum(v < 0 for v in fd), 'folds': fd})
            trials.append({'config': list(cfg), 'passes': all(row['wins'] >= 4 and row['large_change'] <= 0 and
                           row['mae_change'] < 0 for row in audits), 'stats': audits,
                           'worst_change': max(row['mae_change'] for row in audits)})
        trials.sort(key=lambda row: row['worst_change'])
        for family in (*ARMS, 'all'):
            allowed = [r for r in trials if family == 'all' or r['config'][0] == family]
            good = next((r for r in allowed if r['passes']), None)
            result.setdefault(family, []).append(good['config'] if good else None)
        result.setdefault('best-oof', []).append(trials[0]['config'])
        all_trials[str(t)] = trials
    return result, all_trials


def run(stage):
    data = Development.load(PREPARED)
    look, outline, appearance_hash = gallery.visual.rgb_inputs(data)
    depth, depth_info = gallery.visual.checked_moge(DENSE, data, WEIGHT_SHA256)
    previous = gallery.OUTPUT / 'training-oof.npz'
    info = read_json(gallery.OUTPUT / 'training-lock.json')
    if sha256(previous) != info['oof_sha256']:
        raise ValueError('Reference training ledger changed.')
    with np.load(previous, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], data.train)
        slots, base = z['slots'], z['base']
    proof = {'source_sha256': sha256(__file__), 'dataset': data.fingerprint, 'appearance_sha256': appearance_hash,
             'depth_sha256': depth_info['features_sha256'], 'base_train_sha256': info['oof_sha256'],
             'images_per_prediction': 1, 'test_evaluations': 0}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'training-lock.json'
    if stage == 'train':
        predictions, groups = {}, {}
        for seed in SEEDS:
            groups[seed], store = [], {}
            for n, (fit, held) in enumerate(data.folds(seed)):
                f, h = (np.searchsorted(data.train, ix) for ix in (fit, held))
                p = proposals(data, look, outline, depth, fit, held, slots[h])
                for key, value in p.items():
                    store.setdefault(key, np.full(base.shape, np.nan))[h] = value
                groups[seed].append((f, h))
                print('Completed fit', seed, n+1, flush=True)
            if not all(np.isfinite(value).all() for value in store.values()):
                raise ValueError('Missing OOF image.')
            predictions[seed] = store
        choices, trials = choose(data, predictions, base, groups)
        archive = OUTPUT / 'training-oof.npz'
        selected = base.copy()
        for t, cfg in enumerate(choices['all']):
            if cfg:
                for f, h in groups[7]:
                    partial = {k:v[h] for k,v in predictions[7].items()}
                    selected[h, :, t] = apply(partial, base[h], np.quantile(base[f, :, t], .75), cfg, t)
        np.savez_compressed(archive, ids=data.train, slots=slots, base=base, selected=selected, **predictions[7])
        atomic_json(lock, {**proof, 'seeds': SEEDS, 'training_oof_sha256': sha256(archive),
                           'choices': choices, 'trials': trials, 'dev_evaluations': 0})
        print(choices, flush=True)
        return
    checked = read_json(lock)
    if any(checked[k] != value for k, value in proof.items()):
        raise ValueError('The training decision or sources changed.')
    ref = open_ledger(gallery.strong.tail.OUTPUT / 'locked-predictions.csv', data)
    p = proposals(data, look, outline, depth, data.train, data.val,
                  np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS)))
    results = {}
    for family, choices in checked['choices'].items():
        new = ref.copy()
        for t, cfg in enumerate(choices):
            if cfg:
                new[..., t] = apply(p, ref, np.quantile(base[..., t], .75), cfg, t)
        path = OUTPUT / (family + '-predictions.csv')
        save_predictions(path, data, new, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), new)
        results[family] = {'metrics': metrics(data, new, data.val), 'paired': paired(data, ref, new),
                           'ledger_sha256': sha256(path), 'groups': [stack.quantify(new[..., t], ref[..., t],
                           data.targets[data.val, None, t], stack.bins(data, data.train, data.val, t)) for t in (0, 1)]}
    raw = {k: metrics(data, np.expm1(p[k].clip(0., 10.)), data.val) for k in ('anchor', *ARMS)}
    atomic_json(OUTPUT / 'results.json', {**proof, 'baseline': metrics(data, ref, data.val),
               'training_lock_sha256': sha256(lock), 'strong': results, 'direct_models': raw})
    print('Dev', {k: z['metrics']['selection_score'] for k, z in results.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
