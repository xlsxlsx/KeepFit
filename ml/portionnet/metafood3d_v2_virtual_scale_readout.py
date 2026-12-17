"""Learn volume scale from the original image and virtual rotations of its estimated surface."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_single_virtual_rotation as virtual
from . import metafood3d_v2_seed7_moge_capacity as visual
from . import metafood3d_v2_target_joint as joint
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase4_shape import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


MODES = ('original', 'front', 'rotated', 'turn-only', 'wrong-train-rotations')
TARGETS = ('direct', 'scale')


def kernel(left, right):
    mean = left.mean(0)
    # Normalizing each individual image keeps the query independent of the other held views.
    a, b = (visual.unit(x - mean) for x in (left, right))
    def score(x):
        cos = (x @ a.T).clip(-1., 1.)
        return .5 * cos + np.exp(3. * (cos - 1.))
    return score(a), score(b)


def shuffled_group_rows(data, food):
    rng = np.random.default_rng(46)
    ids = np.unique(food)
    perm = {i:i for i in ids}
    for c in np.unique(data.classes[ids]):
        local = rng.permutation(ids[data.classes[ids] == c])
        perm.update(zip(local, np.roll(local, 1), strict=True))
    source = {i: np.flatnonzero(food == i) for i in ids}
    return np.concatenate([source[perm[i]] for i in ids])[np.argsort(np.argsort(food, kind='stable'),kind='stable')]


def inputs(data):
    features_path = virtual.OUTPUT / 'virtual-views.npz'
    cert = read_json(virtual.OUTPUT / 'features.json')
    if cert['feature_sha256'] != sha256(features_path) or cert['dataset'] != data.fingerprint:
        raise ValueError('Changed rotation descriptors.')
    rgb, outline, _ = visual.rgb_inputs(data)
    depth, _ = visual.checked_moge(DENSE, data, WEIGHT_SHA256)
    with np.load(features_path) as z:
        rows = z['rows']
        views = z['features'].astype(np.float32)
        q = z['proxy'].astype(np.float64)
    ids, slots = rows // VIEWS, rows % VIEWS
    oof_path = joint.OUTPUT / 'review-predictions.npz'
    if sha256(oof_path) != read_json(joint.OUTPUT / 'results.json')['raw_prediction_sha256']:
        raise ValueError('Changed strong parent.')
    with np.load(oof_path) as z:
        np.testing.assert_array_equal(z['train_ids'], data.train)
        expected = np.r_[(data.train[:, None] * VIEWS + z['train_slots']).ravel(),
                         (data.val[:, None] * VIEWS + np.arange(VIEWS)).ravel()]
        np.testing.assert_array_equal(rows, expected)
        anchor = z['oof-protected']
    cues = [rgb[0][ids, slots], outline[ids, slots], depth[ids, slots], views[:, 0],
            views[:, 1:].mean(1), views[:, 1:].std(1)]
    return ids, cues, q, anchor, cert['feature_sha256']


def forecast(data, bank, proxy, ids, f, h):
    fit = np.flatnonzero(np.isin(ids, f))
    query = np.flatnonzero(np.isin(ids, h))
    if np.intersect1d(f, h).size or not np.isin(f, data.train).all():
        raise ValueError('A held food could enter its own reference set.')
    kernels = [kernel(x[fit], x[query]) for x in bank]
    order = shuffled_group_rows(data, ids[fit])
    if not np.array_equal(data.classes[ids[fit]], data.classes[ids[fit][order]]):
        raise ValueError('Shuffling must preserve training class.')
    k_style = lambda n, side: kernels[n][side]
    weights = {'original': (1., 0., 0., 0.), 'front': (.8, .2, 0., 0.),
               'rotated': (.8, 0., .15, .05), 'turn-only': (0., 0., .75, .25),
               'wrong-train-rotations': (.8, 0., .15, .05)}
    truth = np.log(data.targets[ids[fit], 0].astype(np.float64))
    # A genuinely different target divides by the reconstructed volume proxy before regression.
    labels = np.column_stack((truth, truth-proxy[fit]))
    center = labels.mean(0)
    out = {}
    for name, w in weights.items():
        gram, cross = [sum(wt * k_style(j, side) for wt, j in zip(w[:2], (0, 3))) +
                       .25*k_style(1, side) + .25*k_style(2, side) for side in (0, 1)]
        for j, weight in zip((4, 5), w[2:]):
            if name == 'wrong-train-rotations':
                gram += weight * kernels[j][0][np.ix_(order, order)]
                cross += weight * kernels[j][1][:, order]
            else:
                gram += weight * kernels[j][0]
                cross += weight * kernels[j][1]
        mat = gram.astype(np.float64)
        mat.flat[::len(mat)+1] += 1.25
        coeff = cho_solve(cho_factor(mat, check_finite=False), labels-center, check_finite=False)
        estimate = cross @ coeff + center
        estimate[:, 1] += proxy[query]
        for j, typ in enumerate(TARGETS):
            out[name + '-' + typ] = np.exp(estimate[:, j].clip(-3., 9.2))
    return query, out


def choose(oof, anchor, truth, folds):
    trials = []
    for mode, typ, weight in product(('rotated', 'turn-only'), TARGETS, (.125, .375, .75, 1.)):
        before, after = oof['front-' + typ], oof[mode + '-' + typ]
        pred = visual.transfer(anchor, before, after, weight)
        err = abs(pred-truth) - abs(anchor-truth)
        fold = [float(err[h].mean()) for h in folds]
        matched = float((abs(after-truth)-abs(before-truth)).mean())
        shuf = float((abs(after-truth)-abs(oof['wrong-train-rotations-' + typ]-truth)).mean())
        trials.append({'mode': mode, 'target': typ, 'strength': weight, 'change': float(err.mean()), 'fold': fold,
                       'direct_comparison_ml': matched, 'vs_shuffle_ml': shuf,
                       'eligible': bool(err.mean()<0 and sum(d<0 for d in fold)>=4 and matched<0 and shuf<0)})
    return {'locked': min((t for t in trials if t['eligible']),key=lambda t:t['change'], default=None),
            'training-best': min(trials, key=lambda t:t['change'])}, trials


def run():
    data = Development.load(PREPARED)
    ids, features, proxy, base, feature_hash = inputs(data)
    folds = data.folds(7)
    count = base.shape[0] * base.shape[1]
    train_pred = {m+'-'+t: np.full(count, np.nan) for m,t in product(MODES, TARGETS)}
    indices = []
    for fit, held in folds:
        rows, raw = forecast(data, features, proxy, ids, fit, held)
        for key, v in raw.items():
            train_pred[key][rows] = v
        indices.append(rows)
    if any(not np.isfinite(x).all() for x in train_pred.values()):
        raise ValueError('Incomplete held predictions.')
    y = data.targets[ids[:count], 0]
    choices, trials = choose(train_pred, base[..., 0].ravel(), y, indices)
    oof = virtual.OUTPUT/'training-readout.npz'
    np.savez_compressed(oof, food=ids[:count], **train_pred)
    lock = virtual.OUTPUT/'training-lock.json'
    atomic_json(lock, {'feature_sha256': feature_hash, 'source_sha256': sha256(__file__), 'decisions': choices,
                       'dataset': data.fingerprint, 'trials': trials, 'oof_sha256': sha256(oof),
                       'matched_oof_ml': {k:float(abs(v-y).mean()) for k,v in train_pred.items()}})
    rows, raw = forecast(data, features, proxy, ids, data.train, data.val)
    np.testing.assert_array_equal(ids[rows], np.repeat(data.val, VIEWS))
    ref = open_ledger(joint.tail.OUTPUT/'locked-predictions.csv', data)
    results = {}
    for role, rule in choices.items():
        pred = ref.copy()
        if rule:
            typ = rule['target']
            shape = ref.shape[:2]
            pred[..., 0] = visual.transfer(ref[..., 0], raw['front-'+typ].reshape(shape),
                                           raw[rule['mode']+'-'+typ].reshape(shape), rule['strength'])
        path = virtual.OUTPUT/(role+'-predictions.csv')
        save_predictions(path, data, pred, data.val)
        np.testing.assert_array_equal(pred, open_ledger(path, data))
        results[role] = {'metrics': metrics(data, pred, data.val), 'paired': paired(data, ref, pred),
                         'ledger_sha256': sha256(path)}
    y = data.targets[ids[rows], 0]
    matched = {k:float(abs(v-y).mean()) for k,v in raw.items()}
    atomic_json(virtual.OUTPUT/'results.json', {'lock_sha256': sha256(lock), 'matched_dev_volume_mae': matched,
                'development': results, 'photos_per_prediction': 1, 'historical_test_evaluations': 0})
    print('Virtual angles', choices, matched, {k:v['metrics']['selection_score'] for k,v in results.items()}, flush=True)


if __name__ == '__main__':
    run()
