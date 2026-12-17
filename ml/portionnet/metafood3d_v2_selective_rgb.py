"""Test signed-disagreement corrections to the locked single-RGB incumbent."""

from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from . import metafood3d_v2_camera_factor as camera
from . import metafood3d_v2_camera_hard_portions as hard
from . import metafood3d_v2_phase11_reference_measurement as measurement
from . import metafood3d_v2_paper_scale_transfer as frozen
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-selective-rgb-v1')
CAMERA_ARMS = ('original', 'paired-factorized-camera')
HARD_ARMS = ('fixed-camera', 'plus-hard-real-pairs')
ARMS = (*CAMERA_ARMS, *HARD_ARMS)
DESIGNS = ('baseline-curvature', 'consensus', 'signed-interaction')
FITS = tuple(product(DESIGNS, (0., .5, 1.), (.035, .14), (.45, .5, .55)))
STRENGTHS = (.125, .25, .5, 1.)
GATES = ('all', 'away-from-median', 'consensus', 'upper-proposals-only')


def checked_files(directory, data, checkpoint, fields):
    lock = directory / 'training-lock.json'
    result = directory / 'results.json'
    oof = directory / 'training-oof.npz'
    weight = directory / checkpoint
    spec, scores = read_json(lock), read_json(result)
    if (spec['dataset'] != data.fingerprint or spec['seeds'][0] != 7 or spec['test_evaluations']
            or scores['lock_sha256'] != sha256(lock) or spec[fields[0]] != sha256(oof)
            or spec[fields[1]] != sha256(weight)):
        raise ValueError(f'Empirical source changed in {directory}.')
    return oof, weight, spec, {'lock_sha256': sha256(lock), 'oof_sha256': sha256(oof), 'weight_sha256': sha256(weight)}


def source_predictions(data, slots):
    cam, cam_weights, first, a = checked_files(camera.OUTPUT, data, 'checkpoints.pt',
                                              ('training_oof_sha256', 'checkpoints_sha256'))
    hp, hp_weights, second, b = checked_files(hard.OUTPUT, data, 'models.pt', ('oof_sha256', 'checkpoint_sha256'))
    if first['folds'] != [held.tolist() for _, held in data.folds(7)]:
        raise ValueError('Camera OOF predictions must follow the original folds.')
    held_expected = set(data.train.tolist())
    for fit in second['training_folds']:
        if not set(fit).issubset(held_expected):
            raise ValueError('Hard-pair heads cannot consume held development identities.')
    _, direct_slots = camera.raw.index(data, 'train')
    np.testing.assert_array_equal(slots, direct_slots)
    with np.load(cam, allow_pickle=False) as p, np.load(hp, allow_pickle=False) as q:
        np.testing.assert_array_equal(p['training_ids'], data.train)
        np.testing.assert_array_equal(q['ids'], data.train)
        data_pairs = (np.arange(len(data.train))[:, None], slots)
        train = np.stack([p[f'{arm}-original'][:, 0] for arm in CAMERA_ARMS]
                         + [q[arm][data_pairs] for arm in HARD_ARMS], axis=-1)
    if not np.isfinite(train).all() or (train < 0).any():
        raise ValueError('A pure RGB head has a missing or invalid OOF estimate.')
    return train, (cam_weights, hp_weights), {'camera': a, 'hard': b}


def development_sources(data, weights):
    frame, _, first = camera.image_banks(data, 'dev')
    alt, _, second = hard.prior.resize.cache(data, hard.prior.resize.OUTPUT, 'dev')
    geometry = hard.prior.contrast.merge(alt['full'][:1], alt['outline'][:1])
    a, b = [torch.load(w, map_location='cpu', weights_only=True) for w in weights]
    final = np.stack([camera.predict(a[arm][0], frame)[:, 0] for arm in CAMERA_ARMS]
                     + [hard.prior.forecast(b[arm][0], geometry)[0] for arm in HARD_ARMS], axis=-1)
    if not np.isfinite(final).all() or (final < 0).any():
        raise ValueError('Each dev image must have a pure RGB base prediction.')
    return final, {'camera': first, 'hard_phase8_sha256': second['sha256']}


def inputs(base, source, endpoint, design):
    b = np.log1p(base)
    guesses = np.log1p(source[..., endpoint, :])
    total = b[..., endpoint]
    offset = guesses - total[..., None]
    signs = (offset > 0.).mean(-1)
    loc = np.median(offset, axis=-1)
    quantity = np.column_stack((total.ravel(), total.ravel() ** 2, (b[..., 1] - b[..., 0]).ravel()))
    shape = base.shape[:-1]
    if design == 'baseline-curvature':
        return quantity.reshape(*shape, -1), loc, signs
    difference = np.stack((loc, np.ptp(offset, axis=-1), signs,
                           guesses[..., 1] - guesses[..., 0], guesses[..., 3] - guesses[..., 2]), axis=-1)
    v = np.concatenate((quantity.reshape(*shape, -1), difference), axis=-1)
    if design == 'consensus':
        return v, loc, signs
    mediated = np.concatenate((offset, offset * (total[..., None] - 5.).clip(-2., 2.),
                                np.maximum(offset, 0.), np.minimum(offset, 0.)), axis=-1)
    return np.concatenate((v, mediated), axis=-1), loc, signs


def robust(fit_design, raw_targets, expected, physical_weight, ridge, quantile):
    features = fit_design.reshape(-1, fit_design.shape[-1])
    p05, center, p95 = np.quantile(features, (.05, .5, .95), axis=0)
    spread = ((p95 - p05) / 3.2897).clip(.01)
    local = ((features - center) / spread).clip(-4., 4.)
    # Tangent approximation to a power-continuum from percentage to physical loss.
    weights = (raw_targets / np.median(raw_targets)).clip(.05, 12.) ** physical_weight
    weights = np.broadcast_to(weights, expected.shape).ravel().copy()
    weights /= weights.sum()
    response = expected.ravel()
    offset = .10

    def objective(w):
        e = (local @ w[1:] + w[0]) - response
        root = np.hypot(e, offset)
        tilt = 1. - 2. * quantile
        # Smooth tilted absolute error. Positive residuals (overestimation) can be penalized differently.
        loss = weights @ (root + tilt * e) + .5 * ridge * (w[1:] @ w[1:])
        grad = weights * (e / root + tilt)
        return loss, np.r_[grad.sum(), local.T @ grad + ridge * w[1:]]

    result = minimize(objective, np.zeros(features.shape[-1] + 1), jac=True, method='L-BFGS-B',
                      options={'gtol': 1e-7, 'maxiter': 350})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f'Signed-residual optimizer failed: {result.message}')
    return center, spread, result.x


def estimate(state, feature):
    center, scale, coef = state
    return (((feature - center) / scale).clip(-4., 4.) @ coef[1:] + coef[0]).clip(-.42, .42)


def gates(base, source, endpoint, train_prediction_median):
    _, relation, support = inputs(base, source, endpoint, 'consensus')
    return {'all': np.ones(support.shape, dtype=bool),
            'away-from-median': np.abs(np.log1p(base[..., endpoint]) - train_prediction_median) >= .32,
            'consensus': ((support >= .75) | (support <= .25)) & (np.abs(relation) >= .075),
            'upper-proposals-only': np.log1p(base[..., endpoint]) >= train_prediction_median}


def apply(base, value, gate, strength):
    shift = (np.maximum(value, 0.) if gate == 'upper-proposals-only' else value) * strength
    return np.where(shift != 0., np.expm1(np.log1p(base) + shift).clip(0.), base)


def bins(data, fitted, held, endpoint):
    train = data.targets[fitted, endpoint].astype(np.float64)
    val = data.targets[held, endpoint].astype(np.float64)
    result = {'largest': val >= np.quantile(train, .75), 'smallest': val <= np.quantile(train, .25),
              'above_class_max': np.zeros(len(held), bool), 'within_class_range': np.zeros(len(held), bool)}
    for class_id in np.unique(data.classes[held]):
        y = train[data.classes[fitted] == class_id]
        s = data.classes[held] == class_id
        if len(y) >= 2:
            result['above_class_max'][s] = val[s] > y.max()
            result['within_class_range'][s] = (val[s] >= y.min()) & (val[s] <= y.max())
    return result


def fit_all(base, truth, target, requested, X_fit, X_eval):
    estimates = {}
    for key in requested:
        design, physical, shrinkage, center = key
        state = robust(X_fit[design], truth[:, target:target+1],
                       np.log1p(truth[:, target:target+1]) - np.log1p(base[..., target]), physical, shrinkage, center)
        estimates[key] = estimate(state, X_eval[design])
    return estimates


def quantify(candidate, base, gold, groups):
    existing = np.abs(base - gold)
    edited = np.abs(candidate - gold)
    change = (edited - existing).mean(1)
    positive = np.broadcast_to(gold > 0., edited.shape)
    denominators = np.broadcast_to(gold, edited.shape)
    mape = float(100. * ((edited[positive] - existing[positive]) / denominators[positive]).mean())
    return {'overall': float(change.mean()), 'mape_pp': mape,
            **{name: float(change[mask].mean()) if np.any(mask) else None for name, mask in groups.items()},
            'updated_views': int(np.count_nonzero(candidate != base))}


def select(data, base, source, endpoint):
    y = data.targets[data.train].astype(np.float64)
    masks = {key: np.zeros(len(base), bool) for key in bins(data, data.train, data.train, endpoint)}
    proposals = {key: np.full(base.shape[:2], np.nan) for key in FITS}
    active = {key: np.zeros(base.shape[:2], bool) for key in GATES}
    held_indices = []
    X = {key: inputs(base, source, endpoint, key)[0] for key in DESIGNS}
    for fit_ids, held_ids in data.folds(7):
        f, h = [np.searchsorted(data.train, member) for member in (fit_ids, held_ids)]
        held_indices.append(h)
        for label, val in bins(data, fit_ids, held_ids, endpoint).items():
            masks[label][h] = val
        gated = gates(base[h], source[h], endpoint, np.median(np.log1p(base[f, :, endpoint])))
        for label, m in gated.items():
            active[label][h] = m
        values = fit_all(base[f], y[f], endpoint, FITS, {k: s[f] for k, s in X.items()}, {k: s[h] for k, s in X.items()})
        for key, shift in values.items():
            proposals[key][h] = shift
    original = base[..., endpoint]
    gold = y[:, endpoint: endpoint + 1]
    result = []
    for rule, gate, strength in product(FITS, GATES, STRENGTHS):
        panel = proposals[rule]
        if not np.isfinite(panel).all():
            raise ValueError('A proposed signed residual was not generated out of fold.')
        candidate = np.where(active[gate], apply(original, panel, gate, strength), original)
        effect = quantify(candidate, original, gold, masks)
        diff = np.abs(candidate - gold) - np.abs(original - gold)
        folds = [float(diff[h].mean()) for h in held_indices]
        wins = sum(v < 0. for v in folds)
        allowed = (wins >= 4 and effect['overall'] < 0. and
                   all(effect[m] is None or effect[m] <= 0. for m in (*masks, 'mape_pp')))
        result.append({'rules': list(rule), 'gate': gate, 'strength': strength, 'fold_deltas': folds,
                       'folds_won': wins, 'eligible': allowed, **effect})
    result.sort(key=lambda row: row['overall'])
    return result


def run():
    torch.set_num_threads(3)
    data = Development.load(PREPARED)
    aligned, slots, exact = measurement.fold_reference(data)
    source, states, checks = source_predictions(data, slots)
    direct, known = frozen.base_oof(data)
    np.testing.assert_array_equal(known, slots)
    np.testing.assert_allclose(direct, aligned[..., 0], atol=2e-5, rtol=0.)
    aligned[..., 0] = direct
    training = [select(data, aligned, source, t) for t in (0, 1)]
    choice = [next((row for row in rows if row['eligible']), None) for rows in training]
    OUTPUT.mkdir(exist_ok=True, parents=True)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'phase6_sha256': sha256(frozen.REFERENCE),
                       'aligned_phase6_oof_reference_sha256': exact, 'training_inputs': checks, 'sources': ARMS,
                       'training_views': int(slots.size), 'distinct_training_specimens': len(data.train),
                       'selection': choice, 'training_trials': training, 'historical_test_evaluations': 0})
    print('Grouped Phase 6 corrections locked:', choice, flush=True)
    scores = {}
    base = open_ledger(frozen.REFERENCE, data)
    q, inputs_hash = development_sources(data, states)
    truth = data.targets[data.train].astype(np.float64)
    selected = [choice, [r[0] for r in training]]
    for method, group in zip(('protected', 'training-mae-only-diagnostic'), selected, strict=True):
        result = base.copy()
        for target, row in enumerate(group):
            if row is None:
                continue
            rule, gate, strength = tuple(row['rules']), row['gate'], row['strength']
            name = rule[0]
            x = {name: inputs(aligned, source, target, name)[0]}
            qx = {name: inputs(base, q, target, name)[0]}
            delta = fit_all(aligned, truth, target, [rule], x, qx)[rule]
            active = gates(base, q, target, np.median(np.log1p(aligned[..., target])))[gate]
            amounts = np.where(active, apply(base[..., target], delta, gate, strength), base[..., target])
            result[..., target] = amounts
        path = OUTPUT / f'{method}-predictions.csv'
        save_predictions(path, data, result, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), result)
        summary = [quantify(result[..., t], base[..., t], data.targets[data.val, t:t+1].astype(np.float64),
                            bins(data, data.train, data.val, t)) for t in (0, 1)]
        scores[method] = {'scores': metrics(data, result, data.val), 'pairing_ci': paired(data, base, result),
                          'selected_training_trial': group, 'effects_volume_and_energy': summary, 'ledger_sha256': sha256(path)}
        print(method, scores[method]['scores'], summary, flush=True)
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'development_source_hashes': inputs_hash,
                                         'phase6': metrics(data, base, data.val), 'results': scores,
                                         'historical_test_evaluations': 0})


if __name__ == '__main__':
    run()
