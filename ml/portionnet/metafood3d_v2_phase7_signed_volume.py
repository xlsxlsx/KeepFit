"""Recalibrate the volume of large estimates in either direction using original RGB geometry."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_phase7_scale_pairs as prior
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase7-signed-volume-v1')
ARMS = ('constant', 'size-only', 'shape-aware')
QUANTILES = (.5, .75, .9)
FACTORS = (.125, .25, .5, 1.)


def features(volume, outline, geo):
    return np.stack((np.log1p(volume), outline[..., 0], geo[..., 19], geo[..., 18], geo[..., 20],
                     geo[..., 15], geo[..., 17] - geo[..., 15], outline[..., 3], geo[..., 2],
                     geo[..., 20] - 1.5 * geo[..., 19]), axis=-1)


def predictions(fit_features, held_features, base, truth):
    obs = fit_features.reshape(-1, fit_features.shape[-1])
    center = np.median(obs, axis=0)
    spread = obs.std(0).clip(.05)
    normalized = ((obs - center) / spread).clip(-4., 4.)
    test = ((held_features - center) / spread).clip(-4., 4.)
    volume = base.ravel().clip(20.)
    delta = (truth[:, None] - base).ravel()
    high = base.ravel() >= np.quantile(truth, .75)
    # Relative residual bounds keep a single exceptionally large object from setting the correction.
    design_scale = volume / np.median(volume)
    result = {}
    for arm, use in zip(ARMS, (0, 1, obs.shape[-1]), strict=True):
        observed = np.column_stack((np.ones(len(obs)), normalized[:, :use]))
        x = observed * design_scale[:, None]
        candidate = np.concatenate((np.ones((*test.shape[:-1], 1)), test[..., :use]), axis=-1)
        prior_weight = np.where(high, 2., 1.)
        regularization = .3 * np.eye(x.shape[1])
        regularization[0, 0] = .05
        coeff = np.zeros(x.shape[1])
        for _ in range(10):
            residual = delta - x @ coeff
            huber = 35. / np.abs(residual).clip(35.)
            weighted_x = x.T * (huber * prior_weight)
            coeff = np.linalg.solve(weighted_x @ x / len(x) + regularization, weighted_x @ delta / len(x))
        result[arm] = (candidate @ coeff / np.median(volume)).clip(-.35, .35)
    return result


def adjust(volume, shift, factor, threshold, direction):
    chosen = np.maximum(shift, 0.) if direction == 'up-only' else shift
    delta = np.where(volume >= threshold, volume.clip(20.) * chosen * factor, 0.)
    return (volume + delta).clip(0.)


def select(data, features, base, slots):
    target = data.targets[data.train, 0].astype(np.float64)
    panel = {name: np.full_like(base, np.nan) for name in ARMS}
    levels = {p: np.zeros((len(base), 1)) for p in QUANTILES}
    outside = np.zeros(len(base), dtype=bool)
    folds = []
    for fit, query in data.folds(7):
        k, h = (np.searchsorted(data.train, x) for x in (fit, query))
        for name, value in predictions(features[k], features[h], base[k], target[k]).items():
            panel[name][h] = value
        for p in QUANTILES:
            levels[p][h] = np.quantile(target[k], p)
        outside[h] = tail.tail_masks(data, fit, query)['above_class_training_max'][:, 0]
        folds.append(h)
    exact = (np.arange(len(slots))[:, None], slots)
    prior_error = np.abs(base - target[:, None])
    candidates = []
    if not all(np.isfinite(x).all() for x in panel.values()):
        raise ValueError('Missing training diagnostics in the signed volume fit.')
    for arm in ARMS:
        for direction in ('signed', 'up-only'):
            for p in QUANTILES:
                for f in FACTORS:
                    changed = adjust(base, panel[arm], f, levels[p], direction)
                    delta = np.abs(changed - target[:, None]) - prior_error
                    scores = [float(delta[h].mean()) for h in folds]
                    aligned = [float(delta[exact][h].mean()) for h in folds]
                    mean, large = float(delta.mean()), float(delta[outside].mean())
                    pct = float((delta / target[:, None].clip(1.)).mean())
                    eligible = (mean < 0 and large < 0 and pct <= 0. and float(delta[exact].mean()) <= 0.
                                and sum(x < 0. for x in scores) >= 4 and sum(x < 0. for x in aligned) >= 4)
                    candidates.append({'arm': arm, 'direction': direction, 'high_volume_quantile': p, 'factor': f,
                                       'all_change_ml': mean, 'tail_change_ml': large, 'mape_change': pct,
                                       'folds': scores, 'aligned_folds': aligned, 'eligible': eligible})
    accepted = min((x for x in candidates if x['eligible']), key=lambda x: x['all_change_ml'], default=None)
    fallback = min(candidates, key=lambda x: x['all_change_ml'])
    return accepted, fallback, candidates


def run(stage):
    data = Development.load(tail.features.common.PREPARED)
    anchor, slots, _ = tail.incumbent.updated_reference(data)
    archive = prior.OUTPUT / 'training-oof.npz'
    signed = read_json(prior.OUTPUT / 'training-lock.json')
    if signed['oof_sha256'] != sha256(archive) or signed['phase6_sha256'] != sha256(prior.PARENT):
        raise ValueError('The exact Phase 6 control no longer matches its archive.')
    with np.load(archive, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], data.train)
        np.testing.assert_array_equal(z['slots'], slots)
        historical = tail.apply(anchor[..., 0], z['phase6'], prior.PARENT_STRENGTH)
    with np.load(tail.features.common.FOREGROUND, allow_pickle=False) as z:
        np.testing.assert_equal(z['fingerprint'].item(), data.fingerprint)
        outline = z['features']
    geo, proof = tail.features.common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    train = features(historical, outline[data.train], geo[data.train])
    lockfile = OUTPUT / 'training-lock.json'
    signature = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'parent_sha256': sha256(prior.PARENT),
                 'phase6_oof_sha256': signed['oof_sha256'], 'outline_sha256': sha256(tail.features.common.FOREGROUND),
                 'geometry_sha256': proof['features_sha256'], 'test_evaluations': 0, 'query_images': 1}
    if stage == 'train':
        if lockfile.exists():
            raise FileExistsError(lockfile)
        locked, proposed, trials = select(data, train, historical, slots)
        atomic_json(lockfile, {**signature, 'selected': locked, 'exploratory': proposed, 'trials': trials,
                               'development_evaluations': 0})
        print('Signed volume lock:', locked, 'exploratory', proposed, flush=True)
        return
    lock = read_json(lockfile)
    if any(lock[name] != x for name, x in signature.items()):
        raise ValueError('The signed volume training lock changed.')
    choice = lock['selected'] or lock['exploratory']
    parent = open_ledger(prior.PARENT, data)
    candidate = parent.copy()
    query = features(parent[..., 0], outline[data.val], geo[data.val])
    truth = data.targets[data.train, 0].astype(np.float64)
    delta = predictions(train, query, historical, truth)[choice['arm']]
    level = float(np.quantile(truth, choice['high_volume_quantile']))
    candidate[..., 0] = adjust(parent[..., 0], delta, choice['factor'], level, choice['direction'])
    ledger = OUTPUT / 'locked-predictions.csv'
    if ledger.exists():
        raise FileExistsError(ledger)
    save_predictions(ledger, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
    result = {'baseline': metrics(data, parent, data.val), 'candidate': metrics(data, candidate, data.val),
              'paired': paired(data, parent, candidate), 'strata': tail.stress_score(data, parent, candidate),
              'changed_rows': int((candidate[..., 0] != parent[..., 0]).sum()), 'activation_ml': level,
              'choice': choice, 'exploratory': lock['selected'] is None, 'test_evaluations': 0, 'development_evaluations': 1,
              'ledger_sha256': sha256(ledger), 'lock_sha256': sha256(lockfile)}
    atomic_json(OUTPUT / 'results.json', result)
    print(result['candidate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
