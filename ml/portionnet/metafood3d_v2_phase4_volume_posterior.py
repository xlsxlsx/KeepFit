"""Infer continuous portions from a physical observation model and visual food probabilities."""

import argparse

import numpy as np
from scipy.special import ndtr, softmax

from . import metafood3d_v2_phase4_geo_mass_reference as current
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-volume-posterior-v1'
ARMS = ('ordinary', 'heavy-tail', 'heterogeneous')
STRENGTHS = (0., .125, .25, .50, .75, 1.)


def design(outline, geo):
    # The logged widths should scale by a third of the logged volume change when shape is fixed.
    return np.stack((outline[..., 0] / 2., geo[..., 19] / 2., geo[..., 15], geo[..., 16],
                     (geo[..., 15] + geo[..., 16] + geo[..., 17]) / 3.), axis=-1).astype(np.float64)


def category_probabilities(data, features, fit, held, classes):
    similarity = 0.
    for x, weight in zip(features, (.5, .25, .25), strict=True):
        z = x[fit].mean(1)
        middle = z.mean(0)
        a = common.unit(z - middle)
        b = common.unit(x[held].reshape(len(held) * VIEWS, -1) - middle)
        similarity = similarity + weight * (b @ a.T)
    class_scores = []
    for label in classes:
        scores = similarity[:, data.classes[fit] == label]
        best = np.sort(scores, axis=1)[:, -3:]
        class_scores.append(.7 * best[:, -1] + .3 * best.mean(1))
    return softmax(17. * np.column_stack(class_scores), axis=1)


def fit_world(x, y, labels):
    fitted_ids, class_index, n = np.unique(labels, return_inverse=True, return_counts=True)
    average_y = np.bincount(class_index, weights=y) / n
    per_specimen = np.median(x, axis=1)
    origins = np.stack([per_specimen[class_index == i].mean(0) for i in range(len(n))])
    residual_y = y - average_y[class_index]
    residual_x = per_specimen - origins[class_index]
    physical_prior = np.full(x.shape[-1], 1. / 3.)
    prior_precision = max(12., .35 * float(residual_y @ residual_y))
    slope = (residual_y @ residual_x + prior_precision * physical_prior) / (residual_y @ residual_y + prior_precision)
    slope = slope.clip(.035, .8)
    expected = origins[class_index] + residual_y[:, None] * slope
    residual = x - expected[:, None]
    r = residual.reshape(-1, residual.shape[-1])
    cov = r.T @ r / len(r)
    cov = .75 * cov + .25 * np.diag(cov.diagonal()) + .015 * np.eye(x.shape[-1])
    class_scale = []
    conditional = []
    global_variance = max(.2, np.mean(residual_y ** 2))
    pooled_radial = np.mean(np.einsum('nvi,ij,nvj->nv', residual, np.linalg.inv(cov), residual))
    for i, count in enumerate(n):
        local = class_index == i
        variance = (np.sum(residual_y[local] ** 2) + 4. * global_variance) / (max(count - 1, 0) + 4.)
        class_scale.append(np.sqrt(variance))
        radius = np.mean(np.einsum('nvi,ij,nvj->nv', residual[local], np.linalg.inv(cov), residual[local]))
        conditional.append(((count * radius / max(pooled_radial, .01) + 8.) / (count + 8.)).clip(.5, 2.))
    return fitted_ids, average_y, origins, slope, cov, np.array(class_scale), np.array(conditional)


def posterior(x, prior, world, arm):
    _, mean, base, slope, covariance, width, conditional_scale = world
    noise = conditional_scale if arm == 'heterogeneous' else np.ones_like(mean)
    metric = np.linalg.solve(covariance, slope)
    precision = float(slope @ metric) / noise
    linear = ((x @ metric)[:, None] - (base @ metric)[None, :]) / noise
    shift = linear / precision
    distance = ((x @ np.linalg.inv(covariance) * x).sum(1, keepdims=True) +
                (base @ np.linalg.inv(covariance) * base).sum(1) - 2 * (x @ np.linalg.inv(covariance)) @ base.T) / noise
    mixtures = (1.,) if arm == 'ordinary' else (1., 2.6)
    log_weights = []
    centers, radii = [], []
    for multiplier, component_weight in zip(mixtures, (1.,) if len(mixtures) == 1 else (.8, .2), strict=True):
        variance = (width * multiplier) ** 2
        combined = 1. / (precision + 1. / variance)
        centers.append(mean[None, :] + linear * combined)
        radii.append(np.sqrt(combined))
        evidence = -.5 * (distance - linear * linear * combined + np.log1p(precision * variance) + x.shape[-1] * np.log(noise))
        log_weights.append(np.log(prior.clip(1.e-20)) + np.log(component_weight) + evidence)
    weight = softmax(np.concatenate(log_weights, axis=1), axis=1)
    mu = np.concatenate(centers, axis=1)
    std = np.concatenate(radii)[None]
    low, high = (np.full(len(x), c) for c in (np.log(.1), np.log(6000.)))
    for _ in range(23):
        center = .5 * (low + high)
        too_low = np.sum(weight * ndtr((center[:, None] - mu) / std), axis=1) < .5
        low = np.where(too_low, center, low)
        high = np.where(too_low, high, center)
    return np.exp(.5 * (low + high)).clip(.1, 6000.)


def predict(data, bank, features, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Physical class priors require disjoint original training objects.')
    world = fit_world(bank[fit], np.log(data.targets[fit, 0].astype(np.float64)), data.classes[fit])
    class_weights = category_probabilities(data, features, fit, held, world[0])
    query = bank[held].reshape(-1, bank.shape[-1])
    return {name: posterior(query, class_weights, world, name).reshape(len(held), VIEWS) for name in ARMS}, world[3]


def screen(data, oof, strong):
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    truth = data.targets[data.train, 0, None]
    candidates = []
    for name in ARMS:
        for weight in STRENGTHS:
            anchor = strong[..., 0]
            if name == 'ordinary':
                # Direct blend contrasts the ordinary generative reader with the current reference.
                estimate = (1. - weight) * anchor + weight * oof[name]
                tests = [(anchor, estimate)]
            else:
                tests = [(pred, common.transfer(pred, oof['ordinary'], oof[name], weight) if weight else pred)
                         for pred in (anchor, oof['ordinary'])]
            records = []
            for old, new in tests:
                change = (np.abs(new - truth) - np.abs(old - truth)).mean(1)
                fold_change = [float(change[g].mean()) for g in groups]
                records.append({'change': float(change.mean()), 'fold_change': fold_change, 'wins': sum(d < 0 for d in fold_change)})
            accepted = weight == 0. or all(x['wins'] >= 4 and x['change'] < 0 for x in records)
            candidates.append({'arm': name, 'strength': weight, 'eligible': accepted, 'records': records,
                               'worst_change': max(x['change'] for x in records)})
    return min((r for r in candidates if r['eligible']), key=lambda r: r['worst_change']), candidates


def run(args):
    data = Development.load(common.PREPARED)
    visual, outline, rgb_hash = common.rgb_inputs(data)
    geom, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = design(outline, geom)
    strong, _, _ = current.updated_reference(data)
    anchor = current.ANCHOR
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'source_sha256': sha256(__file__), 'rgb_sha256': rgb_hash,
            'moge_sha256': stamp['features_sha256'], 'outline_sha256': sha256(common.FOREGROUND),
            'anchor_sha256': sha256(anchor), 'test_evaluations': 0, 'images_per_prediction': 1, 'families': list(ARMS)}
    protocol, archive, lock = (output / k for k in ('plan.json', 'training-oof.npz', 'training-lock.json'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(protocol, plan)
        oof = {name: np.full((len(data.train), VIEWS), np.nan) for name in ARMS}
        records = []
        for fit, held in data.folds(common.SEED):
            estimates, slope = predict(data, bank, visual, fit, held)
            for name, v in estimates.items():
                oof[name][np.searchsorted(data.train, held)] = v
            records.append({'fit': fit.tolist(), 'held': held.tolist(), 'slopes': slope.tolist()})
            print(f'Continuous volume fold {len(records)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Incomplete original training OOF rows.')
        picked, grid = screen(data, oof, strong)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **oof)
        evidence = {'plan_sha256': sha256(protocol), 'archive_sha256': sha256(archive), 'choices': picked, 'grid': grid,
                    'folds': records, 'development_evaluations': 0, 'test_evaluations': 0,
                    'matched_oof_ml': {k: float(np.abs(x - data.targets[data.train, 0, None]).mean()) for k, x in oof.items()}}
        atomic_json(lock, evidence)
        print(evidence['matched_oof_ml'], picked, flush=True)
        return

    training = read_json(lock)
    if read_json(protocol) != plan or training['plan_sha256'] != sha256(protocol) or training['archive_sha256'] != sha256(archive):
        raise ValueError('Continuous posterior protocol changed.')
    chosen = training['choices']
    w = chosen['strength']
    if not w:
        print('No nonzero volume update qualified in grouped training.', flush=True)
        return
    results = output / 'results.json'
    if results.exists():
        raise FileExistsError(results)
    predicted, slope = predict(data, bank, visual, data.train, data.val)
    old = open_ledger(anchor, data)
    proposal = old.copy()
    if chosen['arm'] == 'ordinary':
        proposal[..., 0] = (1. - w) * old[..., 0] + w * predicted['ordinary']
    else:
        proposal[..., 0] = common.transfer(old[..., 0], predicted['ordinary'], predicted[chosen['arm']], w)
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, proposal, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), proposal)
    score = {'baseline': metrics(data, old, data.val), 'candidate': metrics(data, proposal, data.val),
             'paired': paired(data, old, proposal), 'training_lock_sha256': sha256(lock), 'ledger_sha256': sha256(ledger),
             'slope': slope.tolist(), 'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(results, score)
    print(f"Locked continuous volume composite {score['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(p.parse_args())
