"""Integrate state uncertainty into the single-image joint mass likelihood."""

import argparse

import numpy as np
from scipy.special import ndtr, softmax

from . import metafood3d_v2_phase4_geo_mass_hypotheses as model
from . import metafood3d_v2_phase4_geo_mass_reference as current
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase3_nested_readout import subfolds
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


COMMON = model.COMMON
OUTPUT = COMMON.ROOT / 'metafood3d-v2-phase5-continuous-mass-v1'
MODES = ('point', 'integrated', 'student', 'conditional')
STRENGTHS = (0., .125, .25, .5, .75, 1.)


def prepare(data):
    rgb, outline, rgb_hash = COMMON.rgb_inputs(data)
    recipe, recipe_record = model.state.irclip.verify_features(data, model.state.irclip.IR_FEATURES, 768,
                                                              ['recipe_crop', 'recipe_full', 'recipe_parts'])
    geom, record = COMMON.checked_moge(model.dense.DENSE, data, model.dense.WEIGHT_SHA256)
    mass = model.state.training_mass(data)
    records, category = model.state.usda.survey_foods()
    codes, _, density, _, _ = model.state.usda.matched_anchors(data, mass, records, category)
    tags = np.full(len(data.objects), '', dtype=codes.dtype)
    tags[data.train] = codes
    prior = np.full(len(data.objects), np.nan)
    prior[data.train] = density
    return (rgb, recipe, outline, geom), (mass, tags, prior), {
        'dino_sha256': rgb_hash, 'irclip_sha256': recipe_record['sha256'], 'moge_sha256': record['features_sha256'],
        'outline_sha256': sha256(COMMON.FOREGROUND), 'usda_sha256': sha256(model.state.usda.USDA),
        'workbook_sha256': read_json(data.root / 'dataset.json')['audit']['workbook_sha256']}


def fit(data, bank, labels, fit_ids, query):
    if not np.isin(fit_ids, data.train).all() or np.intersect1d(fit_ids, query).size:
        raise ValueError('Only original fitting specimens may contribute measurement labels.')
    mass, codes, usda = labels
    inner = np.full((len(fit_ids), VIEWS, 3), np.nan)
    for owners, held in subfolds(data, fit_ids):
        inner[np.searchsorted(fit_ids, held)] = model.independent_estimates(data, bank, mass, owners, held)
    if not np.isfinite(inner).all():
        raise ValueError('Nested error reference must include every original fitting view.')
    truth = np.log(np.column_stack((data.targets[fit_ids], mass[fit_ids])).clip(.005))
    err = inner - truth[:, None]
    cutoffs = np.quantile(inner[..., 2], (.33, .67))
    groups = np.digitize(inner[..., 2], cutoffs)
    flat = err.reshape(-1, 3)
    global_cov = flat.T @ flat / len(flat) + .04 * np.eye(3)
    covariances = [global_cov]
    for i in range(3):
        local = err[groups == i]
        cov = (local.T @ local) / len(local) + .04 * np.eye(3)
        covariances.append(.55 * cov + .45 * global_cov)
    v = model.independent_estimates(data, bank, mass, fit_ids, query)
    rgb, recipe, _, _ = bank
    name = [f'{data.classes[i]}:{codes[i]}' for i in fit_ids]
    _, classes, _ = model.state.one_hot(data.classes[fit_ids])
    _, state_ids, support = model.state.one_hot(np.asarray(name))
    distribution, _ = model.state.food_state_posteriors(rgb, recipe, fit_ids, query, support, classes, state_ids)
    comp = np.where(np.isfinite(usda[fit_ids]), np.log(usda[fit_ids].clip(.005)), truth[:, 1] - truth[:, 2])
    return v, distribution['irclip'][2].reshape(len(query), VIEWS, len(fit_ids)), (truth[:, 2] - truth[:, 0], comp), \
        np.asarray(covariances), cutoffs


def median_mixture(weights, options, spread):
    low = options.min(1) - 3. * spread
    high = options.max(1) + 3. * spread
    for _ in range(16):
        at = .5 * (low + high)
        cdf = (weights * ndtr((at[:, None] - options) / spread[:, None])).sum(1)
        low = np.where(cdf < .5, at, low)
        high = np.where(cdf < .5, high, at)
    return .5 * (low + high)


def update(anchor, mass, belief, states, covariance, cutoffs):
    p = np.log(anchor.clip(.005)).reshape(-1, 2)
    flat_mass = mass.ravel()
    prior = np.log(belief.reshape(len(p), -1).clip(1.e-20))
    density, energy = states
    v = p[:, :1] + density
    e = p[:, 1:] - energy
    dv, de = v - flat_mass[:, None], e - flat_mass[:, None]
    groups = np.digitize(flat_mass, cutoffs) + 1
    results = {}
    for mode in MODES:
        assignments = groups if mode == 'conditional' else np.zeros(len(v), dtype=int)
        complete = np.empty_like(p)
        for k in np.unique(assignments):
            ids = np.flatnonzero(assignments == k)
            cov = covariance[k]
            precision = np.linalg.inv(model.CONTRAST @ cov @ model.CONTRAST.T)
            mass_precision = np.linalg.solve(cov, np.ones(3)).clip(0.)
            fractions = mass_precision / mass_precision.sum()
            radius = max(.05, float(np.sqrt(fractions @ cov @ fractions)))
            quadratic = (dv[ids] ** 2 * precision[0, 0] + de[ids] ** 2 * precision[1, 1] +
                         2. * dv[ids] * de[ids] * precision[0, 1])
            likelihood = -3. * np.log1p(quadratic / 4.) if mode == 'student' else -.5 * quadratic
            posterior = softmax(prior[ids] + likelihood, axis=1)
            central = fractions[0] * v[ids] + fractions[1] * e[ids] + fractions[2] * flat_mass[ids, None]
            for j, offset in enumerate((-density, energy)):
                centers = central + offset
                if mode == 'point':
                    order = np.argsort(centers, axis=1)
                    sorted_weights = np.take_along_axis(posterior, order, axis=1)
                    index = (sorted_weights.cumsum(1) < .5).sum(1).clip(0, posterior.shape[1] - 1)
                    complete[ids, j] = centers[np.arange(len(centers)), order[np.arange(len(centers)), index]]
                else:
                    complete[ids, j] = median_mixture(posterior, centers, np.full(len(centers), radius))
        results[mode] = (complete - p).clip(-.5, .5).reshape(anchor.shape)
    return {k: (value - results['point']).clip(-.4, .4) for k, value in results.items()}


def evaluate_training(data, bank, labels, strong, slots, energy):
    exact = strong[np.arange(len(slots))[:, None], slots].copy()
    exact[..., 1] = energy
    references = {'matched': np.full_like(strong, np.nan), 'strong': strong, 'exact-energy': exact}
    deltas = {name: {arm: np.full_like(value, np.nan) for arm in MODES[1:]} for name, value in references.items()}
    expected = data.targets[data.train, None]
    partitions = []
    for fit_ids, held in data.folds(COMMON.SEED):
        idx = np.searchsorted(data.train, held)
        inside = np.arange(len(idx))[:, None], slots[idx]
        estimates, distribution, hypotheses, covariance, cutoffs = fit(data, bank, labels, fit_ids, held)
        references['matched'][idx] = np.exp(estimates[..., :2].clip(-5., 9.3))
        for name, anchor in references.items():
            m, probs = estimates[..., 2], distribution
            if name == 'exact-energy':
                m, probs = m[inside], probs[inside]
            for k, value in update(anchor[idx], m, probs, hypotheses, covariance, cutoffs).items():
                if k != 'point':
                    deltas[name][k][idx] = value
        partitions.append(idx)
        print(f'Continuous mass fold {len(partitions)}/5.', flush=True)
    if not all(np.isfinite(v).all() for group in deltas.values() for v in group.values()):
        raise ValueError('Incomplete cross-fitted state likelihood evidence.')
    picked, grid = [], []
    for j in (0, 1):
        options = []
        for arm in MODES[1:]:
            for weight in STRENGTHS:
                proof = {}
                for name, value in references.items():
                    if name == 'exact-energy' and j == 0:
                        continue
                    base = value[..., j]
                    moved = base * np.exp(weight * deltas[name][arm][..., j])
                    diff = (np.abs(moved - expected[..., j]) - np.abs(base - expected[..., j])).mean(1)
                    by_fold = [float(diff[x].mean()) for x in partitions]
                    proof[name] = {'delta': float(diff.mean()), 'fold_wins': sum(x < 0 for x in by_fold), 'folds': by_fold}
                eligible = not weight or all(x['delta'] < 0. and x['fold_wins'] >= 4 for x in proof.values())
                options.append({'arm': arm, 'strength': weight, 'eligible': eligible, 'evidence': proof,
                                'worst': max(x['delta'] for x in proof.values())})
        picked.append(min((r for r in options if r['eligible']), key=lambda r: r['worst']))
        grid.append(options)
    return picked, grid, deltas


def run(args):
    data = Development.load(COMMON.PREPARED)
    bank, labels, provenance = prepare(data)
    strong, slots, energy = current.updated_reference(data)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': COMMON.SEED, 'source_sha256': sha256(__file__), 'inputs': provenance,
            'reference_sha256': sha256(current.ANCHOR), 'images_per_prediction': 1, 'test_evaluations': 0,
            'arms': list(MODES), 'strengths': list(STRENGTHS)}
    protocol, lock, archive = (output / n for n in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(protocol, plan)
        chosen, trials, shifts = evaluate_training(data, bank, labels, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], slots=slots,
                            **{f'{base}-{k}': value for base, arms in shifts.items() for k, value in arms.items()})
        result = {'plan_sha256': sha256(protocol), 'archive_sha256': sha256(archive), 'chosen': chosen, 'trials': trials,
                  'development_evaluations': 0, 'test_evaluations': 0}
        atomic_json(lock, result)
        print('Locked:', [(r['arm'], r['strength']) for r in chosen], flush=True)
        return

    signed = read_json(lock)
    if read_json(protocol) != plan or signed['plan_sha256'] != sha256(protocol) or signed['archive_sha256'] != sha256(archive):
        raise ValueError('Frozen continuous mass experiment inputs changed.')
    if not any(r['strength'] for r in signed['chosen']):
        print('No nonzero correction passed the training folds.', flush=True)
        return
    path = output / 'results.json'
    if path.exists():
        raise FileExistsError(path)
    q, distribution, hypotheses, covariance, cutoffs = fit(data, bank, labels, data.train, data.val)
    base = open_ledger(current.ANCHOR, data)
    shifts = update(base, q[..., 2], distribution, hypotheses, covariance, cutoffs)
    prediction = base.copy()
    for j, rule in enumerate(signed['chosen']):
        if rule['strength']:
            prediction[..., j] *= np.exp(rule['strength'] * shifts[rule['arm']][..., j])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, prediction, data.val)
    np.testing.assert_array_equal(prediction, open_ledger(ledger, data))
    result = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, prediction, data.val),
              'paired': paired(data, base, prediction), 'ledger_sha256': sha256(ledger),
              'training_lock_sha256': sha256(lock), 'test_evaluations': 0}
    atomic_json(path, result)
    print(f"Locked development composite {result['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(parser.parse_args())
