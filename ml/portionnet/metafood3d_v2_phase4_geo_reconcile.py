"""Reconcile volume, energy, and visual energy density with nested error covariance."""

import argparse

import numpy as np

from . import metafood3d_v2_phase4_shape as shape
from . import metafood3d_v2_phase4_shape_surface as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase3_nested_readout import subfolds
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = shape.common.ROOT / 'metafood3d-v2-phase4-geo-reconcile-v1'
CONSTRAINT = np.array([-1., 1., -1.])
ARMS = ('independent', 'correlated', 'conditional')
STRENGTHS = (0., .0625, .125, .25, .50, .75, 1.)


def predict_channels(data, bank, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('All supervision must belong to disjoint model fitting cohorts.')
    rgb, outline, geom = bank
    vis = shape.common.visual_kernel(rgb, fit, held)
    contour = shape.common.physical_kernel(outline, fit, held)
    physical = shape.common.physical_kernel(geom, fit, held)
    relative = shape.common.physical_kernel(shape.shape_inputs(geom), fit, held)
    truth = np.log(data.targets[fit].astype(np.float64).clip(.01))
    joint = shape.common.readout(*(v + .4 * o + .3 * g for v, o, g in zip(vis, contour, physical, strict=True)), truth)[0]
    density = shape.common.readout(*(v + .25 * g for v, g in zip(vis, relative, strict=True)), truth[:, 1] - truth[:, 0])[0]
    return np.column_stack((joint, density)).reshape(len(held), VIEWS, 3)


def evidence(bank, objects, x):
    _, outline, geom = bank
    return np.concatenate((x, outline[objects][..., [0, 3, 5, 9]], geom[objects][..., [0, 1, 11, 19]]), axis=-1)


def covariance_model(residual, train, query):
    errors = residual.reshape(-1, 3)
    individual = np.einsum('ai,aj->aij', errors, errors)
    covariance = individual.mean(0)
    x = train.reshape(-1, train.shape[-1]).astype(np.float64)
    q = query.reshape(-1, query.shape[-1]).astype(np.float64)
    center, scale = x.mean(0), x.std(0).clip(.04)
    x, q = [((values - center) / scale).clip(-5., 5.) for values in (x, q)]
    neighbors = 256
    parts = []
    xx = np.square(x).sum(1)
    for start in range(0, len(q), 128):
        chunk = q[start:start + 128]
        distance = np.square(chunk).sum(1)[:, None] + xx - 2. * chunk @ x.T
        positions = np.argpartition(distance, neighbors - 1, axis=1)[:, :neighbors]
        parts.append(individual[positions].mean(1))
    conditional = np.concatenate(parts).reshape(*query.shape[:2], 3, 3)
    return np.diag(covariance.diagonal()), covariance, .55 * conditional + .45 * covariance


def corrections(data, bank, fit, held):
    out = np.full((len(fit), VIEWS, 3), np.nan)
    for i, o in subfolds(data, fit):
        out[np.searchsorted(fit, o)] = predict_channels(data, bank, i, o)
    if not np.isfinite(out).all():
        raise ValueError('Incomplete inner predictions for error covariance.')
    truth = np.log(data.targets[fit].astype(np.float64).clip(.01))
    truth = np.column_stack((truth, truth[:, 1] - truth[:, 0]))
    query = predict_channels(data, bank, fit, held)
    model = covariance_model(out - truth[:, None], evidence(bank, fit, out), evidence(bank, held, query))
    weights = {}
    for name, matrix in zip(ARMS, model, strict=True):
        direction = matrix @ CONSTRAINT
        weights[name] = direction[..., :2] / (direction @ CONSTRAINT + .04)[..., None]
    return query, weights


def shift(anchor, density, weight):
    mismatch = (np.log(anchor[..., 1].clip(.01)) - np.log(anchor[..., 0].clip(.01)) - density).clip(-.80, .80)
    return (-weight * mismatch[..., None]).clip(-.40, .40)


def select(data, out, strong, same):
    targets = data.targets[data.train, None]
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(shape.common.SEED)]
    slots, energy = same
    at = np.arange(len(slots))[:, None], slots
    strongest = strong[at].copy()
    strongest[..., 1] = energy
    matched = np.exp(out['channels'][..., :2].clip(-5., 9.3))
    selected, grid = [], []
    for dim in (0, 1):
        options = []
        for arm in ARMS:
            weight = out[arm]
            density = out['channels'][..., 2]
            for strength in STRENGTHS:
                references = [(matched, density, weight), (strong, density, weight)]
                if dim == 1:
                    references.append((strongest, density[at], weight[at]))
                checks = []
                for before, source, allocation in references:
                    prior_value = before[..., dim]
                    step = shift(before, source, allocation)[..., dim]
                    after = prior_value * np.exp(strength * step)
                    error = (np.abs(after - targets[..., dim]) - np.abs(prior_value - targets[..., dim])).mean(1)
                    by_fold = [float(error[f].mean()) for f in folds]
                    checks.append({'mae_change': float(error.mean()), 'wins': sum(x < 0. for x in by_fold), 'folds': by_fold})
                options.append({'arm': arm, 'strength': strength, 'evidence': checks,
                                'worst': max(x['mae_change'] for x in checks),
                                'eligible': not strength or all(x['wins'] >= 4 and x['mae_change'] < 0. for x in checks)})
        selected.append(min((x for x in options if x['eligible']), key=lambda r: r['worst']))
        grid.append(options)
    return selected, grid


def run(stage, output):
    data = Development.load(shape.common.PREPARED)
    rgb, outline, rgb_digest = shape.common.rgb_inputs(data)
    geo, stamp = shape.common.checked_moge(shape.DENSE, data, shape.WEIGHT_SHA256)
    bank = rgb, outline, geo
    strong, slots, energy = prior.updated_reference(data)
    plan = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'seed': 7,
            'appearance_sha256': rgb_digest, 'geometry_sha256': stamp['features_sha256'],
            'anchor_sha256': sha256(prior.PARENT), 'images_per_prediction': 1, 'test_evaluations': 0}
    path, lock, archive = (output / f for f in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(path, plan)
        values = {key: np.full((len(data.train), VIEWS, width), np.nan) for key, width in
                  zip(('channels', *ARMS), (3, 2, 2, 2), strict=True)}
        for n, (fit, held) in enumerate(data.folds(7), 1):
            estimates, model = corrections(data, bank, fit, held)
            ids = np.searchsorted(data.train, held)
            values['channels'][ids] = estimates
            for name in ARMS:
                values[name][ids] = model[name]
            print(f'Joint physical covariance: fold {n}/5.', flush=True)
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError('Missing held original RGB identities.')
        best, grid = select(data, values, strong, (slots, energy))
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **values)
        atomic_json(lock, {'plan_sha256': sha256(path), 'oof_sha256': sha256(archive), 'selected': best, 'trials': grid,
                           'development_evaluations': 0, 'test_evaluations': 0})
        print([(x['arm'], x['strength']) for x in best], flush=True)
        return
    signed = read_json(lock)
    if read_json(path) != plan or signed['plan_sha256'] != sha256(path) or signed['oof_sha256'] != sha256(archive):
        raise ValueError('The original cross-fitted protocol changed.')
    if not any(x['strength'] for x in signed['selected']):
        print('No candidate passed the grouped training gate. Development skipped.', flush=True)
        return
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    channels, model = corrections(data, bank, data.train, data.val)
    anchor = open_ledger(prior.PARENT, data)
    result = anchor.copy()
    for dim, item in enumerate(signed['selected']):
        if item['strength']:
            change = shift(anchor, channels[..., 2], model[item['arm']])[..., dim] * item['strength']
            result[..., dim] *= np.exp(change)
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    score = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, result, data.val),
             'paired': paired(data, anchor, result), 'ledger_sha256': sha256(ledger), 'lock_sha256': sha256(lock),
             'images_per_prediction': 1, 'test_evaluations': 0}
    atomic_json(result_path, score)
    print(f"Locked development composite {score['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
