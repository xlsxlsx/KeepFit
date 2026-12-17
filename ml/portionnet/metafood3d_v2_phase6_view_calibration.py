"""Estimate and suppress recurring view shifts in single-image portion predictions."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase5_unidepth_reference as incumbent
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase6-view-calibration-v1'
STRENGTHS = (0., .0625, .125, .25, .5, .75, 1.)
ARMS = ('shape', 'rgb-shape', 'conditional', 'conditional-robust')
NEIGHBORS = 12
PENALTY = .018
RGB_WIDTH = 16
COND_WIDTH = 8


def geometry_cues(outline, geometry):
    outline = outline.astype(np.float64)
    geometry = geometry.astype(np.float64)
    derived = (outline[..., 1] - outline[..., 2],
               .5 * (outline[..., 7] - outline[..., 6]),
               geometry[..., 16] - geometry[..., 15],
               geometry[..., 17] - geometry[..., 16],
               geometry[..., 20] - 1.5 * geometry[..., 19],
               geometry[..., 18] - 1.5 * geometry[..., 19],
               geometry[..., 21] - geometry[..., 19],
               geometry[..., 6] + .5 * outline[..., 0])
    return np.concatenate((outline, geometry, np.stack(derived, axis=-1)), axis=-1)


def normalized(values, fit):
    flat = values[fit].reshape(-1, values.shape[-1])
    limits = np.quantile(flat, [.05, .50, .95], axis=0)
    spread = ((limits[2] - limits[0]) / 3.29).clip(.015)
    return ((values - limits[1]) / spread).clip(-5., 5.)


def view_coordinates(bank, fit, held):
    visual, shape = bank
    color = [common.unit(x).astype(np.float32) for x in visual]
    rgb = color[0]
    center = rgb[fit].mean((0, 1))
    anchors = rgb[fit].mean(1) - center
    query = rgb[held] - center
    similarities = []
    for value in color:
        origin = value[fit].mean((0, 1))
        left, right = common.unit(value[fit].mean(1) - origin), common.unit(value[held] - origin)
        similarities.append(right @ left.T)
    likeness = .5 * similarities[0] + .25 * (similarities[1] + similarities[2])
    selection = np.argpartition(-likeness, NEIGHBORS - 1, axis=-1)[..., :NEIGHBORS]
    chosen_scores = np.take_along_axis(likeness, selection, axis=-1).astype(np.float64)
    weights = np.exp(13. * (chosen_scores - chosen_scores.max(-1, keepdims=True)))
    weights /= weights.sum(-1, keepdims=True)

    def local_average(values):
        return np.einsum('qkn,qknd->qkd', weights, values[selection])

    centered_rgb = rgb[fit] - rgb[fit].mean(1, keepdims=True)
    flat_rgb = centered_rgb.reshape(-1, rgb.shape[-1])
    covariance = flat_rgb.T @ flat_rgb / len(flat_rgb)
    _, within_axes = np.linalg.eigh(covariance)
    within_axes = within_axes[:, -RGB_WIDTH:]
    within_scale = (flat_rgb @ within_axes).std(0).clip(.01)
    rgb_fit = (centered_rgb @ within_axes / within_scale).clip(-5., 5.)
    rgb_held = ((query - local_average(anchors)) @ within_axes / within_scale).clip(-5., 5.)

    covariance = anchors.T @ anchors / len(anchors)
    between_values, between_axes = np.linalg.eigh(covariance)
    between_axes = between_axes[:, -COND_WIDTH:]
    between_scale = np.sqrt(between_values[-COND_WIDTH:]).clip(.0001)
    context_fit = (anchors @ between_axes / between_scale).clip(-3., 3.)
    context_held = (local_average(anchors) @ between_axes / between_scale).clip(-3., 3.)
    shape = normalized(shape, fit)
    typical = shape[fit].mean(1)
    shape_fit = shape[fit] - typical[:, None]
    shape_held = shape[held] - local_average(typical)

    base_fit = np.concatenate((shape_fit, rgb_fit), axis=-1)
    base_held = np.concatenate((shape_held, rgb_held), axis=-1)
    interaction_fit = (base_fit[..., None] * context_fit[:, None, None]).reshape(*base_fit.shape[:2], -1)
    interaction_held = (base_held[..., None] * context_held[:, :, None]).reshape(*base_held.shape[:2], -1)
    def conditioned(a, b):
        return np.concatenate((a, .5 * b), axis=-1)

    return {'shape': (shape_fit, shape_held), 'rgb-shape': (base_fit, base_held),
            'conditional': (conditioned(base_fit, interaction_fit), conditioned(base_held, interaction_held))}


def fit_shifts(data, bank, fit, held, target):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('View shifts require disjoint fitting and query objects.')
    fit_target = np.log1p(target[np.searchsorted(data.train, fit)])
    center = fit_target.mean(1, keepdims=True)
    relative = (fit_target - center).reshape(-1, 2)
    bases = view_coordinates(bank, fit, held)
    answer = {}
    for arm in ARMS:
        a, b = bases['conditional' if arm == 'conditional-robust' else arm]
        train = a.reshape(-1, a.shape[-1])
        if arm != 'conditional-robust':
            weights = np.ones(len(train))
        else:
            # Downweight specimen series with extreme shifts that a smooth correction cannot recover.
            deviation = np.square(fit_target - center).mean((1, 2)) ** .5
            weights = np.repeat(1. / np.maximum(1., deviation / .27), VIEWS)
        gram = (train.T * weights) @ train
        gram.flat[::len(gram) + 1] += PENALTY * weights.sum()
        coeff = np.linalg.solve(gram, (train.T * weights) @ relative)
        answer[arm] = (b @ coeff).clip(-.40, .40)
    return answer


def corrected(reference, shift, strength):
    return np.expm1((np.log1p(reference) - strength * shift).clip(0.))


def spread(prediction):
    # A robust cross-angle measure in physical units, equally weighted across specimens.
    quantiles = np.quantile(prediction, [.10, .90], axis=1)
    return quantiles[1] - quantiles[0]


def choose(data, panels, reference, slots, signed_energy):
    target = data.targets[data.train, None].astype(np.float64)
    folds = [np.searchsorted(data.train, h) for _, h in data.folds(common.SEED)]
    exact = np.arange(len(slots))[:, None], slots
    preferred, trials = [], []
    for j in (0, 1):
        baseline = reference[..., j]
        aligned = baseline[exact] if j == 0 else signed_energy
        previous_spread = spread(baseline)
        variance_floor = float(.03 * previous_spread.mean())
        options = []
        for name, shift in panels.items():
            for strength in STRENGTHS:
                proposed = corrected(baseline, shift[..., j], strength)
                proposed_aligned = corrected(aligned, shift[..., j][exact], strength)
                evidence = {}
                for k, a, b in (('all', baseline, proposed), ('exact_3', aligned, proposed_aligned)):
                    delta = (np.abs(b - target[..., j]) - np.abs(a - target[..., j])).mean(1)
                    by_fold = [float(delta[f].mean()) for f in folds]
                    evidence[k] = {'mean': float(delta.mean()), 'by_fold': by_fold,
                                   'wins': sum(x < 0. for x in by_fold)}
                diff = float((spread(proposed) - previous_spread).mean())
                accepted = strength == 0. or (diff <= -variance_floor
                                               and all(e['mean'] <= 0 and e['wins'] >= 4 for e in evidence.values()))
                options.append({'arm': name, 'strength': strength, 'mae_change': evidence,
                                'spread_change': diff, 'eligible': accepted})
        best = min((r for r in options if r['eligible']), key=lambda r: r['spread_change'])
        trials.append(options)
        preferred.append(best)
    return preferred, trials


def run(stage, output):
    data = Development.load(common.PREPARED)
    visual, outline, dino_hash = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = visual, geometry_cues(outline, geometry)
    reference, slots, energy = incumbent.updated_reference(data)
    plan = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
            'dino_sha256': dino_hash, 'moge_sha256': stamp['features_sha256'],
            'outline_sha256': sha256(common.FOREGROUND), 'anchor_sha256': sha256(incumbent.ANCHOR),
            'arms': list(ARMS), 'strengths': list(STRENGTHS), 'neighbors': NEIGHBORS,
            'images_per_prediction': 1, 'test_evaluations': 0,
            'selection': 'greatest q90-q10 spread reduction (minimum 3%), non-increasing MAE and four wins on all and signed views',
            'training_proxy': 'Second-level grouped folds reuse first-level archived predictions whose training sets overlap.'}
    plan_path, lock_path, archive = (output / key for key in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=True)
        if lock_path.exists():
            raise FileExistsError(lock_path)
        atomic_json(plan_path, plan)
        panels = {key: np.full_like(reference, np.nan) for key in ARMS}
        for step, (fit, held) in enumerate(data.folds(common.SEED), 1):
            result = fit_shifts(data, bank, fit, held, reference)
            rows = np.searchsorted(data.train, held)
            for key, value in result.items():
                panels[key][rows] = value
            print(f'View calibration fold {step}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in panels.values()):
            raise ValueError('Missing training RGB view calibrations.')
        preferred, trials = choose(data, panels, reference, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train],
                            slots=slots, reference=reference, energy=energy, **panels)
        atomic_json(lock_path, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(archive),
                               'chosen': preferred, 'results': trials,
                               'reference_mean_spread_ml_kcal': spread(reference).mean(0).tolist(),
                               'development_evaluations': 0, 'test_evaluations': 0})
        print(f'Locked view calibrations: {preferred}', flush=True)
        return

    lock = read_json(lock_path)
    if read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path) or lock['oof_sha256'] != sha256(archive):
        raise ValueError('The view calibration plan changed between training and evaluation.')
    rules = lock['chosen']
    if not any(rule['strength'] for rule in rules):
        print('No nonzero correction qualified.', flush=True)
        return
    predictions = fit_shifts(data, bank, data.train, data.val, reference)
    baseline = open_ledger(incumbent.ANCHOR, data)
    candidate = baseline.copy()
    for j, rule in enumerate(rules):
        candidate[..., j] = corrected(baseline[..., j], predictions[rule['arm']][..., j], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    if ledger.exists():
        raise FileExistsError(ledger)
    save_predictions(ledger, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
    report = {'baseline': metrics(data, baseline, data.val), 'candidate': metrics(data, candidate, data.val),
              'paired_delta': paired(data, baseline, candidate),
              'baseline_mean_spread_ml_kcal': spread(baseline).mean(0).tolist(),
              'candidate_mean_spread_ml_kcal': spread(candidate).mean(0).tolist(),
              'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock_path),
              'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(output / 'results.json', report)
    print(f'Locked view calibration: {report}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
