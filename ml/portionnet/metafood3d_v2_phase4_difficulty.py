"""Learn a residual specialist from specimen errors in strictly nested training folds."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase3_view_kernel as baseline
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_phase3_nested_readout import subfolds
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-difficulty-v1'
ARMS = ('control', 'hard', 'underestimates', 'balanced-tail', 'conditional-mix')
STRENGTHS = (0., .125, .25, .5, .75, 1.)


def kernels(bank, fit, held):
    rgb, outline, depth = bank
    result = list(common.visual_kernel(rgb, fit, held))
    for features, multiplier in ((outline, .4), (depth, common.GEO_WEIGHT)):
        for target, contribution in zip(result, common.physical_kernel(features, fit, held), strict=True):
            target += multiplier * contribution
    return result


def control_readout(fitted, held, truth):
    value, _ = common.readout(fitted, held, np.log1p(truth))
    return np.expm1(value.clip(0., 9.3)).reshape(-1, VIEWS, 2)


def fit_weighted(gram, cross, truth, weight):
    y = np.log1p(truth)
    result = []
    for target in (0, 1):
        w = weight[:, target]
        matrix = gram.astype(np.float64)
        matrix.flat[::len(matrix) + 1] += common.PENALTY / w
        center = np.average(y[:, target], weights=w)
        coef = np.linalg.solve(matrix, y[:, target] - center)
        result.append(np.expm1((center + cross @ coef).clip(0., 9.3)))
    return np.column_stack(result).reshape(-1, VIEWS, 2)


def nested_error(data, bank, fit):
    oof = np.full((len(fit), VIEWS, 2), np.nan)
    partitions = []
    for inner, held in subfolds(data, fit):
        np.testing.assert_array_equal(np.sort(np.r_[inner, held]), fit)
        gram, cross = kernels(bank, inner, held)
        oof[np.searchsorted(fit, held)] = control_readout(gram, cross, data.targets[inner])
        partitions.append(held.tolist())
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete inner folds for difficulty weighting.')
    return oof, partitions


def rescale(x):
    return 1. + 3. * (x / np.maximum(np.quantile(x, .85, axis=0), 1.)).clip(0., 2.)


def risk_features(amount, raw):
    log = np.log1p(amount)
    return np.concatenate((log, log[..., 1:2] - log[..., :1], raw), axis=-1)


def risk_fit(train, test, observation):
    raw = train.reshape(-1, train.shape[-1]).astype(np.float64)
    center = np.median(raw, axis=0)
    scale = raw.std(0).clip(.03)
    a = ((raw - center) / scale).clip(-5., 5.)
    c = ((test.reshape(-1, test.shape[-1]) - center) / scale).clip(-5., 5.)
    y = observation.reshape(-1, observation.shape[-1])
    origin = y.mean(0)
    matrix = a.T @ a
    matrix.flat[::len(matrix) + 1] += .2 * len(y)
    coefficient = np.linalg.solve(matrix, a.T @ (y - origin))
    return np.clip(c @ coefficient + origin, 0., 1.).reshape(*test.shape[:2], y.shape[-1])


def predict(data, bank, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Nested calibration must exclude whole original held specimens.')
    inner, groups = nested_error(data, bank, fit)
    truth = data.targets[fit].astype(np.float64)
    residual = truth[:, None] - inner
    absolute = np.abs(residual).mean(1)
    positive = np.maximum(residual, 0.).mean(1)
    upper = np.quantile(truth, .75, axis=0)
    weights = {'hard': rescale(absolute), 'underestimates': rescale(positive),
               'balanced-tail': rescale(positive) * (1. + .75 * (truth >= upper))}
    gram, cross = kernels(bank, fit, held)
    control = control_readout(gram, cross, truth)
    panels = {'control': control}
    for key, weight in weights.items():
        panels[key] = fit_weighted(gram, cross, truth, weight / weight.mean(0))
    _, outline, geometry = bank
    # Only image-derived signals can route a held view. Signed errors are labels exclusively within the fitting folds.
    signals = np.concatenate((outline[..., :10], geometry[..., (0, 1, 4, 10, 17, 18, 19, 20)]), axis=-1)
    threshold = np.quantile(positive, .7, axis=0)
    high = (residual >= threshold).astype(np.float64)
    confidence = risk_fit(risk_features(inner, signals[fit]), risk_features(control, signals[held]), high)
    gate = ((confidence - .15) / .30).clip(0., 1.)
    panels['conditional-mix'] = control + gate * (panels['balanced-tail'] - control)
    return panels, {'inner_held_ids': groups, 'median_underestimate': np.median(positive, axis=0).tolist(),
                    'mean_held_routing_strength': gate.mean((0, 1)).tolist()}


def lock_choices(data, panel, strong, slots, latest_energy):
    y = data.targets[data.train, None]
    picked, grid = [], []
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    patch = np.arange(len(data.train))[:, None], slots
    for endpoint in (0, 1):
        candidates = []
        for arm in ARMS[1:]:
            a, b = (panel[k][..., endpoint] for k in ('control', arm))
            for strength in STRENGTHS:
                references = [(a, a, b), (strong[..., endpoint], a, b)]
                if endpoint == 1:
                    references.append((latest_energy, a[patch], b[patch]))
                evidence = []
                for reference, control, proposal in references:
                    after = common.transfer(reference, control, proposal, strength) if strength else reference
                    delta = (np.abs(after - y[..., endpoint]) - np.abs(reference - y[..., endpoint])).mean(1)
                    folds = [float(delta[group].mean()) for group in groups]
                    evidence.append({'mae_change': float(delta.mean()), 'folds': folds, 'wins': sum(d < 0 for d in folds)})
                eligible = strength == 0. or all(r['wins'] >= 4 and r['mae_change'] < 0. for r in evidence)
                candidates.append({'arm': arm, 'strength': strength, 'evidence': evidence, 'eligible': eligible,
                                   'worst_mae_change': max(r['mae_change'] for r in evidence)})
        picked.append(min((r for r in candidates if r['eligible']), key=lambda r: r['worst_mae_change']))
        grid.append(candidates)
    return picked, grid


def run(args):
    data = Development.load(common.PREPARED)
    rgb, outline, rgb_hash = common.rgb_inputs(data)
    geometry, info = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = rgb, outline, geometry
    strong, slots, energy, reference = baseline.strong_reference(data)
    plan = {'seed': common.SEED, 'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
            'rgb_sha256': rgb_hash, 'geometry_sha256': info['features_sha256'], 'reference': reference,
            'anchor_sha256': sha256(baseline.ANCHOR), 'strict_outer_inner': [5, 4],
            'images_per_prediction': 1, 'test_evaluations': 0}
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = args.output / 'plan.json'
    archive = args.output / 'training-oof.npz'
    lock = args.output / 'training-lock.json'
    if args.stage == 'train':
        if lock.exists() or archive.exists():
            raise FileExistsError('Training study already finalized.')
        atomic_json(protocol, plan)
        panel = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in ARMS}
        proof = []
        for fit, held in data.folds(common.SEED):
            values, nested = predict(data, bank, fit, held)
            for arm, answer in values.items():
                panel[arm][np.searchsorted(data.train, held)] = answer
            proof.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist(), **nested})
            print(f'Nested difficulty fold {len(proof)}/5 complete.', flush=True)
        if not all(np.isfinite(v).all() for v in panel.values()):
            raise ValueError('Missing OOF difficulty scores.')
        choices, grid = lock_choices(data, panel, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **panel)
        errors = {k: np.abs(x - data.targets[data.train, None]).mean((0, 1)).tolist() for k, x in panel.items()}
        atomic_json(lock, {'plan_sha256': sha256(protocol), 'oof_sha256': sha256(archive),
                          'choices': choices, 'trials': grid, 'folds': proof, 'mae_ml_kcal': errors,
                          'development_evaluations': 0, 'test_evaluations': 0})
        print(errors, [(r['arm'], r['strength']) for r in choices], flush=True)
        return
    signed = read_json(lock)
    if read_json(protocol) != plan or signed['oof_sha256'] != sha256(archive) or signed['plan_sha256'] != sha256(protocol):
        raise ValueError('Difficulty benchmark no longer uses its locked training configuration.')
    if not any(item['strength'] for item in signed['choices']):
        print('No locked transfer. Development scoring skipped.', flush=True)
        return
    results = args.output / 'results.json'
    if results.exists():
        raise FileExistsError(results)
    panel, _ = predict(data, bank, data.train, data.val)
    anchor = open_ledger(baseline.ANCHOR, data)
    prediction = anchor.copy()
    for j, item in enumerate(signed['choices']):
        if item['strength']:
            prediction[..., j] = common.transfer(anchor[..., j], panel['control'][..., j], panel[item['arm']][..., j], item['strength'])
    csv_path = args.output / 'locked-predictions.csv'
    save_predictions(csv_path, data, prediction, data.val)
    np.testing.assert_array_equal(open_ledger(csv_path, data), prediction)
    outcome = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, prediction, data.val),
               'paired': paired(data, anchor, prediction), 'lock_sha256': sha256(lock), 'ledger_sha256': sha256(csv_path),
               'test_evaluations': 0}
    atomic_json(results, outcome)
    print(f"Locked development score: {outcome['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
