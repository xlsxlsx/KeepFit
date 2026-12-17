"""Reconstruct a training-view-average embedding from one RGB using grouped covariance."""

import argparse

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_phase4_geo_reference as current
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-canonical-rgb-v1'
CONTROLS = ('original', 'subspace-only')
MODES = ('half-canonical', 'canonical')
STRENGTHS = (0., .125, .25, .50, .75, 1.)
WIDTH = 128


def projected(embeddings, fit, query):
    """Estimate a Wiener filter in the leading between-object subspace."""
    views = common.unit(embeddings[fit]).astype(np.float64)
    position = views.mean((0, 1))
    specimens = views.mean(1) - position
    _, singular, axes = np.linalg.svd(specimens, full_matrices=False)
    basis = axes[:WIDTH].T
    anchors = specimens @ basis
    observed = (views - position) @ basis
    held = (common.unit(embeddings[query]) - position) @ basis
    error = (observed - anchors[:, None]).reshape(-1, len(basis.T))
    noise = error.T @ error / len(error)
    covariance = np.diag(singular[:WIDTH] ** 2 / len(fit))
    system = covariance + noise
    system.flat[::len(system) + 1] += .10 * np.trace(system) / len(system)
    denoise = cho_solve(cho_factor(system), covariance)
    return anchors, (held, (.5 * (held + held @ denoise)), held @ denoise), float(np.trace(noise) / np.trace(system))


def kernel(left, right):
    a = common.unit(left)
    b = common.unit(right.reshape(-1, right.shape[-1]))
    fit, query = a @ a.T, b @ a.T
    return fit + np.exp(3. * (fit - 1.)), query + np.exp(3. * (query - 1.))


def predict(data, bank, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Canonical means can only come from the fitting specimens.')
    features, outline, geometry = bank
    train, held = common.visual_kernel(features, fit, query)
    shape_train, shape_held = 0., 0.
    for value, weight in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        aa, bb = common.physical_kernel(value, fit, query)
        shape_train = shape_train + weight * aa
        shape_held = shape_held + weight * bb
    all_kernels = {name: (0., 0.) for name in (*CONTROLS[1:], *MODES)}
    records = []
    for x, weight in zip(features, (.5, .25, .25), strict=True):
        anchors, variants, fraction = projected(x, fit, query)
        records.append(fraction)
        for key, canonical in zip(all_kernels, variants, strict=True):
            a, b = kernel(anchors, canonical)
            v, q = all_kernels[key]
            all_kernels[key] = (v + weight * a, q + weight * b)
    y = np.log1p(data.targets[fit].astype(np.float64))
    forecasts = {}
    models = {'original': (train, held)}
    for mode, (a, b) in all_kernels.items():
        models[mode] = (.5 * (train + a), .5 * (held + b))
    for name, (a, b) in models.items():
        prediction = common.readout(a + shape_train, b + shape_held, y)[0]
        forecasts[name] = np.expm1(prediction.clip(0., 9.3)).reshape(len(query), VIEWS, 2)
    return forecasts, records


def lock_rules(data, oof, strong, slots, energy):
    truth = data.targets[data.train, None]
    folds = [np.searchsorted(data.train, q) for _, q in data.folds(common.SEED)]
    exact = np.arange(len(slots))[:, None], slots
    results, evidence = [], []
    for t in (0, 1):
        trial = []
        for name in MODES:
            for control in CONTROLS:
                a, b = (oof[k][..., t] for k in (control, name))
                for strength in STRENGTHS:
                    refs = {'matched': (a, a, b), 'strong': (strong[..., t], a, b)}
                    if t == 1:
                        refs['exact_energy'] = energy, a[exact], b[exact]
                    record = {}
                    for key, (origin, old, new) in refs.items():
                        fit = common.transfer(origin, old, new, strength) if strength else origin
                        change = (np.abs(fit - truth[..., t]) - np.abs(origin - truth[..., t])).mean(1)
                        diffs = [float(change[part].mean()) for part in folds]
                        record[key] = {'delta': float(change.mean()), 'folds': diffs, 'wins': sum(x < 0 for x in diffs)}
                    eligible = strength == 0. or all(v['delta'] < 0. and v['wins'] >= 4 for v in record.values())
                    trial.append({'mode': name, 'control': control, 'strength': strength, 'eligible': eligible,
                                  'results': record, 'worst': max(x['delta'] for x in record.values())})
        results.append(min((r for r in trial if r['eligible']), key=lambda r: r['worst']))
        evidence.append(trial)
    return results, evidence


def run(args):
    data = Development.load(common.PREPARED)
    visual, outline, signature = common.rgb_inputs(data)
    geometry, spec = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = visual, outline, geometry
    strong, slots, energy = current.updated_reference(data)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(__file__), 'anchor_sha256': sha256(current.ANCHOR), 'rgb_sha256': signature,
            'outline_sha256': sha256(common.FOREGROUND), 'geometry_sha256': spec['features_sha256'],
            'appearance_width': WIDTH, 'control': list(CONTROLS), 'candidates': list(MODES), 'strengths': list(STRENGTHS)}
    plan_path, lock, archive = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(plan_path, plan)
        panel = {mode: np.full((len(data.train), VIEWS, 2), np.nan) for mode in (*CONTROLS, *MODES)}
        details = []
        for fit, held in data.folds(common.SEED):
            predictions, noise = predict(data, bank, fit, held)
            for name, values in predictions.items():
                panel[name][np.searchsorted(data.train, held)] = values
            details.append({'fit': fit.tolist(), 'held': held.tolist(), 'within_view_fraction': noise})
            print(f'Canonical RGB fold {len(details)}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in panel.values()):
            raise ValueError('Incomplete original training views.')
        choices, evidence = lock_rules(data, panel, strong, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **panel)
        mae = {key: np.abs(x - data.targets[data.train, None]).mean((0, 1)).tolist() for key, x in panel.items()}
        atomic_json(lock, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(archive), 'choices': choices,
                          'evidence': evidence, 'partitions': details, 'mae_ml_kcal': mae,
                          'development_evaluations': 0, 'test_evaluations': 0})
        print(mae, [(r['mode'], r['strength']) for r in choices], flush=True)
        return

    rules = read_json(lock)
    if read_json(plan_path) != plan or rules['plan_sha256'] != sha256(plan_path) or rules['oof_sha256'] != sha256(archive):
        raise ValueError('The canonical appearance plan changed.')
    if not any(r['strength'] for r in rules['choices']):
        print('Training-only selection kept the incumbent.', flush=True)
        return
    result = output / 'results.json'
    if result.exists():
        raise FileExistsError(result)
    outcomes, _ = predict(data, bank, data.train, data.val)
    baseline = open_ledger(current.ANCHOR, data)
    forecasts = baseline.copy()
    for j, gate in enumerate(rules['choices']):
        if gate['strength']:
            forecasts[..., j] = common.transfer(baseline[..., j], outcomes[gate['control']][..., j],
                                                outcomes[gate['mode']][..., j], gate['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, forecasts, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), forecasts)
    journal = {'baseline': metrics(data, baseline, data.val), 'candidate': metrics(data, forecasts, data.val),
               'paired': paired(data, baseline, forecasts), 'ledger_sha256': sha256(ledger),
               'training_lock_sha256': sha256(lock), 'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(result, journal)
    print(f"Locked canonical RGB composite {journal['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(p.parse_args())
