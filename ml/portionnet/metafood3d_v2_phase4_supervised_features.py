"""Learn supervised semantic and within-class size directions from grouped RGB features."""

import argparse

import numpy as np

from . import metafood3d_v2_phase4_shape_surface as current
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-supervised-features-v1'
ARMS = ('control', 'target-directions', 'within-class-directions', 'both-directions')
STRENGTHS = (0., .125, .25, .50, .75, 1.)


def response(data):
    y = data.targets[data.train].astype(np.float64)
    mass = training_mass(data)[data.train].astype(np.float64)
    return np.stack((np.log(y[:, 0]), np.log(y[:, 1].clip(.01)), np.log(mass),
                     np.log((y[:, 1] / mass).clip(.01)), np.log(y[:, 0] / mass)), axis=-1)


def standard_targets(raw):
    return ((raw - raw.mean(0)) / raw.std(0).clip(.04)).clip(-5., 5.)


def residualize(x, classes):
    refined = x.copy()
    for category in np.unique(classes):
        mask = classes == category
        refined[mask] -= x[mask].mean(0)
    return refined


def directions(visual, fit, query, targets, classes):
    observed, held = [], []
    observed_within, held_within = [], []
    for embeddings in visual:
        # Recover the feature span before pooling. Identity noise is estimated only from fit views.
        known = common.unit(embeddings[fit])
        q = common.unit(embeddings[query])
        origin = known.mean((0, 1))
        anchor = known.mean(1) - origin
        raw = known - known.mean(1, keepdims=True)
        noise = np.mean(raw.astype(np.float64) ** 2, axis=(0, 1))
        between = anchor.astype(np.float64).var(0)
        reliability = np.sqrt(between / (between + .75 * noise + 1.e-5))
        design = anchor * reliability
        result = []
        for centered, y in ((design, targets), (residualize(design, classes), residualize(targets, classes))):
            labels = standard_targets(y)
            gram = centered @ centered.T
            gram.flat[::len(gram) + 1] += np.trace(gram) / len(gram) * .8 + .03
            coefficients = centered.T @ np.linalg.solve(gram, labels)
            result.append(coefficients * reliability[:, None])
        normal, within = result
        observed.append((known - origin) @ normal)
        held.append((q - origin) @ normal)
        observed_within.append((known - origin) @ within)
        held_within.append((q - origin) @ within)
    return (np.concatenate(observed, axis=-1), np.concatenate(held, axis=-1)), (
        np.concatenate(observed_within, axis=-1), np.concatenate(held_within, axis=-1))


def forecasts(data, bank, quantities, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Feature projections require disjoint original train specimens.')
    visual, outline, geometry = bank
    a, b = common.visual_kernel(visual, fit, query)
    for x, weight in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        k, z = common.physical_kernel(x, fit, query)
        a, b = a + weight * k, b + weight * z
    depths = data.targets[fit].astype(np.float64)
    material, size = directions(visual, fit, query, quantities[np.searchsorted(data.train, fit)], data.classes[fit])

    def extra(values):
        matrix = np.concatenate(values)
        return common.physical_kernel(matrix, np.arange(len(fit)), np.arange(len(fit), len(matrix)))

    material_fit, material_held = extra(material)
    size_fit, size_held = extra(size)
    out = {}
    configs = ((0., 0.), (.4, 0.), (0., .4), (.2, .2))
    for name, (p, q) in zip(ARMS, configs, strict=True):
        values, _ = common.readout(a + p * material_fit + q * size_fit, b + p * material_held + q * size_held, np.log1p(depths))
        out[name] = np.expm1(values.clip(0., 9.3)).reshape(len(query), VIEWS, 2)
    return out


def select(data, panel, strong, slots, energy):
    target = data.targets[data.train, None]
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    match = np.arange(len(data.train))[:, None], slots
    choices, trials = [], []
    for i in (0, 1):
        options = []
        for name in ARMS[1:]:
            a, b = panel['control'][..., i], panel[name][..., i]
            for weight in STRENGTHS:
                refs = {'matched': (a, a, b), 'incumbent_proxy': (strong[..., i], a, b)}
                if i == 1:
                    refs['depth_aligned'] = (energy, a[match], b[match])
                proof = {}
                for key, (base, prior, new) in refs.items():
                    prediction = common.transfer(base, prior, new, weight) if weight else base
                    error = (np.abs(prediction - target[..., i]) - np.abs(base - target[..., i])).mean(1)
                    folds = [float(error[group].mean()) for group in groups]
                    proof[key] = {'mean_delta': float(error.mean()), 'fold_delta': folds, 'wins': sum(x < 0 for x in folds)}
                eligible = weight == 0 or all(s['mean_delta'] < 0 and s['wins'] >= 4 for s in proof.values())
                options.append({'arm': name, 'strength': weight, 'eligible': eligible, 'evidence': proof,
                                'worst': max(s['mean_delta'] for s in proof.values())})
        choices.append(min((c for c in options if c['eligible']), key=lambda c: c['worst']))
        trials.append(options)
    return choices, trials


def run(args):
    data = Development.load(common.PREPARED)
    visual, outline, rgb_hash = common.rgb_inputs(data)
    geo, info = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = visual, outline, geo
    y = response(data)
    strong, slots, energy = current.updated_reference(data)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(__file__), 'anchor_sha256': sha256(current.PARENT), 'dino_sha256': rgb_hash,
            'outline_sha256': sha256(common.FOREGROUND), 'moge_sha256': info['features_sha256'],
            'auxiliary_truth': ['mL', 'kcal', 'g', 'kcal/g', 'mL/g'], 'strengths': list(STRENGTHS)}
    plan_path, lock, oof = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        atomic_json(plan_path, plan)
        panels = {k: np.full((len(data.train), VIEWS, 2), np.nan) for k in ARMS}
        for n, (fit, held) in enumerate(data.folds(common.SEED), 1):
            values = forecasts(data, bank, y, fit, held)
            for key, guess in values.items():
                panels[key][np.searchsorted(data.train, held)] = guess
            print(f'Supervised directions fold {n}/5.', flush=True)
        if not all(np.isfinite(v).all() for v in panels.values()):
            raise ValueError('At least one fitting held view is missing.')
        selected, trials = select(data, panels, strong, slots, energy)
        np.savez_compressed(oof, ids=data.train, frames=data.view_indices[data.train], **panels)
        report = {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(oof), 'chosen': selected,
                  'trials': trials, 'development_evaluations': 0, 'test_evaluations': 0,
                  'mae_ml_kcal': {k: np.abs(x - data.targets[data.train, None]).mean((0, 1)).tolist() for k, x in panels.items()}}
        atomic_json(lock, report)
        print(report['mae_ml_kcal'], [(r['arm'], r['strength']) for r in selected], flush=True)
        return

    selected = read_json(lock)
    if read_json(plan_path) != plan or selected['plan_sha256'] != sha256(plan_path) or selected['oof_sha256'] != sha256(oof):
        raise ValueError('The selected supervised directions no longer match the original OOF.')
    if not any(row['strength'] for row in selected['chosen']):
        print('Training-only selection locked zero.', flush=True)
        return
    results = output / 'results.json'
    if results.exists():
        raise FileExistsError(results)
    predictions = forecasts(data, bank, y, data.train, data.val)
    base = open_ledger(current.PARENT, data)
    updated = base.copy()
    for j, row in enumerate(selected['chosen']):
        if row['strength']:
            updated[..., j] = common.transfer(base[..., j], predictions['control'][..., j], predictions[row['arm']][..., j], row['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, updated, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), updated)
    stats = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, updated, data.val),
             'paired': paired(data, base, updated), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock),
             'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(results, stats)
    print(f"Locked directional composite {stats['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(parser.parse_args())
