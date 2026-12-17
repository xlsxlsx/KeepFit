"""Predict volume from measured density states and visual estimates of the 3-D spectrum."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_geo_mass_reference as incumbent
from . import metafood3d_v2_phase4_shape as shape
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from scipy.spatial import ConvexHull
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


COMMON = shape.common
OUTPUT = COMMON.ROOT / 'metafood3d-v2-phase4-geo-spectral-volume-v1'
CONTROL = 'direct'
ARMS = ('appearance-mass', 'spectrum-mass', 'spectrum-mass-energy')
STRENGTHS = (0., .0625, .125, .25, .50, .75, 1.)


def spectra(data):
    path = data.root / 'geometry.npz'
    digest = sha256(path)
    if read_json(data.root / 'dataset.json')['cache_sha256'][path.name] != digest:
        raise ValueError('Training point cloud checksum changed.')
    rows = data.view_indices[data.train, 0] // VIEWS
    with np.load(path, allow_pickle=False) as cache:
        points = cache['points'][rows].astype(np.float64)
    centered = points - points.mean(1, keepdims=True)
    axes = np.linalg.eigvalsh(centered.transpose(0, 2, 1) @ centered / points.shape[1])
    ellipsoid = (4. * np.pi / 3.) * np.sqrt(np.prod(5. * axes, axis=1))
    hull = np.asarray([ConvexHull(p).volume for p in centered])
    values = np.full((len(data.objects), 3), np.nan)
    values[data.train] = np.column_stack((.5 * np.log(axes[:, 0] / axes[:, 2]), .5 * np.log(axes[:, 1] / axes[:, 2]),
                                          np.log(hull / ellipsoid)))
    return values, digest


def medians(value, weights):
    idx = value.argsort(axis=1)
    prior = np.take_along_axis(weights, idx, axis=1)
    k = (prior.cumsum(1) < .5).sum(1).clip(0, prior.shape[1] - 1)
    return value[np.arange(len(value)), idx[np.arange(len(value)), k]]


def fit(data, bank, labels, fit_ids, query):
    if np.intersect1d(fit_ids, query).size or not np.isin(fit_ids, data.train).all():
        raise ValueError('Only fitted original point clouds can supply measured spectra.')
    rgb, outline, geometry = bank
    mass, pca = labels
    features = (
        COMMON.visual_kernel(rgb, fit_ids, query),
        COMMON.physical_kernel(outline, fit_ids, query),
        COMMON.physical_kernel(geometry, fit_ids, query),
        COMMON.physical_kernel(shape.shape_inputs(geometry), fit_ids, query),
    )
    vis, contours, depth, relative = features
    quantity = np.column_stack((data.targets[fit_ids], mass[fit_ids]))
    truth = np.log(quantity.astype(np.float64).clip(.005))
    amounts = COMMON.readout(*(a + .4 * b + .3 * c for a, b, c in zip(vis, contours, depth, strict=True)), truth)[0]
    observed = pca[fit_ids]
    candidates = COMMON.readout(*(a + .85 * b + .2 * c for a, b, c in zip(vis, relative, contours, strict=True)), observed)[0]
    width = (observed.std(0) * .65).clip(.05)
    distance = np.mean(((candidates[:, None] - observed) / width) ** 2, axis=-1)
    appearance = vis[1]
    prior = 5. * (appearance - appearance.max(1, keepdims=True))
    nutrition = truth[:, 1] - truth[:, 2]
    material = truth[:, 2] - truth[:, 0]
    return amounts, prior, distance, nutrition, material


def estimates(inputs, energy, objects):
    amounts, prior, distance, nutrition, material = inputs
    known_mass = amounts[:, 2:3]
    energy_mass = np.log(energy.ravel().clip(.005))[:, None] - nutrition
    proposed = (('appearance-mass', prior, known_mass, 0.), ('spectrum-mass', prior - distance, known_mass, 0.),
                ('spectrum-mass-energy', prior - distance, .65 * known_mass + .35 * energy_mass, .5))
    collection = {CONTROL: np.exp(amounts[:, 0].clip(-5., 9.3)).reshape(objects, VIEWS)}
    for arm, weight, mass, agreement in proposed:
        discrepancy = (energy_mass - known_mass).clip(-2., 2.)
        log_p = weight - agreement * discrepancy ** 2
        likelihood = np.exp(log_p - log_p.max(1, keepdims=True))
        likelihood /= likelihood.sum(1, keepdims=True)
        volume = medians(mass - material, likelihood)
        collection[arm] = np.exp(volume.clip(-5., 9.3)).reshape(objects, VIEWS)
    return collection


def select(data, matched, real, strong):
    truth = data.targets[data.train, 0, None]
    options = []
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    pairs = ((CONTROL, 'appearance-mass'), (CONTROL, 'spectrum-mass'), (CONTROL, 'spectrum-mass-energy'),
             ('appearance-mass', 'spectrum-mass'), ('spectrum-mass', 'spectrum-mass-energy'))
    for control, arm in pairs:
        for strength in STRENGTHS:
            evidence = {}
            for name, anchor, values in (('matched', matched[control], matched), ('strong', strong, real)):
                adjusted = COMMON.transfer(anchor, values[control], values[arm], strength) if strength else anchor
                by_object = (np.abs(adjusted - truth) - np.abs(anchor - truth)).mean(1)
                grouped = [float(by_object[i].mean()) for i in folds]
                evidence[name] = {'mae_change': float(by_object.mean()), 'fold_wins': sum(x < 0 for x in grouped), 'folds': grouped}
            eligible = not strength or all(x['fold_wins'] >= 4 and x['mae_change'] < 0 for x in evidence.values())
            options.append({'arm': arm, 'control': control, 'strength': strength, 'eligible': eligible,
                            'worst': max(x['mae_change'] for x in evidence.values()), 'evidence': evidence})
    return min((p for p in options if p['eligible']), key=lambda p: p['worst']), options


def run(stage, output):
    data = Development.load(COMMON.PREPARED)
    rgb, outline, rgb_hash = COMMON.rgb_inputs(data)
    geo, metadata = COMMON.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    points, geometry_hash = spectra(data)
    labels = training_mass(data), points
    bank = rgb, outline, geo
    strong, _, _ = incumbent.updated_reference(data)
    plan = {'dataset': data.fingerprint, 'seed': 7, 'source_sha256': sha256(__file__), 'rgb_sha256': rgb_hash,
            'moge_sha256': metadata['features_sha256'], 'points_sha256': geometry_hash,
            'anchor_sha256': sha256(incumbent.ANCHOR), 'images_per_prediction': 1, 'test_evaluations': 0}
    lock_path, plan_path, archive = (output / n for n in ('training-lock.json', 'plan.json', 'training-oof.npz'))
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
        prediction = [{key: np.full(strong.shape[:2], np.nan) for key in (CONTROL, *ARMS)} for _ in range(2)]
        for n, (fitting, held) in enumerate(data.folds(7), 1):
            rows = np.searchsorted(data.train, held)
            inputs = fit(data, bank, labels, fitting, held)
            matched_energy = np.exp(inputs[0][:, 1].clip(-5., 9.3))
            for bucket, values in zip(prediction, (matched_energy, strong[rows, :, 1]), strict=True):
                for name, proposal in estimates(inputs, values, len(held)).items():
                    bucket[name][rows] = proposal
            print(f'Training spectral volume fold {n}/5.', flush=True)
        if not all(np.isfinite(x).all() for ref in prediction for x in ref.values()):
            raise ValueError('At least one original training RGB is missing.')
        picked, grid = select(data, *prediction, strong[..., 0])
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train],
                            **{f'{r}-{key}': value for r, bank in zip(('matched', 'strong'), prediction, strict=True)
                               for key, value in bank.items()})
        atomic_json(lock_path, {'choice': picked, 'trials': grid, 'oof_sha256': sha256(archive), 'plan_sha256': sha256(plan_path),
                                'test_evaluations': 0, 'development_evaluations': 0})
        print(picked, flush=True)
        return

    locked = read_json(lock_path)
    if read_json(plan_path) != plan or locked['oof_sha256'] != sha256(archive) or locked['plan_sha256'] != sha256(plan_path):
        raise ValueError('Frozen spectral model inputs or training evidence changed.')
    chosen = locked['choice']
    if not chosen['strength']:
        print('Training selected zero volume correction. Development scoring skipped.', flush=True)
        return
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    anchor = open_ledger(incumbent.ANCHOR, data)
    panels = estimates(fit(data, bank, labels, data.train, data.val), anchor[..., 1], len(data.val))
    adjusted = anchor.copy()
    adjusted[..., 0] = COMMON.transfer(anchor[..., 0], panels[chosen['control']], panels[chosen['arm']], chosen['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, adjusted, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), adjusted)
    record = {'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, adjusted, data.val),
              'paired': paired(data, anchor, adjusted), 'test_evaluations': 0, 'images_per_prediction': 1,
              'training_lock_sha256': sha256(lock_path), 'ledger_sha256': sha256(ledger)}
    atomic_json(result_path, record)
    print(f"Locked development composite {record['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
