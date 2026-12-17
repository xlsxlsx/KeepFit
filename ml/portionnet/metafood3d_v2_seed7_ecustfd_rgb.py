"""Test auxiliary measured density supervision from independent ECUSTFD RGB crops."""

import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from .common import atomic_json, read_json, sha256
from .dinov2_rgb import META_NAME, MODEL_DIR, SIZE, WIDTH, load_encoder
from .metafood3d_v2_break25_crossfit import OUTPUT as CROSSFIT
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_density_gate import DINO, SEED, inputs, unit
from .metafood3d_v2_seed7_ecustfd import OUTPUT as DENSITY, STRENGTHS
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


EXTERNAL = Path('data/prepared/ecustfd-resized-author-v1')
MANIFEST = EXTERNAL / 'selected-single-view.csv'
PROVENANCE = EXTERNAL / 'provenance.json'
WEIGHTS = MODEL_DIR / META_NAME
ANCHOR = DENSITY / 'metaf-direct.csv'
OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-ecustfd-rgb-v1')
EXTERNAL_PENALTY, META_PENALTY = .50, .25
VARIANTS = ('meta-only', 'external-raw', 'external-aligned', 'external-shuffled')


def crop_bytes(row, root):
    path = (root / row['image_path']).resolve()
    if not path.is_relative_to((root / 'selected-rgb').resolve()):
        raise ValueError('ECUSTFD image path left its verified directory.')
    encoded = path.read_bytes()
    blob = hashlib.sha1(f'blob {len(encoded)}\0'.encode() + encoded).hexdigest()
    if blob != row['image_blob_sha1']:
        raise ValueError(f'ECUSTFD RGB changed for {row["specimen_id"]}.')
    with Image.open(BytesIO(encoded)) as image:
        if image.size != (int(row['image_width']), int(row['image_height'])):
            raise ValueError(f'ECUSTFD RGB size disagrees with the box for {row["specimen_id"]}.')
        x0, y0, x1, y1 = (int(row[field]) for field in ('food_x0', 'food_y0', 'food_x1', 'food_y1'))
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError(f'Invalid food box for {row["specimen_id"]}.')
        crop = image.convert('RGB').crop((x0, y0, x1, y1))
        return np.asarray(ImageOps.pad(crop, (SIZE, SIZE), Image.Resampling.BILINEAR, color=(0, 0, 0)))


@torch.inference_mode()
def external_features(data, output):
    provenance = read_json(PROVENANCE)
    marker = read_json(DINO.with_suffix('.json'))
    digest = sha256(MANIFEST)
    if (provenance['metafood_dataset'] != data.fingerprint or provenance['interpreted_volume_unit'] != 'mL'
            or provenance['manifest_sha256'][MANIFEST.name] != digest or marker['inputs']['weights'] != sha256(WEIGHTS)):
        raise ValueError('The ECUSTFD manifest or common DINOv2 checkpoint does not verify.')
    with MANIFEST.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    ids = [row['specimen_id'] for row in rows]
    if len(ids) != 77 or len(ids) != len(set(ids)):
        raise ValueError('The ECUSTFD manifest must contain 77 separate photographed specimens.')
    crops = np.stack([crop_bytes(row, EXTERNAL) for row in rows])
    model, _ = load_encoder(WEIGHTS, SEED)
    features = np.concatenate([model(x)[:, :WIDTH].numpy() for x in torch.from_numpy(crops).split(8)])
    mass = np.asarray([float(row['mass_g']) for row in rows])
    volume = np.asarray([float(row['volume_ml']) for row in rows])
    classes = np.asarray([data.labels.index(row['metafood_category_candidate']) for row in rows])
    if not np.isfinite(features).all() or np.any(mass <= 0) or np.any(volume <= 0):
        raise ValueError('Nonfinite RGB features or nonphysical ECUSTFD supervision.')
    archive = output / 'external-features.npz'
    np.savez(archive, ids=ids, features=features, mass_g=mass, volume_ml=volume, classes=classes)
    return unit(features), np.log(mass / volume), classes, sha256(archive)


def kernel(left, right):
    cosine = (left @ right.T).astype(np.float64).clip(-1., 1.)
    return .50 * cosine + .50 * np.exp(4 * (cosine - 1.))


def fit_estimates(data, features, external, fit, query, log_rho, log_kcal_g):
    outside, density, labels = external
    center = features[fit].mean((0, 1))
    support = unit(features[fit].mean(1) - center)
    held = unit(features[query].reshape(-1, WIDTH) - center)
    auxiliary = unit(outside - center)
    prior = np.stack((log_rho[fit], log_kcal_g[fit]), axis=1)
    intercept = np.median(prior, axis=0)
    control = kernel(support, support) + META_PENALTY * np.eye(len(support))
    local = kernel(held, support) @ np.linalg.solve(control, prior - intercept) + intercept
    features_with_aux = np.concatenate((support, auxiliary))
    penalties = np.repeat([META_PENALTY, EXTERNAL_PENALTY], [len(support), len(auxiliary)])
    domain = np.repeat([0., 1.], [len(support), len(auxiliary)])
    regularized = kernel(features_with_aux, features_with_aux) + np.diag(penalties) + .10 * np.outer(domain, domain)
    aligned = density.copy()
    shuffled = density.copy()
    rng = np.random.default_rng(SEED)
    for label in np.unique(labels):
        mask = labels == label
        nearby = fit[data.classes[fit] == label]
        if len(nearby):
            aligned[mask] += np.median(log_rho[nearby]) - np.median(density[mask])
        shuffled[mask] = rng.permutation(density[mask])
    targets = np.repeat(log_rho[fit, None], 3, axis=1)
    targets = np.vstack((targets, np.column_stack((density, aligned, shuffled))))
    learned = kernel(held, features_with_aux) @ np.linalg.solve(regularized, targets - intercept[0]) + intercept[0]
    outputs = np.column_stack((local[:, 0], learned)) + local[:, 1, None]
    return {key: values.reshape(len(query), VIEWS) for key, values in zip(VARIANTS, outputs.T, strict=True)}


def calibrate(base, priors, key, method, weight):
    reference = priors['meta-only'] if method == 'difference' else np.log(base[..., 1].clip(.01) / base[..., 0].clip(.01))
    delta = weight * np.clip(priors[key] - reference, -np.log(2.), np.log(2.))
    return np.stack((base[..., 0], base[..., 1] * np.exp(delta)), axis=-1)


def run(output):
    torch.set_num_threads(4)
    data = Development.load(PREPARED)
    output.mkdir(parents=True, exist_ok=True)
    external, ext_rho, classes, ext_digest = external_features(data, output)
    print(f'Encoded {len(external)} independent ECUSTFD crops on CPU.', flush=True)
    raw_features, _, base = inputs(data)
    # The original signed DINO cache's first entry is the prepared crop class token.
    features = raw_features[0]
    volume, kcal = data.targets.T
    mass = training_mass(data)
    train_rho = np.zeros(len(data.objects))
    train_kcal_g = np.zeros(len(data.objects))
    train_rho[data.train] = np.log(mass[data.train] / volume[data.train])
    train_kcal_g[data.train] = np.log(kcal[data.train].clip(.01) / mass[data.train])
    oof = {key: np.full(base.shape[:2], np.nan) for key in VARIANTS}
    for fold, (fit, held) in enumerate(data.folds(SEED), 1):
        estimates = fit_estimates(data, features, (external, ext_rho, classes), fit, held, train_rho, train_kcal_g)
        for key, values in estimates.items():
            oof[key][np.searchsorted(data.train, held)] = values
        print(f'Completed original training fold {fold}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in oof.values()):
        raise ValueError('Incomplete OOF predictions.')
    sweeps, chosen = {}, {}
    for key in VARIANTS:
        for method in ('direct',) if key == 'meta-only' else ('direct', 'difference'):
            rule = f'{key}-{method}'
            options = [{'readout': key, 'method': method, 'strength': weight,
                        'training_oof': metrics(data, calibrate(base, oof, key, method, weight), data.train)}
                       for weight in STRENGTHS]
            sweeps[rule] = options
            chosen[rule] = min(options, key=lambda option: option['training_oof']['selection_score'])
    lock = output / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'seed': SEED, 'original_training_objects': len(data.train),
                       'whole_object_training_folds': 5, 'external_objects': len(external),
                       'external_classes': Counter(data.labels[label] for label in classes),
                       'external_features_sha256': ext_digest, 'images_per_prediction': 1, 'test_evaluations': 0,
                       'development_used_for_selection': False, 'external_uses_measured_mass_and_volume_only': True,
                       'sources': {str(path): sha256(path) for path in (MANIFEST, PROVENANCE, WEIGHTS, DINO,
                                   CROSSFIT / 'training-oof.npz', Path(__file__))},
                       'meta_penalty': META_PENALTY, 'external_penalty': EXTERNAL_PENALTY,
                       'baseline_oof': metrics(data, base, data.train), 'sweeps': sweeps, 'selected': chosen})
    estimates = fit_estimates(data, features, (external, ext_rho, classes), data.train, data.val, train_rho, train_kcal_g)
    anchor = open_ledger(ANCHOR, data)
    summary = {'dataset': data.fingerprint, 'seed': SEED, 'test_evaluations': 0, 'images_per_prediction': 1,
               'reference_sha256': sha256(ANCHOR), 'training_lock_sha256': sha256(lock),
               'reference': metrics(data, anchor, data.val), 'candidates': {}}
    for rule, recipe in chosen.items():
        forecast = calibrate(anchor, estimates, recipe['readout'], recipe['method'], recipe['strength'])
        ledger = output / f'{rule}.csv'
        save_predictions(ledger, data, forecast, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), forecast)
        scores = metrics(data, forecast, data.val)
        summary['candidates'][rule] = {'metrics': scores, 'rule': recipe,
                                      'ledger_sha256': sha256(ledger), 'paired_vs_reference': paired(data, anchor, forecast)}
        print(f'{rule}: {scores["selection_score"]:.6%} at training-only strength {recipe["strength"]:.3f}.', flush=True)
    atomic_json(output / 'results.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=OUTPUT, type=Path)
    run(parser.parse_args().output)
