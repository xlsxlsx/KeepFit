"""Cross-fit an RGB density distribution and apply a bounded energy correction."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_crossfit import MOGE, OUTPUT as CROSSFIT
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, OUTPUT as UNDER30, VIEWS, foreground_cache, metrics, save_predictions


SEED = 7
RESEARCH = Path('research/portionnet')
OUTPUT = RESEARCH / 'metafood3d-v2-seed7-density-gate-v1'
DINO = RESEARCH / 'metafood3d-v2-break25-neural-v1/dinov2-features.npz'
INCUMBENT = RESEARCH / 'metafood3d-v2-break25-review-v1/crop_and_full_average_equal.csv'
PRIORS = {'appearance': (0., 0.), 'semantic': (.75, 0.), 'semantic_shape': (.75, .55)}
QUANTILES = (.10, .20, .30, .50, .70, .80, .90)
INTERVALS = {'central_80': (0, 6), 'central_60': (1, 5), 'central_40': (2, 4), 'median': (3, 3)}


def unit(array):
    return array / np.linalg.norm(array, axis=-1, keepdims=True).clip(1.e-6)


def softmax(array):
    weights = np.exp(array - array.max(1, keepdims=True))
    return weights / weights.sum(1, keepdims=True)


def inputs(data):
    dino_stamp = read_json(DINO.with_suffix('.json'))
    moge_stamp = read_json(MOGE.with_name('feature-summary.json'))
    if (dino_stamp['inputs']['dataset'] != data.fingerprint or dino_stamp['sha256'] != sha256(DINO)
            or moge_stamp['dataset'] != data.fingerprint or moge_stamp['features_sha256'] != sha256(MOGE)):
        raise ValueError('DINOv2 or MoGe-2 features differ from the signed original split.')
    with np.load(DINO, allow_pickle=False) as source:
        dino = [unit(source[key].reshape(len(data.objects), VIEWS, -1)) for key in ('crop', 'full', 'parts')]
    outline = foreground_cache(data, UNDER30)
    shape = np.load(MOGE, allow_pickle=False).reshape(len(data.objects), VIEWS, -1)
    # Use dimensionless geometry. A metric scaling error in a monocular estimate cancels in these ratios.
    compact = np.stack((outline[..., 1] - outline[..., 2], outline[..., 3], outline[..., 5],
                        shape[..., 11], shape[..., 16] - shape[..., 15], shape[..., 17] - shape[..., 16],
                        shape[..., 20] - shape[..., 18], shape[..., 22]), axis=-1)
    oof_path = CROSSFIT / 'training-oof.npz'
    with np.load(oof_path, allow_pickle=False) as source:
        if not np.array_equal(source['ids'], data.train):
            raise ValueError('OOF object order differs from the original training split.')
        predicted = source['predicted']
    if predicted.shape != (len(data.train), VIEWS, 4, 2) or not np.isfinite(predicted).all():
        raise ValueError('Unexpected crop OOF predictions.')
    coverage = set()
    for i in range(1, 6):
        folder = CROSSFIT / f'fold-{i}'
        lock = read_json(folder / 'complete.json')
        protocol = lock['configuration']
        held = protocol['held_training_ids']
        if (protocol['dataset'] != data.fingerprint or set(held) & set(protocol['training_ids'])
                or set(held) & coverage or not set(held) <= set(data.train)):
            raise ValueError('OOF source does not isolate held training objects.')
        source_file = folder / 'predictions.npz'
        if lock['predictions_sha256'] != sha256(source_file):
            raise ValueError('Archived fold predictions changed.')
        with np.load(source_file, allow_pickle=False) as record:
            positions = np.searchsorted(data.train, held)
            if not np.array_equal(predicted[positions], record['fold']):
                raise ValueError('Combined OOF data differ from archived held prediction rows.')
        coverage.update(held)
    if coverage != set(data.train):
        raise ValueError('Incomplete training coverage.')
    # The fixed raw outputs are the crop direct volume and factorized energy. No calibration is reused.
    base = np.stack((predicted[:, :, 0, 0], predicted[:, :, 1, 1]), -1)
    return dino, compact, base


def density_distribution(data, representations, shape, fit, query):
    n = len(query) * VIEWS
    cross = np.zeros((n, len(fit)), dtype=np.float32)
    kernel = np.zeros((len(fit), len(fit)), dtype=np.float32)
    projected = cross.copy()
    for features, amount in zip(representations, (.55, .20, .25), strict=True):
        center = features[fit].mean((0, 1))
        support = unit(features[fit].mean(1) - center)
        held = unit(features[query].reshape(n, -1) - center)
        sim, gram = held @ support.T, support @ support.T
        projected += amount * sim
        cross += amount * (sim + np.exp(3 * (sim - 1.)))
        kernel += amount * (gram + np.exp(3 * (gram - 1.)))
    known = data.classes[fit]
    counts = np.bincount(known, minlength=len(data.labels))
    kernel.flat[::len(kernel) + 1] += .14
    score = cross @ np.linalg.solve(kernel, np.eye(len(data.labels), dtype=np.float32)[known])
    score[:, counts == 0] = -10.
    posterior = softmax(12 * score)
    scale = shape[fit].std((0, 1)).clip(.025)
    s = shape[query].reshape(n, -1) / scale
    baseline_shape = np.median(shape[fit], axis=1) / scale
    distance = np.abs(s[:, None] - baseline_shape[None]).clip(0, 4).mean(-1)
    logdensity = np.log(data.targets[fit, 1].clip(.01) / data.targets[fit, 0].clip(.01))
    order = logdensity.argsort()
    centers = logdensity[order]
    pooled = np.log((posterior[:, known] / counts[known]).clip(1.e-12))
    results = {}
    for recipe, (class_weight, geometry_weight) in PRIORS.items():
        logweight = 12 * projected + class_weight * pooled - geometry_weight * distance
        weights = softmax(logweight[:, order])
        cdf = weights.cumsum(1)
        indices = np.stack([(cdf < quantile).sum(1).clip(0, len(fit) - 1) for quantile in QUANTILES], -1)
        results[recipe] = centers[indices].reshape(len(query), VIEWS, -1)
    return results


def correct(base, density, interval, strength):
    low, high = INTERVALS[interval]
    log_ratio = np.log(base[..., 1].clip(.01) / base[..., 0].clip(.01))
    # Keep the existing value when its implied density is plausible. Cap corrections to a twofold ratio.
    boundary = np.clip(log_ratio, density[..., low], density[..., high])
    ratio = np.exp(strength * np.clip(boundary - log_ratio, -np.log(2), np.log(2)))
    return np.stack((base[..., 0], base[..., 1] * ratio), -1)


def run(output):
    data = Development.load(PREPARED)
    dino, shape, base = inputs(data)
    output.mkdir(parents=True, exist_ok=True)
    distributions = {key: np.full((len(data.train), VIEWS, len(QUANTILES)), np.nan) for key in PRIORS}
    for i, (fit, held) in enumerate(data.folds(SEED), 1):
        choices = density_distribution(data, dino, shape, fit, held)
        where = np.searchsorted(data.train, held)
        for key, prediction in choices.items():
            distributions[key][where] = prediction
        print(f'Seed 7: assembled density distributions for training fold {i}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in distributions.values()):
        raise ValueError('One density fold is missing.')
    baseline = metrics(data, base, data.train)
    scan = []
    for recipe, density in distributions.items():
        for interval in INTERVALS:
            for strength in (.125, .25, .5, .75, 1.):
                scores = metrics(data, correct(base, density, interval, strength), data.train)
                scan.append({'recipe': recipe, 'interval': interval, 'strength': strength, 'oof': scores})
    selected = min(scan, key=lambda x: x['oof']['selection_score'])
    adopt = selected['oof']['selection_score'] < baseline['selection_score']
    atomic_json(output / 'training-lock.json', {
        'seed': SEED, 'dataset': data.fingerprint, 'training_objects': len(data.train),
        'training_folds': 5, 'dev_used_for_selection': False, 'test_evaluations': 0,
        'source_sha256': sha256(Path(__file__)), 'inputs_sha256': {str(p): sha256(p) for p in (DINO, MOGE, CROSSFIT / 'training-oof.npz')},
        'baseline_oof': baseline, 'best_nonzero_policy': selected, 'apply_to_final_candidate': bool(adopt), 'settings': scan,
    })
    print(f'Locked training-only policy {selected["recipe"]}/{selected["interval"]}/{selected["strength"]}; '
          f'OOF estimate {baseline["selection_score"]:.3%} -> {selected["oof"]["selection_score"]:.3%}.', flush=True)
    dev_density = density_distribution(data, dino, shape, data.train, data.val)[selected['recipe']]
    np.savez(output / 'density-distributions.npz', ids=data.val, quantiles=QUANTILES, log_density=dev_density)
    incumbent = open_ledger(INCUMBENT, data)
    changed = correct(incumbent, dev_density, selected['interval'], selected['strength'])
    variants = {'incumbent': incumbent, 'locked_policy': changed if adopt else incumbent,
                'best_nonzero_policy_diagnostic': changed}
    scores = {}
    for key, estimate in variants.items():
        path = output / f'{key}.csv'
        save_predictions(path, data, estimate, data.val)
        scores[key] = {'metrics': metrics(data, estimate, data.val), 'ledger_sha256': sha256(path),
                       'paired_vs_incumbent': paired(data, incumbent, estimate)}
        values = scores[key]['metrics']
        print(f'{key}: {values["selection_score"]:.6%}, {values["volume_mae_ml"]:.3f} mL, '
              f'{values["energy_mae_kcal"]:.3f} kcal.', flush=True)
    atomic_json(output / 'results.json', {'seed': SEED, 'test_evaluations': 0, 'inference_images': 1,
                'reference_sha256': sha256(INCUMBENT), 'lock_sha256': sha256(output / 'training-lock.json'),
                'training_oof_policy': selected, 'training_selected_nonzero_policy': bool(adopt), 'scores': scores,
                'development_images_changed_by_nonzero_policy': int(np.count_nonzero(changed[..., 1] != incumbent[..., 1]))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
