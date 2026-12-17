"""Project a single image onto the measured same-object render scale trajectories."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_synthetic_secant as secants
from . import metafood3d_v2_seed7_area_mass as shape_features
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


COMMON = secants.COMMON
OUTPUT = COMMON.ROOT / 'metafood3d-v2-phase4-synthetic-projection-v1'
NEIGHBORS = 10
CHANNELS = (4, 6, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
ARMS = ('geometry-interpolated', 'rgb-geometry-interpolated', 'rgb-geometry-extrapolated', 'positive-scale')
BATCH = 160


def weighted_median(y, weight):
    order = np.argsort(y, axis=-1)
    length = np.take_along_axis(weight, order, axis=-1).cumsum(-1)
    first = (length < .5 * length[..., -1:]).sum(-1)
    return np.take_along_axis(np.take_along_axis(y, order, axis=-1), first[:, None], axis=-1).ravel()


def standardization(x, fit):
    values = x[fit].reshape(-1, x.shape[-1])
    low, center, high = np.quantile(values, [.05, .5, .95], axis=0).astype(np.float32)
    return center, ((high - low) / 3.2897).clip(.04)


def retrieve(data, sources, fit, held, owners):
    similarity = 0.
    for vectors, weight in zip(sources['rgb'], (.5, .25, .25), strict=True):
        center = vectors[fit].mean((0, 1))
        known = COMMON.unit(vectors[owners].mean(1) - center)
        query = COMMON.unit(vectors[held].reshape(len(held) * VIEWS, -1) - center)
        similarity += weight * (query @ known.T)
    labels = data.classes[owners]
    counts = np.bincount(labels, minlength=len(data.labels))
    score = 16. * similarity - .25 * np.log(counts[labels])
    closest = np.argpartition(-score, kth=NEIGHBORS - 1, axis=1)[:, :NEIGHBORS]
    weights = np.take_along_axis(score, closest, axis=1)
    return closest, np.exp(weights - weights.max(1, keepdims=True))


def channel_evidence(delta, movements):
    # For each same-camera ray, measure distance decrease and squared ray length.
    return np.einsum('rkd,rkmd->rkm', delta, movements, optimize=True), np.square(movements).sum(-1)


def infer_log_scale(dot, norm, quantile, maximum):
    frac = (dot / (norm + quantile)).clip(0., maximum)
    distance_drop = 2. * frac * dot - frac ** 2 * norm
    direction = distance_drop.argmax(-1)[..., None]
    relative = frac * np.log(np.asarray([.82, 1.32]))
    return np.take_along_axis(relative, direction, axis=-1)[..., 0]


def forecast(data, sources, shifts, fit, held):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('All measured and scaled views of an object must stay in the original fold.')
    available = np.isin(sources['eligible'], fit)
    owners = sources['eligible'][available]
    if np.intersect1d(owners, held).size:
        raise ValueError('A held object entered the scale library.')
    support, weights = retrieve(data, sources, fit, held, owners)
    geom = sources['geometry']
    relative = shape_features.relative_geometry(geom)
    shape_center, shape_spread = standardization(relative, fit)
    normalized_shape = ((relative - shape_center) / shape_spread).clip(-5., 5.)
    target_shape = normalized_shape[held].reshape(len(held) * VIEWS, -1)
    center, spread = standardization(geom[..., CHANNELS], fit)
    normal = lambda x: ((x - center) / spread).clip(-5., 5.) / np.sqrt(len(CHANNELS))
    raw_geom = geom[..., CHANNELS]
    query_geom = normal(raw_geom[held].reshape(len(held) * VIEWS, -1))
    local_geo = sources['geo_wider'][available][..., CHANNELS]
    rgb_channels = []
    for emb, shift, weight in zip(sources['rgb'], shifts, (.5, .25, .25), strict=True):
        origin = emb[fit].mean((0, 1))
        held_values = COMMON.unit(emb[held].reshape(len(held) * VIEWS, -1) - origin)
        rgb_channels.append((emb, shift[available], origin, held_values, weight))
    result = {arm: [] for arm in (secants.MID, *ARMS)}
    for i in range(0, len(support), BATCH):
        rows = slice(i, i + BATCH)
        chosen = support[rows]
        ids = owners[chosen]
        query = target_shape[rows, None, None]
        angle = np.square(normalized_shape[ids] - query).mean(-1).argmin(-1)
        real_geometry = raw_geom[ids, angle]
        base = normal(real_geometry)
        difference = query_geom[rows, None] - base
        delta_geometry = normal(real_geometry[..., None, :] + local_geo[chosen]) - base[..., None, :]
        geo_dot, geo_norm = channel_evidence(difference, delta_geometry)
        full_dot, full_norm = geo_dot.copy(), geo_norm.copy()
        for original, movement, origin, target, weight in rgb_channels:
            raw = original[ids, angle] - origin
            unit = COMMON.unit(raw)
            d_rgb = COMMON.unit(raw[..., None, :] + movement[chosen]) - unit[..., None, :]
            dot, norm = channel_evidence(target[rows, None] - unit, d_rgb)
            full_dot += 2. * weight * dot
            full_norm += 2. * weight * norm
        lower_bound, upper_bound = .025, .06
        geo = infer_log_scale(geo_dot, geo_norm, lower_bound, 1.)
        combined = infer_log_scale(full_dot, full_norm, upper_bound, 1.)
        extended = infer_log_scale(full_dot, full_norm, upper_bound, 1.6)
        agreement = (weights[rows] * (extended > 0.)).sum(1) >= .65 * weights[rows].sum(1)
        positive = agreement[:, None] * extended.clip(0.)
        truth = data.targets[ids].astype(np.float64)
        options = zip((secants.MID, *ARMS), (np.zeros_like(geo), geo, combined, extended, positive), strict=True)
        for name, relative_scale in options:
            alternative = truth * np.exp(3. * relative_scale[..., None])
            result[name].append(np.column_stack([weighted_median(alt, weights[rows]) for alt in alternative.transpose(2, 0, 1)]))
    return {name: np.concatenate(values).reshape(len(held), VIEWS, 2) for name, values in result.items()}, owners.tolist()


def run(stage, output):
    data = Development.load(COMMON.PREPARED)
    bank, shifts, signed = secants.source_data(data)
    output.mkdir(parents=True, exist_ok=True)
    plan = {**signed, 'source_sha256': sha256(__file__), 'secant_source_sha256': signed['source_sha256'],
            'neighbors': NEIGHBORS, 'geometry_channels': CHANNELS, 'arms': ARMS,
            'pair_observations': 'two rays per real exemplar from same-camera matched scale differences',
            'predicted_quantity': 'training exemplar measured quantity times the exp(3 * fitted log linear scale)',
            'geometry_only_ridge': .025, 'rgb_geometry_ridge': .06, 'max_scale_extrapolation_multiple': 1.6}
    plan = {**plan, 'geometry_channels': list(CHANNELS), 'arms': list(ARMS)}
    protocol, lock, archive = [output / name for name in ('protocol.json', 'training-lock.json', 'training-oof.npz')]
    if not protocol.exists():
        atomic_json(protocol, plan)
    if read_json(protocol) != plan:
        raise ValueError('Frozen source identities or projection protocol changed.')
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        result = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in (secants.MID, *ARMS)}
        folds = []
        for number, (fit, held) in enumerate(data.folds(COMMON.SEED), 1):
            outcomes, parents = forecast(data, bank, shifts, fit, held)
            slot = np.searchsorted(data.train, held)
            for name, values in outcomes.items():
                result[name][slot] = values
            folds.append({'fit': fit.tolist(), 'held': held.tolist(), 'scale_library_specimens': parents})
            print(f'Projection OOF fold {number}/5 completed.', flush=True)
        if not np.isfinite(list(result.values())).all():
            raise ValueError('Incomplete training view predictions.')
        strong, slots, energy, provenance = secants.reference.strong_reference(data)
        choices, trials = secants.transfer_candidates(data, result, strong, slots, energy)
        np.savez_compressed(archive, object_ids=data.train, source_frames=data.view_indices[data.train], **result)
        atomic_json(lock, {'plan_sha256': sha256(protocol), 'training_oof_sha256': sha256(archive), 'reference': provenance,
                           'choices': choices, 'trials': trials, 'folds': folds, 'development_evaluations': 0, 'test_evaluations': 0,
                           'metrics': {name: metrics(data, values, data.train) for name, values in result.items()}})
        print('Training choices:', [(x['arm'], x['strength']) for x in choices], flush=True)
        return

    fit = read_json(lock)
    if fit['plan_sha256'] != sha256(protocol) or fit['training_oof_sha256'] != sha256(archive):
        raise ValueError('Training provenance changed.')
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    result = {'training_lock_sha256': sha256(lock), 'development_evaluations': 0, 'test_evaluations': 0}
    if any(x['strength'] for x in fit['choices']):
        predictions, _ = forecast(data, bank, shifts, data.train, data.val)
        anchor = open_ledger(secants.reference.ANCHOR, data)
        candidate = anchor.copy()
        for index, selection in enumerate(fit['choices']):
            if selection['strength']:
                left, right = (predictions[name][..., index] for name in (secants.MID, selection['arm']))
                candidate[..., index] = COMMON.transfer(anchor[..., index], left, right, selection['strength'])
        ledger = output / 'locked-predictions.csv'
        save_predictions(ledger, data, candidate, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
        result.update({'baseline': metrics(data, anchor, data.val), 'candidate': metrics(data, candidate, data.val),
                       'paired': paired(data, anchor, candidate), 'prediction_ledger_sha256': sha256(ledger), 'development_evaluations': 1})
    atomic_json(result_path, result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
