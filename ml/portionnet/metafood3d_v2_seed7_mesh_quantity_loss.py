"""Compare physical-scale target transforms on the same original and mesh inputs."""

from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_mesh_virtual as virtual
from . import metafood3d_v2_seed7_moge3_dense_compare as geometry_source
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-mesh-quantity-loss-v1'
REFERENCE = virtual.OUTPUT / 'locked-virtual-transfer.csv'
POWERS = (0., 1. / 3., .5, 1.)
STRENGTHS = (0., .125, .25, .5)


def physical_readouts(data, rgb, outline, geometry, mesh_ids, scales, changes, fit, query, targets):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Input models need original training objects and disjoint queries.')
    rgb_fit, rgb_query = common.visual_kernel(rgb, fit, query)
    outline_fit, outline_query = common.physical_kernel(outline, fit, query)
    percentiles = np.quantile(geometry[fit].reshape(-1, geometry.shape[-1]), (.05, .50, .95), axis=0).astype(np.float32)
    spread = ((percentiles[2] - percentiles[0]) / 3.2897).clip(.025)

    def standardize(quantity):
        return ((quantity - percentiles[1]) / spread).clip(-5., 5.)

    included = np.isin(mesh_ids, fit)
    source = np.searchsorted(fit, mesh_ids[included]).repeat(len(scales))
    expanded = np.r_[np.arange(len(fit)), source]
    original = np.median(geometry[fit], axis=1)
    modified = original[source] + changes[included].reshape(len(source), -1)
    modified[:, :2] = modified[:, :2].clip(0., 1.)
    modified[:, 2:4] = modified[:, 2:4].clip(.001)
    support = np.concatenate((np.median(standardize(geometry[fit]), axis=1), standardize(modified)))
    predicted_geometry = standardize(geometry[query]).reshape(len(query) * VIEWS, -1)
    gram = (rgb_fit + .4 * outline_fit)[np.ix_(expanded, expanded)]
    gram += common.GEO_WEIGHT * virtual.geometry_kernel(support, support)
    cross = (rgb_query + .4 * outline_query)[:, expanded]
    cross += common.GEO_WEIGHT * virtual.geometry_kernel(predicted_geometry, support)
    weights = np.r_[np.ones(len(fit)), np.full(len(source), virtual.VIRTUAL_WEIGHT)]
    amounts = np.concatenate((targets[fit], targets[fit][source] * np.tile(scales ** 3, included.sum())[:, None]))
    transformed = np.concatenate([np.log1p(amounts) if power == 0. else (amounts + 1.) ** power for power in POWERS], axis=1)
    center = np.average(transformed, axis=0, weights=weights)
    kernel = gram.astype(np.float64)
    kernel.flat[::len(kernel) + 1] += common.PENALTY / weights
    head_values = cross @ np.linalg.solve(kernel, transformed - center) + center
    heads = np.split(head_values, len(POWERS), axis=1)
    ceilings = np.expm1(9.3) + 1.
    return np.stack([
        (np.expm1(head.clip(0., 9.3)) if power == 0. else head.clip(1., ceilings ** power) ** (1. / power) - 1.)
        .reshape(len(query), VIEWS, 2)
        for head, power in zip(heads, POWERS, strict=True)
    ])


def lock_weights(data, oof):
    baseline = oof[0]
    targets = data.targets[data.train, None]
    fold_rows = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    baseline_absolute = np.abs(baseline - targets)
    evidence = [[], []]
    choices = []
    for endpoint, evidence_for_endpoint in enumerate(evidence):
        for model, power in enumerate(POWERS):
            for strength in (STRENGTHS if model else (0.,)):
                forecast = baseline[..., endpoint] + strength * (oof[model, ..., endpoint] - baseline[..., endpoint])
                difference = np.abs(forecast - targets[..., endpoint]) - baseline_absolute[..., endpoint]
                by_fold = [float(difference[group].mean()) for group in fold_rows]
                objective = float(difference.mean() + .25 * np.std(by_fold))
                evidence_for_endpoint.append({'power_index': model, 'power': power, 'strength': strength,
                                              'fold_mae_change': by_fold, 'oof_mae_change': float(difference.mean()),
                                              'objective': objective, 'eligible': strength == 0. or sum(x < 0. for x in by_fold) >= 4})
        choices.append(min((row for row in evidence_for_endpoint if row['eligible']), key=lambda row: row['objective']))
    return choices, evidence


def run():
    data = Development.load(common.PREPARED)
    rgb, outline, dino_sha = common.rgb_inputs(data)
    geometry, geometry_spec = common.checked_moge(geometry_source.DENSE, data, geometry_source.WEIGHT_SHA256)
    mesh_ids, scales, changes, mesh_spec = virtual.load(data, virtual.mesh.OUTPUT)
    input_lock = virtual.OUTPUT / 'training-lock.json'
    input_oof = virtual.OUTPUT / 'training-oof.npz'
    signed = read_json(virtual.OUTPUT / 'results.json')
    old = read_json(input_lock)
    if (signed['training_lock_sha256'] != sha256(input_lock) or old['training_oof_sha256'] != sha256(input_oof)
            or signed['candidates']['locked-virtual-transfer']['ledger_sha256'] != sha256(REFERENCE)
            or geometry_spec['tokens'] != mesh_spec['num_tokens']):
        raise ValueError('The signed mesh controls do not match this experiment.')
    targets = np.zeros_like(data.targets, dtype=np.float64)
    targets[data.train] = data.targets[data.train]
    oof = np.full((len(POWERS), len(data.train), VIEWS, 2), np.nan)
    inputs = (data, rgb, outline, geometry, mesh_ids, scales, changes)
    for fold, (fit, held) in enumerate(data.folds(common.SEED), 1):
        oof[:, np.searchsorted(data.train, held)] = physical_readouts(*inputs, fit, held, targets)
        print(f'Quantity-transform fold {fold}/5.', flush=True)
    with np.load(input_oof, allow_pickle=False) as store:
        if not np.array_equal(store['ids'], data.train) or not np.allclose(oof[0], store['virtual-scale'], rtol=0., atol=1.e-8):
            raise ValueError('The original log1p readout did not reproduce the independently saved mesh predictions.')
    if not np.isfinite(oof).all():
        raise ValueError('An original training object is missing a held prediction.')
    selected, comparisons = lock_weights(data, oof)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(OUTPUT / 'training-oof.npz', ids=data.train, amount=oof)
    lock = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'reference_sha256': sha256(REFERENCE),
            'matched_training_lock_sha256': sha256(input_lock), 'matched_training_oof_sha256': sha256(input_oof),
            'dino_sha256': dino_sha, 'mesh_geometry_sha256': mesh_spec['archive_sha256'],
            'real_geometry_sha256': geometry_spec['features_sha256'], 'powers': list(POWERS), 'selected': selected,
            'training_oof_sha256': sha256(OUTPUT / 'training-oof.npz'), 'comparisons': comparisons}
    atomic_json(OUTPUT / 'training-lock.json', lock)
    anchor = open_ledger(REFERENCE, data)
    readouts = physical_readouts(*inputs, data.train, data.val, targets)
    choices = anchor.copy()
    for channel, recipe in enumerate(selected):
        strength = recipe['strength']
        change = readouts[recipe['power_index'], ..., channel] - readouts[0, ..., channel]
        if strength:
            choices[..., channel] = np.maximum(0., anchor[..., channel] + strength * change)
    path = OUTPUT / 'locked-quantity-transform.csv'
    save_predictions(path, data, choices, data.val)
    replay = open_ledger(path, data)
    if not np.allclose(replay, choices, rtol=0., atol=1.e-8):
        raise ValueError('Quantity target transform forecast does not replay by original RGB ID.')
    score = metrics(data, replay, data.val)
    row = {'metrics': score, 'ledger_sha256': sha256(path), 'paired_vs_reference': paired(data, anchor, replay)}
    atomic_json(OUTPUT / 'results.json', {**{key: lock[key] for key in ('dataset', 'seed', 'images_per_prediction', 'test_evaluations')},
                'training_lock_sha256': sha256(OUTPUT / 'training-lock.json'), 'replayed_single_rgb_rows': int(replay.shape[0] * replay.shape[1]),
                'candidates': {'locked-quantity-transform': row}})
    print(f'Matched mesh quantity transforms: {score["selection_score"]:.6%}, {selected}', flush=True)


if __name__ == '__main__':
    run()
