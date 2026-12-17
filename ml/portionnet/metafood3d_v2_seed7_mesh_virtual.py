"""Extend training support with paired mesh-scale changes in original RGB feature space."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_moge3_mesh_pairs as mesh
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from . import metafood3d_v2_seed7_moge3_spatial as previous
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge_features import FEATURE_NAMES
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-mesh-virtual-v1'
REFERENCE = previous.OUTPUT / 'oof-locked-transfer.csv'
VIRTUAL_WEIGHT = .4
ARMS = ('original-only', 'matched-weight', 'virtual-scale')


def load(data, path):
    spec_path, pack = path / 'protocol.json', path / 'features.npz'
    spec, summary = read_json(spec_path), read_json(path / 'summary.json')
    if (spec != {key: summary[key] for key in spec} or spec['dataset'] != data.fingerprint
            or summary['archive_sha256'] != sha256(pack) or summary['protocol_sha256'] != sha256(spec_path)
            or spec['seed'] != common.SEED or spec['test_evaluations'] != 0 or spec['development_evaluations'] != 0
            or not spec['training_only'] or spec['refine_steps'] != 0 or spec['num_tokens'] != 1225
            or spec['model_sha256'] != comparison.WEIGHT_SHA256 or spec['features'] != list(FEATURE_NAMES)
            or spec['source_sha256'] != sha256(Path(mesh.__file__))):
        raise ValueError('Paired mesh cache does not match the reviewed train-only original release.')
    source, reviewed = mesh.STUDY / 'render-manifest.json', mesh.STUDY / 'mesh-review.json'
    manifest, review = read_json(source), read_json(reviewed)
    if (sha256(source) != spec['render_manifest_sha256'] or sha256(reviewed) != spec['review_sha256']
            or review['render_manifest_sha256'] != spec['render_manifest_sha256']
            or manifest['dataset_fingerprint'] != data.fingerprint):
        raise ValueError('Mesh render revision or review differs.')
    members = {data.objects[i]['object_id']: int(i) for i in data.train}
    expected = [row for row in manifest['accepted'] if row['object_id'] not in review['exclusions']]
    with np.load(pack, allow_pickle=False) as cache:
        ids, scale, angles, values = (cache[k] for k in ('object_ids', 'scales', 'angles', 'features'))
    if (not np.array_equal(ids, spec['source_identities'])
            or not np.array_equal(ids, [members[row['object_id']] for row in expected])
            or spec['source_render_sha256'] != [row['render_sha256'] for row in expected]
            or len(ids) != 138 or len(ids) != len(np.unique(ids)) or not np.isin(ids, data.train).all()
            or not np.array_equal(scale, np.asarray(manifest['linear_scales'], dtype=scale.dtype))
            or not np.array_equal(angles, np.asarray(manifest['angles'], dtype=angles.dtype))
            or values.shape != (138, 3, 8, len(FEATURE_NAMES)) or not np.isfinite(values).all()
            or (scale == 1.).sum() != 1 or np.any(scale <= 0.)):
        raise ValueError('Expected exactly three reviewed render scales with paired angles for each train object.')
    nonunit = scale != 1.
    changes = values[:, nonunit] - values[:, np.flatnonzero(~nonunit)[0], None]
    return ids, scale[nonunit].astype(np.float64), np.median(changes, axis=2), summary


def geometry_kernel(a, b):
    dot = a @ b.T / a.shape[1]
    dist = (np.square(a).mean(1, keepdims=True) + np.square(b).mean(1) - 2. * dot).clip(0.)
    return .25 * dot + np.exp(-.65 * dist)


def estimate(image, held, labels, weights):
    k = image.astype(np.float64)
    k.flat[::len(k) + 1] += common.PENALTY / weights
    center = np.average(labels, axis=0, weights=weights)
    coefficient = np.linalg.solve(k, labels - center)
    return np.expm1((held @ coefficient + center).clip(0., 9.3))


def predict(data, rgb, outline, geometry, mesh_ids, scales, change, fit, query, y):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Only original training identities can be fitted in a disjoint fold.')
    actual, held = common.visual_kernel(rgb, fit, query)
    shape, shape_held = common.physical_kernel(outline, fit, query)
    base, base_held = actual + .4 * shape, held + .4 * shape_held
    values = geometry[fit]
    percentiles = np.quantile(values.reshape(-1, values.shape[-1]), (.05, .50, .95), axis=0).astype(np.float32)
    spread = ((percentiles[2] - percentiles[0]) / 3.2897).clip(.025)

    def standardize(q):
        return ((q - percentiles[1]) / spread).clip(-5., 5.)

    raw_median = np.median(values, axis=1)
    original = np.median(standardize(values), axis=1)
    query_geometry = standardize(geometry[query]).reshape(len(query) * VIEWS, -1)
    present = np.isin(mesh_ids, fit)
    eligible = mesh_ids[present]
    if np.intersect1d(eligible, query).size:
        raise ValueError('Held objects or any of their variants leaked into mesh expansion.')
    template = np.searchsorted(fit, eligible).repeat(len(scales))
    modified = raw_median[template] + change[present].reshape(len(template), -1)
    modified[:, :2] = modified[:, :2].clip(0., 1.)
    modified[:, 2:4] = modified[:, 2:4].clip(.001)
    expanded = np.r_[np.arange(len(fit)), template]
    repeated = y[fit][expanded]
    true_scaled = y[fit][template] * np.tile(scales ** 3, len(eligible))[:, None]
    expanded_weight = np.r_[np.ones(len(fit)), np.full(len(template), VIRTUAL_WEIGHT)]
    arms = {'original-only': (np.arange(len(fit)), original, y[fit], np.ones(len(fit))),
            'matched-weight': (expanded, original[expanded], repeated, expanded_weight),
            'virtual-scale': (expanded, np.concatenate((original, standardize(modified))),
                              np.concatenate((y[fit], true_scaled)), expanded_weight)}
    out = {}
    for name, (own, support, target, weight) in arms.items():
        gram = base[np.ix_(own, own)] + common.GEO_WEIGHT * geometry_kernel(support, support)
        cross = base_held[:, own] + common.GEO_WEIGHT * geometry_kernel(query_geometry, support)
        out[name] = estimate(gram, cross, np.log1p(target), weight).reshape(len(query), VIEWS, 2)
    return out, {'fit_ids': fit.tolist(), 'query_ids': query.tolist(), 'eligible_owners': eligible.tolist(),
                 'virtual_rows': len(template), 'matched_weight_rows': len(template)}


def run(args):
    data = Development.load(common.PREPARED)
    ids, scales, changes, stamp = load(data, args.mesh)
    rgb, outline, dino_sha = common.rgb_inputs(data)
    geometry, dense = common.checked_moge(comparison.DENSE, data, comparison.WEIGHT_SHA256)
    if dense['tokens'] != stamp['num_tokens']:
        raise ValueError('The actual RGB and its paired mesh descriptor resolution differ.')
    signed = read_json(previous.OUTPUT / 'results.json')
    if (signed['seed'] != common.SEED or signed['dataset'] != data.fingerprint or signed['test_evaluations'] != 0
            or signed['candidates']['oof-locked-transfer']['ledger_sha256'] != sha256(REFERENCE)
            or signed['training_lock_sha256'] != sha256(previous.OUTPUT / 'training-lock.json')):
        raise ValueError('The verified 27.068814% anchor changed.')
    targets = np.zeros((len(data.objects), 2), dtype=np.float64)
    targets[data.train] = data.targets[data.train]
    shape = (len(data.train), VIEWS, 2)
    oof = {key: np.full(shape, np.nan) for key in ARMS}
    fold_info = []
    for fit, query in data.folds(common.SEED):
        outputs, detail = predict(data, rgb, outline, geometry, ids, scales, changes, fit, query, targets)
        for name, value in outputs.items():
            oof[name][np.searchsorted(data.train, query)] = value
        fold_info.append(detail)
        print(f'Paired virtual scale fold {len(fold_info)}/5 complete.', flush=True)
    if any(not np.isfinite(v).all() for v in oof.values()):
        raise ValueError('An original training object has no held-OOF prediction.')
    control, scaled = oof['matched-weight'], oof['virtual-scale']
    errors = np.stack([np.abs(common.transfer(control, control, scaled, s) - targets[data.train, None]).mean((0, 1))
                       for s in common.STRENGTHS])
    strengths = common.STRENGTHS[errors.argmin(0)]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'training-oof.npz', ids=data.train, **oof)
    lock = {'seed': common.SEED, 'dataset': data.fingerprint, 'test_evaluations': 0, 'images_per_prediction': 1,
            'source_sha256': sha256(Path(__file__)), 'folds': fold_info, 'mesh_cache': stamp,
            'real_rgb_moge': dense, 'dino_sha256': dino_sha, 'outline_sha256': sha256(common.FOREGROUND),
            'reference_sha256': sha256(REFERENCE), 'virtual_scales': scales.tolist(), 'virtual_example_weight': VIRTUAL_WEIGHT,
            'training_examples': 'paired same-angle 23-D descriptor changes, median over eight; V and E multiplied by s^3',
            'training_oof_sha256': sha256(out / 'training-oof.npz'),
            'oof_scores': {key: metrics(data, v, data.train) for key, v in oof.items()},
            'strength_grid': common.STRENGTHS.tolist(), 'oof_mae_by_strength': errors.tolist(),
            'oof_selected_strength': strengths.tolist()}
    atomic_json(out / 'training-lock.json', lock)

    dev, full = predict(data, rgb, outline, geometry, ids, scales, changes, data.train, data.val, targets)
    anchor = open_ledger(REFERENCE, data)
    transfer = common.transfer(anchor, dev['matched-weight'], dev['virtual-scale'], strengths) if np.any(strengths) else anchor
    outcomes = {'incumbent': anchor, **dev, 'locked-virtual-transfer': transfer}
    scores = {}
    for name, value in outcomes.items():
        path = out / f'{name}.csv'
        save_predictions(path, data, value, data.val)
        scores[name] = {'score': metrics(data, value, data.val), 'ledger_sha256': sha256(path)}
        print(f'{name}: {scores[name]["score"]["selection_score"]:.6%}', flush=True)
    atomic_json(out / 'results.json', {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'training_lock_sha256': sha256(out / 'training-lock.json'), 'training_expansion': full,
                'candidates': scores, 'paired_vs_matched_weight': paired(data, dev['matched-weight'], dev['virtual-scale']),
                'paired_transfer_vs_reference': paired(data, anchor, transfer)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh', type=Path, default=mesh.OUTPUT)
    p.add_argument('--output', type=Path, default=OUTPUT)
    run(p.parse_args())
