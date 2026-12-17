"""Compare genuine larger mesh support with a paired volume-only intervention."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from . import metafood3d_v2_moge3_mesh_pairs as mesh
from . import metafood3d_v2_moge3_mesh_wide as wide
from . import metafood3d_v2_seed7_mesh_range as range_fit
from . import metafood3d_v2_seed7_mesh_virtual as previous
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-mesh-wide-volume-v1'
MATCHED, WIDER = 'matched-actual-size', 'wider-actual-size'
STRENGTHS = np.array([0., .0625, .125, .25, .5])
SAMPLE_WEIGHT = previous.VIRTUAL_WEIGHT
MIN_FOLD_WINS = 3


def experiment_plan(data):
    return {'dataset': data.fingerprint, 'seed': 7, 'case': 'actual upper-size render, volume-only transfer',
            'images_per_prediction': 1, 'test_evaluations': 0,
            'anchor_sha256': sha256(range_fit.REFERENCE), 'scorer_sha256': sha256(Path(__file__)),
            'extractor_sha256': sha256(Path(wide.__file__)), 'renderer_sha256': sha256(Path(wide.renders.__file__)),
            'measured_linear_scales': [.82, 1.18], 'wider_linear_scales': [.82, wide.renders.SCALE],
            'paired_comparison': 'both arms use the same accepted training-only owners and constant cubic label scaling',
            'synthetic_sample_weight': SAMPLE_WEIGHT, 'volume_delta_grid': STRENGTHS.tolist(), 'energy_delta': 0.,
            'selection': 'minimize training-volume MAE, outer groups excluded from inner fits and selections',
            'activation': f'require lower pooled nested volume MAE and strict improvement in at least {MIN_FOLD_WINS} outer folds',
            'development_fit': False}


def source_data(data, feature_dir):
    ids, scales, differences, prior = previous.load(data, mesh.OUTPUT)
    items, render, provenance = wide.checked_renders(data)
    summary, protocol, pack = (feature_dir / name for name in ('summary.json', 'protocol.json', 'features.npz'))
    spec = wide.feature_protocol(data, items, provenance)
    signed = read_json(summary)
    if (read_json(protocol) != spec or {key: signed[key] for key in spec} != spec
            or signed['archive_sha256'] != sha256(pack) or signed['protocol_sha256'] != sha256(protocol)):
        raise ValueError('Larger-scale feature cache does not match the signed render inputs.')
    with np.load(pack, allow_pickle=False) as file, np.load(mesh.OUTPUT / 'features.npz', allow_pickle=False) as old:
        selected, angles, features = (file[k] for k in ('object_ids', 'angles', 'features'))
        if (not np.array_equal(selected, spec['source_indices']) or not np.array_equal(angles, render['angles'])
                or features.shape != (len(items), len(angles), len(wide.FEATURE_NAMES))
                or signed['shape'] != list(features.shape) or not np.isfinite(features).all()):
            raise ValueError('Unexpected identities, angles or values in the true 1.32x descriptor cache.')
        selected_index = {int(ident): row for row, ident in enumerate(ids)}
        rows = [selected_index[int(ident)] for ident in selected]
        old_unit = old['features'][rows, 1]
    if len(selected) < 2 or not np.array_equal(selected, ids[rows]) or not np.allclose(scales, [.82, 1.18]):
        raise ValueError('The reused smaller and baseline render cache differs from the frozen 0.82x/1.00x pairing.')
    matched = differences[rows]
    modified = matched.copy()
    modified[:, 1] = np.median(features - old_unit, axis=1)
    return ids, selected, {MATCHED: (scales, differences), WIDER: (np.array([scales[0], wide.renders.SCALE]), modified)}, matched, prior, signed


def estimate(data, rgb, outline, geometry, ids, subset, support, matched, targets, fit, query, old_strength):
    recipe = (MATCHED, SAMPLE_WEIGHT)
    original, full = range_fit.fit_options(data, rgb, outline, geometry, ids, support, fit, query, targets, (recipe,))
    paired_support = {MATCHED: (support[MATCHED][0], matched), WIDER: support[WIDER]}
    results, detail = range_fit.fit_options(data, rgb, outline, geometry, subset, paired_support, fit, query, targets,
                                           (recipe, (WIDER, SAMPLE_WEIGHT)))
    control, measured = results[recipe]
    second_control, larger = results[WIDER, SAMPLE_WEIGHT]
    if not np.array_equal(control, second_control):
        raise ValueError('Larger and measured-scale arms do not share the exact same control set.')
    base, prior = original[recipe]
    old = range_fit.shift((base, prior))[..., 0] * old_strength
    anchor = np.log1p(base[..., 0]) + old
    change = (range_fit.shift((control, larger)) - range_fit.shift((control, measured)))[..., 0]
    return np.stack((anchor, change), axis=-1), {'all_original': full, 'scale_matched': detail}


def forecasts(pair, strength):
    return np.expm1(np.maximum(0., pair[..., 0] + pair[..., 1] * strength))


def choose(pair, target):
    errors = [float(np.abs(forecasts(pair, v) - target).mean()) for v in STRENGTHS]
    return float(STRENGTHS[np.argmin(errors)]), errors


def inner_table(folds, predict):
    # When calibrating for outer fold i, predict fold j with both i and j removed.
    pairs, audit = {}, []
    for i, j in combinations(range(len(folds)), 2):
        fit = np.intersect1d(folds[i][0], folds[j][0])
        first, second = folds[i][1], folds[j][1]
        raw, detail = predict(fit, np.r_[first, second])
        pairs[i, j] = raw[len(first):]
        pairs[j, i] = raw[:len(first)]
        audit.append({'held_folds': [i + 1, j + 1], **detail})
    return pairs, audit


def run(args):
    data = Development.load(common.PREPARED)
    plan_path = wide.renders.OUTPUT / 'volume-experiment-plan.json'
    plan = experiment_plan(data)
    if args.register:
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError('The preflight plan is already locked to a different protocol.')
        atomic_json(plan_path, plan)
        return
    if read_json(plan_path) != plan:
        raise ValueError('The volume-only transfer no longer matches its preflight plan.')
    ids, eligible, support, matched, previous_features, actual_features = source_data(data, args.features)
    rgb, shape, dino_sha = common.rgb_inputs(data)
    geometry, real = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    if real['tokens'] != previous_features['num_tokens'] or real['tokens'] != actual_features['num_tokens']:
        raise ValueError('Real RGB, measured scale and larger scale feature descriptors must use the same model resolution.')
    previous_path = previous.OUTPUT / 'training-lock.json'
    reference = range_fit.REFERENCE
    previous_lock = read_json(previous_path)
    prior_result = read_json(previous.OUTPUT / 'results.json')
    if (previous_lock['dataset'] != data.fingerprint or previous_lock['seed'] != 7
            or prior_result['training_lock_sha256'] != sha256(previous_path)
            or prior_result['candidates']['locked-virtual-transfer']['ledger_sha256'] != sha256(reference)
            or prior_result['test_evaluations'] != 0 or previous_lock['mesh_cache'] != previous_features):
        raise ValueError('The original 26.950943% baseline and its model differ from the frozen run.')
    old_strength = previous_lock['oof_selected_strength'][0]
    train_target = np.zeros_like(data.targets, dtype=np.float64)
    train_target[data.train] = data.targets[data.train]

    def predict(fit, query):
        return estimate(data, rgb, shape, geometry, ids, eligible, support, matched, train_target, fit, query, old_strength)

    folds = data.folds(7)
    inner, audit = inner_table(folds, predict)
    outer, choices, saved_pairs = [], [], {}
    for i, (fit, query) in enumerate(folds):
        ext, detail = predict(fit, query)
        fit_inner, truth = zip(*((inner[i, j], train_target[folds[j][1], None, 0]) for j in range(len(folds)) if j != i), strict=True)
        strength, errors = choose(np.concatenate(fit_inner), np.concatenate(truth))
        truth = train_target[query, None, 0]
        old_error, new_error = [np.abs(forecasts(ext, v) - truth).mean(1) for v in (0., strength)]
        choices.append({'outer_fold': i + 1, 'selected_volume_strength': strength,
                        'inner_volume_mae_ml_by_strength': errors, 'held_volume_mae_ml': float(new_error.mean()),
                        'baseline_held_volume_mae_ml': float(old_error.mean()), **detail})
        outer.append((ext, truth, old_error, new_error))
        saved_pairs[f'held_objects_fold_{i + 1}'] = query
        saved_pairs[f'held_anchor_log_and_delta_fold_{i + 1}'] = ext
        print(f'Nested volume-only calibration fold {i + 1}/5 complete.', flush=True)
    primary_strength, errors = choose(np.concatenate([row[0] for row in outer]), np.concatenate([row[1] for row in outer]))
    nested_before = float(np.concatenate([row[2] for row in outer]).mean())
    nested_after = float(np.concatenate([row[3] for row in outer]).mean())
    improved_folds = sum(f['held_volume_mae_ml'] < f['baseline_held_volume_mae_ml'] for f in choices)
    strength = primary_strength if improved_folds >= MIN_FOLD_WINS and nested_after < nested_before else 0.
    frozen = previous.OUTPUT / 'training-oof.npz'
    if sha256(frozen) != previous_lock['training_oof_sha256']:
        raise ValueError('The incumbent training-OOF cache changed.')
    with np.load(frozen, allow_pickle=False) as archive:
        cached = archive['matched-weight'], archive['virtual-scale']
        anchors = np.log1p(cached[0][..., 0]) + range_fit.shift(cached)[..., 0] * old_strength
        if not np.array_equal(archive['ids'], data.train) or any(not np.allclose(ext[..., 0], anchors[np.searchsorted(data.train, q)])
                                                               for (ext, *_), (_, q) in zip(outer, folds, strict=True)):
            raise ValueError('Nested volume arm does not replay the incumbent training proxy.')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    oof = out / 'training-oof.npz'
    np.savez_compressed(oof, **saved_pairs)
    lock_path = out / 'training-lock.json'
    atomic_json(lock_path, {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
                            'source_sha256': sha256(Path(__file__)), 'range_code_sha256': sha256(Path(range_fit.__file__)),
                            'previous_mesh_features': previous_features, 'larger_mesh_features': actual_features,
                            'anchor_sha256': sha256(reference), 'real_rgb_moge': real, 'dino_sha256': dino_sha,
                            'compatible_train_sources': eligible.tolist(), 'synthetic_sample_weight': SAMPLE_WEIGHT,
                            'matched_scales': support[MATCHED][0].tolist(), 'larger_scales': support[WIDER][0].tolist(),
                            'amplitude_grid': STRENGTHS.tolist(), 'preflight_plan_sha256': sha256(plan_path),
                            'nested_outer_folds': choices, 'nested_inner_folds': audit,
                            'training_oof_sha256': sha256(oof), 'all_oof_choice': primary_strength, 'volume_mae_ml_by_strength': errors,
                            'nested_baseline_volume_mae_ml': nested_before, 'nested_selected_volume_mae_ml': nested_after,
                            'nested_folds_improved': improved_folds, 'min_required_folds_improved': MIN_FOLD_WINS,
                            'locked_volume_strength': strength, 'locked_energy_strength': 0.})
    anchor = open_ledger(reference, data)
    change, held = predict(data.train, data.val)
    candidate = anchor.copy()
    candidate[..., 0] = np.expm1(np.maximum(0., np.log1p(anchor[..., 0]) + change[..., 1] * strength)) if strength else anchor[..., 0]
    scores = {}
    for name, array in (('incumbent', anchor), ('locked-larger-volume', candidate)):
        path = out / f'{name}.csv'
        save_predictions(path, data, array, data.val)
        scores[name] = {'score': metrics(data, array, data.val), 'ledger_sha256': sha256(path)}
        print(f'{name}: {scores[name]["score"]["selection_score"]:.6%}', flush=True)
    np.save(out / 'development-volume-delta.npy', change[..., 1], allow_pickle=False)
    atomic_json(out / 'results.json', {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
                'training_lock_sha256': sha256(lock_path), 'development_volume_delta_sha256': sha256(out / 'development-volume-delta.npy'),
                'full_fit': held, 'candidates': scores, 'paired_vs_incumbent': paired(data, anchor, candidate)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', type=Path, default=wide.OUTPUT)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--register', action='store_true', help='Lock the protocol in the render study before feature extraction.')
    run(p.parse_args())
