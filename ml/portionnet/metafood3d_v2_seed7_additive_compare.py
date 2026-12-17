"""Compare true additive RGB geometry to matched sample support and the fixed +/-18% arm."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_additive_data as additive
from . import metafood3d_v2_seed7_paired_rgb_compare as prior
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = prior.common.ROOT / 'metafood3d-v2-seed7-additive-compare-v1'
ANCHOR = prior.OUTPUT / 'locked-rgb-geometry.csv'
ORDINARY, COUNT, COMPOSED = 'ordinary-scale', 'same-weight-parent-support', 'actual-additive'
MODES = (ORDINARY, COUNT, COMPOSED)
STRENGTHS = (0., .0625, .125, .25, .5, .75, 1.)
FOLD_WINS = 4
WEIGHTS = (.5, .25, .25)


def signed_inputs(data):
    earlier_path = prior.OUTPUT / 'training-lock.json'
    earlier = read_json(earlier_path)
    score = read_json(prior.OUTPUT / 'results.json')
    source = prior.OUTPUT / 'training-oof.npz'
    if (score['training_lock_sha256'] != sha256(earlier_path) or earlier['training_oof_sha256'] != sha256(source)
            or score['candidates'][ANCHOR.stem]['ledger_sha256'] != sha256(ANCHOR) or earlier['seed'] != additive.SEED
            or earlier['dataset'] != data.fingerprint or earlier['test_evaluations'] != 0):
        raise ValueError('The verified +-18% RGB and geometry baseline changed.')
    rgb, outline, dino_sha = prior.common.rgb_inputs(data)
    geometry, stamp = prior.common.checked_moge(prior.comparison.DENSE, data, prior.comparison.WEIGHT_SHA256)
    ids, scales, delta_geo, mesh_stamp = prior.virtual.load(data, prior.virtual.mesh.OUTPUT)
    delta_rgb, old_rgb = prior.load_movements(data, prior.extraction.OUTPUT, ids, scales, mesh_stamp, dino_sha)
    directory = additive.OUTPUT
    render, features = (read_json(directory / name) for name in ('render-manifest.json', 'feature-summary.json'))
    file = directory / 'paired-features.npz'
    if (features['dataset'] != data.fingerprint or features['seed'] != additive.SEED or features['test_evaluations'] != 0
            or not features['training_only'] or features['development_inference'] != 0 or features['moge_tokens'] != 1225
            or features['moge_weight_sha256'] != stamp['weight_sha256'] or features['dino']['original_embeddings_sha256'] != dino_sha
            or features['render_manifest_sha256'] != sha256(directory / 'render-manifest.json')
            or render['plan_sha256'] != sha256(directory / 'plan.json') or features['render_archive_sha256'] != render['sha256']
            or features['archive_sha256'] != sha256(file) or features['dino_weight_sha256'] != prior.extraction.original.HF_SHA):
        raise ValueError('The trained additive features are not aligned with the reviewed render and weights.')
    labels = np.zeros_like(data.targets, dtype=np.float64)
    labels[data.train] = data.targets[data.train]
    with np.load(file, allow_pickle=False) as bank:
        owners = bank['parents']
        expected = [r['parents'] for r in render['accepted']]
        if (not np.array_equal(owners, expected) or len(np.unique(owners)) != owners.size
                or not np.isin(owners, data.train).all() or not np.array_equal(bank['angles'], additive.ANGLES)
                or any(not np.array_equal(labels[p].sum(0), r['sum_volume_energy']) for p, r in zip(owners, render['accepted'], strict=True))):
            raise ValueError('The additive rows must retain two distinct original training object identities and sum their measured labels.')
        pair_world = {key: bank[key] for key in ('geometry', 'outline', *prior.GROUPS)}
    if any(v.ndim != 4 or v.shape[:3] != (len(owners), 3, len(additive.ANGLES)) or not np.isfinite(v).all() for v in pair_world.values()):
        raise ValueError('The signed additive geometry or RGB curves have invalid shape.')
    proof = {'anchor_sha256': sha256(ANCHOR), 'ordinary_train_lock_sha256': sha256(earlier_path),
             'ordinary_oof_sha256': sha256(source), 'additive_feature_sha256': sha256(file),
             'additive_features_protocol_sha256': sha256(directory / 'feature-summary.json'),
             'moge3_sha256': stamp['features_sha256'], 'dino_original_sha256': dino_sha,
             'paired_rgb_sha256': old_rgb['summary']['sha256']}
    return {'geo': geometry, 'rgb': dict(zip(prior.GROUPS, rgb, strict=True)), 'outline': outline, 'labels': labels,
            'source_ids': ids, 'scales': scales, 'narrow_delta': {'geometry': delta_geo, **dict(zip(prior.GROUPS, delta_rgb, strict=True))},
            'owners': owners, 'paired_scene': pair_world, 'proof': proof, 'old_scores': score}


def support_features(fitted, addition, weights):
    pair_average = (fitted * weights[:, :, None]).sum(1)
    signed_shift = addition[:, 2] - (addition[:, :2] * weights[:, :, None, None]).sum(1)
    return pair_average, pair_average + np.median(signed_shift, axis=1)


def raw_comparison(data, bank, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Only original training objects can fit a one-image readout.')
    eligible = np.isin(bank['source_ids'], fit)
    virtual_donors = bank['source_ids'][eligible]
    from_scale = np.searchsorted(fit, virtual_donors).repeat(2)
    fitted_pair = np.isin(bank['owners'], fit).all(1)
    paired_owners = bank['owners'][fitted_pair]
    if np.intersect1d(paired_owners, query).size or not np.array_equal(fit[np.searchsorted(fit, paired_owners)], paired_owners):
        raise ValueError('At least one member of an additive pair is held out.')
    parent_indices = np.searchsorted(fit, paired_owners)
    y_parent = bank['labels'][paired_owners]
    coef = (y_parent[..., 0] / y_parent[..., 0].sum(1, keepdims=True)).astype(np.float32)
    labels = bank['labels'][fit]
    scaled_y = labels[from_scale] * np.tile(bank['scales'] ** 3, len(virtual_donors))[:, None]
    common_y = np.concatenate((labels, scaled_y))
    paired_targets = {ORDINARY: common_y, COUNT: np.concatenate((common_y, (y_parent * coef[..., None]).sum(1))),
                      COMPOSED: np.concatenate((common_y, y_parent.sum(1)))}
    fit_kernels, query_kernels = {key: 0. for key in MODES}, {key: 0. for key in MODES}
    for name, channel_weight in zip(prior.GROUPS, WEIGHTS, strict=True):
        channel = bank['rgb'][name]
        original = channel[fit].mean(1)
        center = channel[fit].mean((0, 1))
        moved = original[from_scale] + bank['narrow_delta'][name][eligible].reshape(len(from_scale), -1)
        combined, actual = support_features(original[parent_indices], bank['paired_scene'][name][fitted_pair], coef)
        held = prior.common.unit(channel[query].reshape(len(query) * VIEWS, -1) - center)
        for mode, extra in ((ORDINARY, original[:0]), (COUNT, combined), (COMPOSED, actual)):
            x = prior.common.unit(np.concatenate((original, moved, extra)) - center)
            fit_kernels[mode] += channel_weight * prior.rgb_kernel(x, x)
            query_kernels[mode] += channel_weight * prior.rgb_kernel(held, x)
    for name, values, coefficient in (('outline', bank['outline'], .4), ('geometry', bank['geo'], prior.common.GEO_WEIGHT)):
        raw = values[fit]
        q = np.quantile(raw.reshape(-1, raw.shape[-1]), (.05, .50, .95), axis=0).astype(np.float32)
        spread = ((q[2] - q[0]) / 3.2897).clip(.025)

        def normalize(x):
            return ((x - q[1]) / spread).clip(-5., 5.)

        raw_median = np.median(raw, axis=1)
        original = np.median(normalize(raw), axis=1)
        combined, actual = support_features(raw_median[parent_indices], bank['paired_scene'][name][fitted_pair], coef)
        if name == 'geometry':
            scaled = raw_median[from_scale] + bank['narrow_delta'][name][eligible].reshape(len(from_scale), -1)
            for variant in (scaled, combined, actual):
                variant[:, :2] = variant[:, :2].clip(0., 1.)
                variant[:, 2:4] = variant[:, 2:4].clip(.001)
            moved = normalize(scaled)
        else:
            moved = original[from_scale]
        held = normalize(values[query]).reshape(len(query) * VIEWS, -1)
        for mode, extra in ((ORDINARY, original[:0]), (COUNT, normalize(combined)), (COMPOSED, normalize(actual))):
            x = np.concatenate((original, moved, extra))
            fit_kernels[mode] += coefficient * prior.virtual.geometry_kernel(x, x)
            query_kernels[mode] += coefficient * prior.virtual.geometry_kernel(held, x)
    estimates = {}
    for name, y in paired_targets.items():
        weighting = np.r_[np.ones(len(fit)), np.full(len(y) - len(fit), additive.WEIGHT)]
        estimates[name] = prior.virtual.estimate(fit_kernels[name], query_kernels[name], np.log1p(y), weighting).reshape(len(query), VIEWS, 2)
    return estimates, {'fit': fit.tolist(), 'held': query.tolist(), 'paired_owner_ids': paired_owners.tolist(),
                       'ordinary_interpolation_rows': len(from_scale), 'extra_rows_each_arm': len(paired_owners)}


def locked_strength(data, estimates, strong):
    truth = data.targets[data.train, None].astype(np.float64)
    base = estimates[COUNT]
    by_fold = [np.searchsorted(data.train, held) for _, held in data.folds(additive.SEED)]
    rows = [[], []]
    for strength in STRENGTHS:
        records = {}
        for key, anchor in ((COUNT, base), ('strong-oof', strong)):
            candidate = prior.common.transfer(anchor, base, estimates[COMPOSED], strength)
            delta = (np.abs(candidate - truth) - np.abs(anchor - truth)).mean(1)
            folds = np.stack([delta[f].mean(0) for f in by_fold])
            records[key] = {'mean': delta.mean(0), 'fold_wins': (folds < 0.).sum(0),
                            'penalized': delta.mean(0) + .4 * folds.std(0), 'fold_changes': folds}
        for i, component in enumerate(rows):
            eligible = strength == 0 or all(x['fold_wins'][i] >= FOLD_WINS for x in records.values())
            component.append({'strength': strength, 'eligible': bool(eligible),
                              'max_penalized_change': max(float(x['penalized'][i]) for x in records.values()),
                              'audits': {key: {k: v[:, i].tolist() if k == 'fold_changes' else v[i].item() for k, v in value.items()}
                                         for key, value in records.items()}})
    return [min((a for a in trials if a['eligible']), key=lambda x: x['max_penalized_change']) for trials in rows], rows


def run(args):
    data = Development.load(prior.common.PREPARED)
    bank = signed_inputs(data)
    out = args.output
    plan_path = out / 'score-plan.json'
    plan = {'seed': additive.SEED, 'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)),
            'input_sha256': bank['proof'], 'minimum_improved_folds': FOLD_WINS, 'delta_compared_to': COUNT,
            'base_arm': 'all original objects plus original paired RGB+geometry native 0.82x/1.18x labels',
            'same_weight_arm': 'extra synthetic rows with volume-fraction weighted source features and weighted target average, same .4 weight',
            'additive_arm': 'anchor to same source averages, add measured same-camera scene feature deltas and sum measured target labels',
            'outer_partition': 'all training quantities per original specimen; pair active only if both parent IDs in fit',
            'strengths': list(STRENGTHS), 'test_evaluations': 0, 'images_per_prediction': 1, 'dev_fit': False}
    lock_path = out / 'training-lock.json'
    archive = out / 'training-oof.npz'
    if args.stage == 'train':
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(plan_path, plan)
        oof = {key: np.full((len(data.train), VIEWS, 2), np.nan) for key in MODES}
        audit = []
        for fit, held in data.folds(additive.SEED):
            values, evidence = raw_comparison(data, bank, fit, held)
            indices = np.searchsorted(data.train, held)
            for name, value in values.items():
                oof[name][indices] = value
            audit.append(evidence)
        if not all(np.isfinite(v).all() for v in oof.values()):
            raise ValueError('Missing held training feature forecasts.')
        with np.load(prior.OUTPUT / 'training-oof.npz', allow_pickle=False) as reference:
            np.testing.assert_array_equal(reference['ids'], data.train)
            np.testing.assert_allclose(reference['rgb-full'], oof[ORDINARY], atol=.002, rtol=2.e-6)
            strong = prior.common.transfer(reference['strong_anchor'], reference[prior.MATCHED], reference['rgb-full'], .125)
            original_drift = float(np.abs(reference['rgb-full'] - oof[ORDINARY]).max())
        chosen, scan = locked_strength(data, oof, strong)
        np.savez(archive, ids=data.train, strong=strong, **oof)
        truth = data.targets[data.train, None]
        tail = training_mass(data)[data.train] >= 187.
        info = {'seed': additive.SEED, 'dataset': data.fingerprint, 'score_plan_sha256': sha256(plan_path),
                'training_oof_sha256': sha256(archive), 'oof': {name: metrics(data, pred, data.train) for name, pred in oof.items()},
                'tail_oof_mae': {name: np.abs(pred[tail] - truth[tail]).mean((0, 1)).tolist() for name, pred in oof.items()},
                'ordinary_replay_max_drift': original_drift, 'folds': audit, 'chosen': chosen, 'trials': scan,
                'eligible_for_development': any(value['strength'] > 0. for value in chosen), 'test_evaluations': 0}
        atomic_json(lock_path, info)
        print('Additive training gate', info['eligible_for_development'], chosen, '\n', info['oof'], flush=True)
        return
    info = read_json(lock_path)
    if (plan != read_json(plan_path) or info['score_plan_sha256'] != sha256(plan_path)
            or info['training_oof_sha256'] != sha256(archive) or not info['eligible_for_development']):
        raise ValueError('An additive development prediction requires a passing, unchanged train-only calibration.')
    dev, _ = raw_comparison(data, bank, data.train, data.val)
    anchor = open_ledger(ANCHOR, data)
    gain = prior.common.transfer(anchor, dev[COUNT], dev[COMPOSED], [x['strength'] for x in info['chosen']])
    estimates = {'locked-additive': gain, 'incumbent': anchor, **dev}
    outcomes = {}
    for name, q in estimates.items():
        qpath = out / (name + '.csv')
        save_predictions(qpath, data, q, data.val)
        outcomes[name] = {'ledger_sha256': sha256(qpath), 'metrics': metrics(data, q, data.val), 'paired': paired(data, anchor, q)}
    atomic_json(out / 'results.json', {'training_lock_sha256': sha256(lock_path), 'test_evaluations': 0, 'images_per_prediction': 1,
                'dataset': data.fingerprint, 'seed': additive.SEED, 'candidates': outcomes})


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--output', type=Path, default=OUTPUT)
    args.add_argument('--stage', choices=('train', 'evaluate'), required=True)
    run(args.parse_args())
