"""Constrain additive quantities and same-volume shape changes on training meshes."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_synthetic_secant as secants
from . import metafood3d_v2_seed7_additive_compare as additive
from . import metafood3d_v2_seed7_mesh_thickness as thick
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


COMMON = secants.COMMON
OUTPUT = COMMON.ROOT / 'metafood3d-v2-phase4-synthetic-invariance-v1'
LOSS_WEIGHTS = (.15, .6, 2.4)
INTERVENTIONS = {'additive': (True, False), 'invariant': (False, True), 'joint': (True, True)}


def inputs(data):
    bank = additive.signed_inputs(data)
    path = thick.OUTPUT / 'features.npz'
    stamp = read_json(thick.OUTPUT / 'features.json')
    manifest_path = thick.OUTPUT / 'render-manifest.json'
    _, contract = thick.contract(data)
    if (read_json(thick.OUTPUT / 'preflight.json') != contract or stamp['sha256'] != sha256(path)
            or stamp['render_manifest_sha256'] != sha256(manifest_path)
            or stamp['original_embeddings_sha256'] != bank['proof']['dino_original_sha256']
            or stamp['moGe3_weights_sha256'] != thick.WEIGHT_SHA256 or stamp['num_tokens'] != 1225):
        raise ValueError('The signed DINO and MoGe shape-change evidence changed.')
    with np.load(path, allow_pickle=False) as saved:
        ids = saved['ids']
        owners = [row['id'] for row in read_json(manifest_path)['accepted']]
        if not np.array_equal(ids, owners) or not np.isin(ids, data.train).all() or len(np.unique(ids)) != len(ids):
            raise ValueError('Thickness features must follow the original accepted train IDs.')
        old = {int(owner): i for i, owner in enumerate(bank['source_ids'])}
        positions = np.array([old[int(owner)] for owner in ids])
        exact = {}
        with np.load(thick.mesh.mesh.OUTPUT / 'features.npz', allow_pickle=False) as original_geo, np.load(
                thick.encoder.OUTPUT / 'paired-rgb.npz', allow_pickle=False) as original_rgb:
            np.testing.assert_array_equal(original_geo['object_ids'], bank['source_ids'])
            np.testing.assert_array_equal(original_rgb['ids'], bank['source_ids'])
            exact['geometry'] = np.median(saved['geometry'] - original_geo['features'][positions, 1], axis=1)
            for name in additive.prior.GROUPS:
                exact[name] = np.median(saved[name] - original_rgb[name][positions, 1], axis=1)
    bank.update({'thick_ids': ids, 'thick_position': positions, 'thick_delta': exact})
    anchor_path = secants.reference.ANCHOR
    anchor = read_json(anchor_path.parent / 'positive-gate-results.json')
    if anchor['dataset'] != data.fingerprint or anchor['prediction_ledger_sha256'] != sha256(anchor_path):
        raise ValueError('The original verified full-image candidate changed.')
    return bank, {**bank['proof'], 'thickness_sha256': stamp['sha256'], 'thickness_renders_sha256': sha256(manifest_path),
                  'phase2_anchor_sha256': sha256(anchor_path)}


def normalization(x):
    width = x.shape[-1]
    lower, center, upper = np.quantile(x.reshape(-1, width), (.05, .5, .95), axis=0).astype(np.float32)
    spread = ((upper - lower) / 3.2897).clip(.025)
    return lambda a: ((a - center) / spread).clip(-5., 5.)


def feature_groups(bank, fit, held, pair_masks, thick_mask):
    pair_fit = np.searchsorted(fit, bank['owners'][pair_masks])
    thick_fit = np.searchsorted(fit, bank['thick_ids'][thick_mask])
    midpoint = bank['labels'][bank['owners'][pair_masks], 0]
    midpoint = midpoint / midpoint.sum(-1, keepdims=True)
    spec = [(name, bank['rgb'][name], coefficient) for name, coefficient in zip(additive.prior.GROUPS, (.5, .25, .25), strict=True)]
    spec += [('outline', bank['outline'], .4), ('geometry', bank['geo'], COMMON.GEO_WEIGHT)]
    gram, cross = 0., 0.
    for name, values, weight in spec:
        original = values[fit]
        rgb = name in additive.prior.GROUPS
        q = values[held].reshape(len(held) * VIEWS, -1)
        real = original.mean(1) if rgb else np.median(original, axis=1)
        _, combined = additive.support_features(real[pair_fit], bank['paired_scene'][name][pair_masks], midpoint)
        if name in bank['thick_delta']:
            thick = real[thick_fit] + bank['thick_delta'][name][thick_mask]
            iso = real[thick_fit] + bank['narrow_delta'][name][bank['thick_position'][thick_mask], 1]
        else:
            thick, iso = real[thick_fit], real[thick_fit]
        groups = np.concatenate((real, combined, thick, iso))
        if rgb:
            mean = original.mean((0, 1))
            source = COMMON.unit(groups - mean)
            target = COMMON.unit(q - mean)
            pair_kernel = additive.prior.rgb_kernel
        else:
            standard = normalization(original)
            if name == 'geometry':
                groups[:, :2] = groups[:, :2].clip(0., 1.)
                groups[:, 2:4] = groups[:, 2:4].clip(.001)
            source = standard(groups)
            # This reproduces the conventional kernel on the original control rows.
            source[:len(fit)] = np.median(standard(original), axis=1)
            target = standard(q)
            pair_kernel = additive.prior.virtual.geometry_kernel
        gram += weight * pair_kernel(source, source)
        cross += weight * pair_kernel(target, source)
    return gram.astype(np.float64), cross.astype(np.float64), pair_fit


def forecast(data, bank, fit, held):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('Whole specimen groups must be isolated.')
    pair_mask = np.isin(bank['owners'], fit).all(1)
    thick_mask = np.isin(bank['thick_ids'], fit)
    pa, th = int(pair_mask.sum()), int(thick_mask.sum())
    if not pa or not th:
        raise ValueError('Both physical interventions require original training members.')
    gram, cross, pair_ids = feature_groups(bank, fit, held, pair_mask, thick_mask)
    n = len(fit)
    axes = (n, n + pa, n + pa + th)
    original = bank['labels'][fit]
    logged = np.log1p(original)
    anchor = logged.mean(0)
    shape = (len(held), VIEWS, 2)
    out = {secants.MID: secants.readout(gram[:n, :n], cross[:, :n], logged - anchor, anchor, COMMON.PENALTY, shape)}
    answers = {f'{name}-{weight:g}': [] for name in INTERVENTIONS for weight in LOSS_WEIGHTS}
    for j in range(2):
        target = original[pair_ids, j]
        coefficient = target / target.sum(1, keepdims=True)
        offset = np.log1p(target.sum(1)) - np.sum(coefficient * np.log1p(target), axis=1)
        xform = np.eye(axes[2], len(gram), dtype=np.float64)
        xform[np.arange(n, axes[1])[:, None], pair_ids] -= coefficient
        xform[np.arange(axes[1], axes[2]), np.arange(axes[2], len(gram))] = -1.
        targets = np.r_[logged[:, j] - anchor[j], offset, np.zeros(th)]
        block_train = xform @ gram @ xform.T
        block_held = cross @ xform.T
        for arm, (add, keep) in INTERVENTIONS.items():
            use = np.r_[np.arange(n), np.arange(n, axes[1]) if add else np.zeros(0, dtype=int),
                        np.arange(axes[1], axes[2]) if keep else np.zeros(0, dtype=int)]
            for weight in LOSS_WEIGHTS:
                precision = np.r_[np.ones(n), np.full(len(use) - n, weight)]
                result = secants.readout(block_train[np.ix_(use, use)], block_held[:, use], targets[use], anchor[j],
                                          COMMON.PENALTY / precision, shape[:2])
                answers[f'{arm}-{weight:g}'].append(result)
    out.update({name: np.stack(values, -1) for name, values in answers.items()})
    return out, {'additive_parents': bank['owners'][pair_mask].tolist(), 'thickness_parents': bank['thick_ids'][thick_mask].tolist()}


def run(stage, output):
    data = Development.load(COMMON.PREPARED)
    bank, proof = inputs(data)
    output.mkdir(parents=True, exist_ok=True)
    protocol = {'dataset': data.fingerprint, 'seed': COMMON.SEED, 'source_sha256': sha256(__file__), 'sources': proof,
                'images_per_prediction': 1, 'test_evaluations': 0, 'interventions': list(INTERVENTIONS),
                'matched_constraints': 'additive against label-weighted original parent logits and equal-volume thick vs isotropic',
                'weight_grid': list(LOSS_WEIGHTS), 'transfer_grid': list(secants.STRENGTHS), 'gate': 'same as the signed secant experiment'}
    plan, fitted, archive = [output / name for name in ('protocol.json', 'training-lock.json', 'training-oof.npz')]
    if not plan.exists():
        atomic_json(plan, protocol)
    if read_json(plan) != protocol:
        raise ValueError('Observed source provenance differs from the frozen experiment.')
    if stage == 'train':
        if fitted.exists():
            raise FileExistsError(fitted)
        names = [secants.MID] + [f'{name}-{weight:g}' for name in INTERVENTIONS for weight in LOSS_WEIGHTS]
        oof = {name: np.full((len(data.train), VIEWS, 2), np.nan) for name in names}
        matches = []
        for fold, (fit, held) in enumerate(data.folds(COMMON.SEED), 1):
            found, donors = forecast(data, bank, fit, held)
            ids = np.searchsorted(data.train, held)
            for name, prediction in found.items():
                oof[name][ids] = prediction
            matches.append({'fit': fit.tolist(), 'held': held.tolist(), **donors})
            print(f'Invariance fold {fold}/5 complete.', flush=True)
        if not all(np.isfinite(p).all() for p in oof.values()):
            raise ValueError('A held original training prediction was not generated.')
        strong, slots, energy, provenance = secants.reference.strong_reference(data)
        choices, trials = secants.transfer_candidates(data, oof, strong, slots, energy)
        np.savez_compressed(archive, object_ids=data.train, source_frames=data.view_indices[data.train], **oof)
        atomic_json(fitted, {'protocol_sha256': sha256(plan), 'oof_sha256': sha256(archive), 'references': provenance,
                             'choices': choices, 'trials': trials, 'folds': matches, 'test_evaluations': 0, 'development_evaluations': 0,
                             'metrics': {name: metrics(data, values, data.train) for name, values in oof.items()}})
        print('Training choices:', [(x['arm'], x['strength']) for x in choices], flush=True)
        return

    lock = read_json(fitted)
    if lock['protocol_sha256'] != sha256(plan) or lock['oof_sha256'] != sha256(archive):
        raise ValueError('Training source identities changed after the weight lock.')
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    result = {'training_lock_sha256': sha256(fitted), 'test_evaluations': 0, 'development_evaluations': 0}
    if any(x['strength'] for x in lock['choices']):
        values, _ = forecast(data, bank, data.train, data.val)
        baseline = open_ledger(secants.reference.ANCHOR, data)
        candidate = baseline.copy()
        for j, choice in enumerate(lock['choices']):
            if choice['strength']:
                reference, alternate = (values[name][..., j] for name in (secants.MID, choice['arm']))
                candidate[..., j] = COMMON.transfer(baseline[..., j], reference, alternate, choice['strength'])
        ledger = output / 'locked-predictions.csv'
        save_predictions(ledger, data, candidate, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
        result.update({'baseline': metrics(data, baseline, data.val), 'candidate': metrics(data, candidate, data.val),
                       'paired': paired(data, baseline, candidate), 'development_evaluations': 1, 'ledger_sha256': sha256(ledger)})
    atomic_json(result_path, result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
