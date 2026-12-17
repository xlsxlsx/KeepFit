"""Evaluate an incremental linear Depth Pro residual against an archived strong anchor."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_depthpro_compare as matched
from . import metafood3d_v2_seed7_depthpro_pilot as pilot
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as paired_rgb
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-depthpro-linear-residual-v1'
PENALTY = .25
INNER = 3
MIN_WINS = 4
BASE_FIELDS = (6, 9, 11, 12, 13, 14, 18, 19, 20)
DEPTH_FIELDS = (0, 1, 2, 3, 4, 5)
STRENGTHS = (0., .125, .25, .5, .75, 1.)
ENDPOINTS = ('volume_ml', 'energy_kcal')


def signed_anchor(data):
    root = paired_rgb.OUTPUT
    lock, results = read_json(root / 'training-lock.json'), read_json(root / 'results.json')
    cache, ledger = root / 'training-oof.npz', root / 'locked-rgb-geometry.csv'
    verification = read_json(root / 'verification.json')
    if (results['dataset'] != data.fingerprint or results['seed'] != 7 or results['test_evaluations'] != 0
            or not verification['winning_transfer_exact_replay'] or results['choices'] != lock['oof_choices']
            or lock['training_oof_sha256'] != sha256(cache) or results['training_lock_sha256'] != sha256(root / 'training-lock.json')
            or results['candidates'][ledger.stem]['ledger_sha256'] != sha256(ledger)):
        raise ValueError('The independently signed paired crop/full anchor differs from the frozen lineage.')
    for (fit, held), f in zip(data.folds(7), lock['folds'], strict=True):
        if not np.array_equal(fit, f['fit_ids']) or not np.array_equal(held, f['query_ids']):
            raise ValueError('The anchor does not use the fixed seed-7 object folds.')
    with np.load(cache, allow_pickle=False) as archive:
        if not np.array_equal(archive['ids'], data.train):
            raise ValueError('The anchor includes an unexpected original object identity.')
        anchored = np.stack([common.transfer(archive['strong_anchor'][..., i], archive[paired_rgb.MATCHED][..., i],
                                             archive[c['arm']][..., i], c['strength']) for i, c in enumerate(results['choices'])], -1)
    if anchored.shape != (len(data.train), VIEWS, 2) or not np.isfinite(anchored).all() or anchored.min() < 0.:
        raise ValueError('The strong archived OOF estimates are invalid.')
    return anchored, {'training_oof_sha256': sha256(cache), 'training_lock_sha256': results['training_lock_sha256'],
                      'paired_rgb_choices': results['choices'], 'incumbent_ledger_sha256': sha256(ledger)}


def load_pilot(data):
    folder = pilot.OUTPUT
    geometry, registered = read_json(folder / 'geometry.json'), read_json(folder / 'plan.json')
    archive = folder / 'geometry.npz'
    if (registered['dataset'] != data.fingerprint or registered['seed'] != 7 or not registered['train_only']
            or registered['development_rows'] or registered['test_rows'] or geometry['fields'] != pilot.DESC
            or geometry['archive_sha256'] != sha256(archive) or geometry['plan_sha256'] != sha256(folder / 'plan.json')
            or geometry['weight_sha256'] != pilot.WEIGHT_SHA):
        raise ValueError('The 120-row pilot cache does not match the signed plan.')
    with np.load(archive, allow_pickle=False) as package:
        ids, views, depth = (package[k] for k in ('real_ids', 'real_views', 'real'))
    if (not np.array_equal(ids, [row['id'] for row in registered['real']])
            or not np.array_equal(views, [row['view'] for row in registered['real']]) or len(ids) != len(np.unique(ids))
            or len(ids) != 120 or depth.shape != (120, len(pilot.DESC)) or not np.isin(ids, data.train).all()):
        raise ValueError('Unexpected original RGB identities in the 120-row pilot.')
    return ids, views[:, None], depth[:, None], geometry


def load_full(data):
    frozen = matched.train_view_slots(data)
    values, signed = matched.read_features(data, 'train', data.train, frozen)
    folder = matched.FEATURES
    declared = read_json(folder / 'train-plan.json')
    if (signed['plan_sha256'] != sha256(folder / 'train-plan.json') or declared['rows'] != len(data.train) * 3
            or declared['selection_uses_labels'] or declared['object_ids'] != data.train.tolist()
            or declared['view_slots'] != frozen.tolist()):
        raise ValueError('Expanded Depth Pro data differ from the preregistered train view selection.')
    return data.train, frozen, values, signed


def plans(data, stage, anchor):
    return {'dataset': data.fingerprint, 'seed': 7, 'stage': stage, 'images_per_prediction': 1, 'train_only': True,
            'development_evaluations': 0, 'test_evaluations': 0, 'source_sha256': sha256(Path(__file__)),
            'strong_anchor': anchor, 'matched_log_anchor_covariates': True, 'foreground_dims': 16,
            'moge3_fields': list(BASE_FIELDS), 'depth_pro_fields': list(DEPTH_FIELDS), 'readout': 'intercept-plus-linear ridge',
            'minimum_parent_cohort_wins': MIN_WINS, 'inner_splits_each_teacher_held_cohort': INNER,
            'ridge_penalty_per_fit_row': PENALTY, 'strength_grid': list(STRENGTHS),
            'promotion': 'incremental gain over strong anchor in four cohorts and pooled; direct same-amplitude with-Depth-Pro also beats no-Depth-Pro pooled',
            'calibrator_train_scope': 'other original objects in the same frozen teacher-held cohort',
            'teacher_limitation': 'reuse prior signed crop/full blend calibration and paired transfer; teacher training is not rerun'}


def readout(features, expected, fit, held):
    d = features.shape[-1]
    fit_x = features[fit].reshape(-1, d)
    fit_r = expected[fit].reshape(-1, 2)
    center = fit_x.mean(0)
    spread = fit_x.std(0).clip(.05)
    target_mean = fit_r.mean(0)
    x = ((fit_x - center) / spread).clip(-4., 4.)
    q = ((features[held] - center) / spread).clip(-4., 4.)
    beta = np.linalg.solve(x.T @ x + PENALTY * len(x) * np.eye(d), x.T @ (fit_r - target_mean))
    return (q @ beta + target_mean).clip(-.5, .5)


def crossfit(data, ids, base, aux, anchor):
    residual = (np.log1p(data.targets[ids, None, :].astype(np.float64)) - np.log1p(anchor)).clip(-1., 1.)
    rng = np.random.default_rng(7)
    parsed = {'no-depthpro': np.full_like(anchor, np.nan), 'depthpro': np.full_like(anchor, np.nan)}
    reg, cohorts, audit = np.concatenate((base, aux), axis=-1), [], []
    for teacher, (_, row) in enumerate(data.folds(7), 1):
        local = np.flatnonzero(np.isin(ids, row))
        cohorts.append(local)
        children = np.array_split(rng.permutation(local), INNER)
        for fold, held in enumerate(children, 1):
            fit = np.setdiff1d(local, held)
            if len(fit) < 8 or np.intersect1d(ids[fit], ids[held]).size:
                raise ValueError('The calibrator needs independent original objects within each teacher cohort.')
            parsed['no-depthpro'][held] = readout(base, residual, fit, held)
            parsed['depthpro'][held] = readout(reg, residual, fit, held)
            audit.append({'teacher_held_cohort': teacher, 'calibrator_holdout': fold,
                          'fit_ids': ids[fit].tolist(), 'held_ids': ids[held].tolist()})
    if any(not np.isfinite(x).all() for x in parsed.values()):
        raise ValueError('Every original view requires an independently held residual.')
    return parsed, cohorts, audit


def apply(anchor, delta, strength):
    if not strength:
        return anchor.copy()
    return np.expm1((np.log1p(anchor) + delta * strength).clip(0., 9.3))


def analyze(data, ids, anchors, corrections, cohorts):
    ref = corrections['no-depthpro']
    independent = (corrections['depthpro'] - ref).clip(-.5, .5)
    target = data.targets[ids, None, :]
    base_loss = np.abs(anchors-target).mean(1)
    decisions, sweeps = [], []
    for i, name in enumerate(ENDPOINTS):
        trials = []
        for ratio in STRENGTHS:
            calibrated = apply(anchors[...,i], independent[...,i], ratio)
            raw_control = apply(anchors[...,i], ref[...,i], ratio)
            raw_depth = apply(anchors[...,i], corrections['depthpro'][...,i], ratio)
            loss = np.abs(calibrated-target[...,i]).mean(1)
            base = loss-base_loss[:,i]
            relative = (np.abs(raw_depth-target[...,i])-np.abs(raw_control-target[...,i])).mean(1)
            fold = np.array([base[cohort].mean() for cohort in cohorts])
            control = np.array([relative[cohort].mean() for cohort in cohorts])
            qualified = bool(ratio == 0. or ((fold < 0.).sum() >= MIN_WINS and base.mean() < 0. and relative.mean() < 0.))
            trials.append({'strength': ratio, 'eligible': qualified, 'mae': float(loss.mean()),
                           'anchor_change': float(base.mean()), 'anchor_fold_changes': fold.tolist(), 'anchor_fold_wins': int((fold<0).sum()),
                           'no_depth_control_change': float(relative.mean()), 'no_depth_control_fold_changes': control.tolist()})
        own = min((t for t in trials if t['eligible']), key=lambda t: t['mae'])
        sweeps.append({'endpoint': name, 'candidates': trials})
        decisions.append({'endpoint': name, **own})
    rng = np.random.default_rng(7)
    bootstrap = rng.integers(0,len(ids),(10000,len(ids)))
    outputs, CIs = {}, {}
    for arm, amount in corrections.items():
        outputs[arm] = apply(anchors, amount, 1.)
        change = (np.abs(outputs[arm]-target).mean(1)-base_loss)
        CIs[arm] = {'mae': np.abs(outputs[arm]-target).mean((0,1)).tolist(),
                    'change_from_anchor': change.mean(0).tolist(),
                    'object_paired_ci95': np.quantile(change[bootstrap].mean(1),[.025,.975],axis=0).T.tolist()}
    return decisions, sweeps, CIs, independent, base_loss.mean(0)


def run(args):
    stage, out = args.stage, args.output
    data = Development.load(common.PREPARED)
    full_anchor, a = signed_anchor(data)
    spec = plans(data, stage, a)
    out.mkdir(parents=True, exist_ok=True)
    contract = out / f'{stage}-plan.json'
    if contract.exists() and read_json(contract) != spec:
        raise ValueError('The prospectively registered residual procedure changed.')
    atomic_json(contract, spec)
    if args.register:
        print(f'Registered {stage} procedure {sha256(contract)}.', flush=True)
        return
    ids, slots, depth, provenance = load_pilot(data) if stage == 'pilot' else load_full(data)
    if not np.isfinite(depth).all() or np.any((slots<0) | (slots>=VIEWS)):
        raise ValueError('A registered Depth Pro observation is invalid.')
    _, shape, _ = common.rgb_inputs(data)
    moge, origin = common.checked_moge(matched.dense.DENSE, data, matched.dense.WEIGHT_SHA256)
    anchor = full_anchor[np.searchsorted(data.train,ids)[:,None],slots]
    outlines = shape[ids[:,None],slots,:16]
    prior = moge[ids[:,None],slots][...,BASE_FIELDS]
    predictors = np.concatenate((np.log1p(anchor), outlines, prior), axis=-1).astype(np.float64)
    shifts, folds, trace = crossfit(data, ids, predictors, depth[...,DEPTH_FIELDS], anchor)
    selected, grid, same_model, incremental, baseline = analyze(data, ids, anchor, shifts, folds)
    oof=out / f'{stage}-training-oof.npz'
    np.savez_compressed(oof, ids=ids, view_slots=slots, strong_anchor=anchor, depthpro_incremental_log_residual=incremental, **shifts)
    result={'stage':stage, 'dataset':data.fingerprint, 'seed':7, 'images_per_prediction':1, 'development_evaluations':0,
            'test_evaluations':0, 'train_objects':len(ids), 'train_views':int(slots.size), 'stage_plan_sha256':sha256(contract),
            'oof_sha256':sha256(oof), 'registered_depthpro':provenance, 'moge3_sha256':origin['features_sha256'],
            'outline_sha256':sha256(common.FOREGROUND), 'parent_teacher_folds':trace, 'baseline_mae':baseline.tolist(),
            'direct_matched_linear_control':same_model, 'incremental_correction_grid':grid, 'selected':selected}
    atomic_json(out / f'{stage}-results.json', result)
    print(f'{stage}: parent strong OOF MAE {baseline.tolist()}, matched residual diagnostics {same_model}, selected {selected}', flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('pilot','full'),required=True)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--register',action='store_true')
    run(parser.parse_args())
