"""Test independent metric-depth features on matched RGB and geometry readouts."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_depthpro_pilot as pilot
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as paired_rgb
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-depthpro-compare-v1'
FEATURES = common.ROOT / 'metafood3d-v2-seed7-depthpro-features-v1'
ANCHOR = paired_rgb.OUTPUT / 'locked-rgb-geometry.csv'
TRAIN_VIEWS = 3
ARMS = {'moge3': None, 'with-depthpro-distance': [0], 'with-depthpro-geometry': [0, 1, 2, 3, 4, 5]}
STRENGTHS = (0., .0625, .125, .25, .5, .75, 1.)
MIN_FOLD_WINS = 4
DEPTH_WEIGHT = .3


def train_view_slots(data):
    rng = np.random.default_rng(common.SEED)
    return np.stack([np.sort(rng.choice(VIEWS, TRAIN_VIEWS, replace=False)) for _ in data.train])


def plan(data):
    test = read_json(pilot.OUTPUT / 'results.json')
    anchor_path = paired_rgb.OUTPUT / 'results.json'
    anchor = read_json(anchor_path)
    proof = read_json(paired_rgb.OUTPUT / 'verification.json')
    prior_lock = paired_rgb.OUTPUT / 'training-lock.json'
    prior_oof = paired_rgb.OUTPUT / 'training-oof.npz'
    if (test['dataset'] != data.fingerprint or test['seed'] != common.SEED or not test['promote']
            or not test['training_only'] or test['development_evaluations'] != 0 or test['test_evaluations'] != 0
            or test['geometry_archive_sha256'] != sha256(pilot.OUTPUT / 'geometry.npz')
            or test['training_oof_sha256'] != sha256(pilot.OUTPUT / 'volume-oof.npz')
            or anchor['candidates'][ANCHOR.stem]['ledger_sha256'] != sha256(ANCHOR)
            or not proof['winning_transfer_exact_replay'] or anchor['training_lock_sha256'] != sha256(prior_lock)
            or read_json(prior_lock)['training_oof_sha256'] != sha256(prior_oof)):
        raise ValueError('The prospectively qualified pilot or paired RGB baseline failed its provenance checks.')
    slot = train_view_slots(data)
    return {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'pilot_sha256': sha256(pilot.OUTPUT / 'results.json'),
            'pilot_checkpoint_sha256': pilot.WEIGHT_SHA, 'anchor_sha256': sha256(ANCHOR),
            'prior_rgb_archive_sha256': sha256(prior_oof), 'prior_anchor_results_sha256': sha256(anchor_path),
            'objects': data.train.tolist(), 'training_view_slots': slot.tolist(), 'feature_fields': pilot.DESC,
            'candidate_depth_fields': ARMS, 'max_correction_strengths': list(STRENGTHS),
            'new_depth_kernel_weight': DEPTH_WEIGHT, 'minimum_training_fold_wins_at_each_reference': MIN_FOLD_WINS,
            'reference_models': ['matched RGB, silhouette and MoGe-3 KRR', 'prior crop/full RGB plus paired geometry and RGB OOF'],
            'training_rule': 'fit only original train specimens; estimate correction on held original RGBs; lock each endpoint before dev'}


def read_features(data, split, ids, slots):
    file = FEATURES / f'{split}-features.npz'
    sidecar = FEATURES / f'{split}-features.json'
    evidence = read_json(sidecar)
    if (evidence['dataset'] != data.fingerprint or evidence['seed'] != common.SEED or evidence['split'] != split
            or evidence['images_per_prediction'] != 1 or evidence['test_evaluations'] != 0
            or evidence['archive_sha256'] != sha256(file) or evidence['fields'] != pilot.DESC
            or evidence['checkpoint_sha256'] != pilot.WEIGHT_SHA):
        raise ValueError(f'Unexpected Depth Pro cache protocol for {split}.')
    with np.load(file, allow_pickle=False) as package:
        frames = package['source_frame_ids']
        values = package['features']
        if (not np.array_equal(package['object_ids'], ids) or not np.array_equal(package['view_slots'], slots)
                or not np.array_equal(frames, data.view_indices[ids[:, None], slots])
                or len(np.unique(frames)) != frames.size or values.shape != (*slots.shape, len(pilot.DESC))
                or not np.isfinite(values).all()):
            raise ValueError('Depth Pro rows must each map to the exact original RGB frame.')
    return values, evidence


def numeric_kernel(train, query):
    length = train.shape[-1]
    lower, center, upper = np.quantile(train.reshape(-1, length), [.05, .50, .95], axis=0).astype(np.float32)
    spread = ((upper - lower) / 3.2897).clip(.025)
    a = np.median(((train - center) / spread).clip(-5., 5.), axis=1)
    b = ((query - center) / spread).clip(-5., 5.).reshape(-1, length)

    def kernel(x, y):
        dot = x @ y.T / length
        gap = (np.square(x).mean(1, keepdims=True) + np.square(y).mean(1) - 2. * dot).clip(0.)
        return .25 * dot + np.exp(-.65 * gap)

    return kernel(a, a), kernel(b, a)


def readout(data, inputs, depth, fit_ids, fit_slots, fit_depth, query_ids, query_slots, labels):
    if np.intersect1d(fit_ids, query_ids).size or not np.isin(fit_ids, data.train).all():
        raise ValueError('A held or development object entered the matched fit.')
    rgb, outline, moge = inputs

    def fit_views(array):
        return array[fit_ids[:, None], fit_slots]

    def query_views(array):
        return array[query_ids[:, None], query_slots]

    train_kernel, query_kernel = 0., 0.
    for feature, weight in zip(rgb, (.5, .25, .25), strict=True):
        training = fit_views(feature)
        center = training.mean((0, 1))
        a = common.unit(training.mean(1) - center)
        b = common.unit(query_views(feature).reshape(len(query_ids) * query_slots.shape[1], -1) - center)
        train_kernel += weight * paired_rgb.rgb_kernel(a, a)
        query_kernel += weight * paired_rgb.rgb_kernel(b, a)
    for features, weight in ((outline, .4), (moge, .3)):
        fit, query = numeric_kernel(fit_views(features), query_views(features))
        train_kernel += weight * fit
        query_kernel += weight * query
    predictions = {}
    for name, fields in ARMS.items():
        if fields is None:
            fit, query = 0., 0.
        else:
            fit, query = numeric_kernel(fit_depth[..., fields], depth[..., fields])
        log, _ = common.readout(train_kernel + DEPTH_WEIGHT * fit, query_kernel + DEPTH_WEIGHT * query, np.log1p(labels))
        predictions[name] = np.expm1(log.clip(0., 9.3)).reshape(*query_slots.shape, 2)
    return predictions


def inputs(data):
    rgb, outline, dino_sha = common.rgb_inputs(data)
    geometry, spec = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    return (rgb, outline, geometry), {'dino_sha256': dino_sha, 'outline_sha256': sha256(common.FOREGROUND),
                                      'moge3_sha256': spec['features_sha256']}


def locked_recipe(data, predictions, strong, choices_by_fold):
    baseline = predictions['moge3']
    truth = data.targets[data.train, None, :]
    all_trials = [[], []]
    for name, amount in predictions.items():
        for strength in (STRENGTHS if name != 'moge3' else (0.,)):
            evidence = []
            for reference in (baseline, strong):
                proposal = common.transfer(reference, baseline, amount, strength)
                delta = (np.abs(proposal - truth) - np.abs(reference - truth)).mean(1)
                by_fold = np.stack([delta[slots].mean(0) for slots in choices_by_fold])
                evidence.append({'fold_deltas': by_fold, 'wins': (by_fold < 0.).sum(0), 'mean': delta.mean(0),
                                 'penalized': delta.mean(0) + .4 * by_fold.std(0)})
            for idx, trials in enumerate(all_trials):
                eligible = strength == 0. or all(row['wins'][idx] >= MIN_FOLD_WINS for row in evidence)
                trials.append({'arm': name, 'strength': strength, 'eligible': bool(eligible),
                               'worst_penalized_change': max(float(row['penalized'][idx]) for row in evidence),
                               'matched_or_strong_fold_changes': [row['fold_deltas'][:, idx].tolist() for row in evidence],
                               'matched_or_strong_mean_change': [float(row['mean'][idx]) for row in evidence]})
    winners = [min((row for row in trials if row['eligible']), key=lambda row: row['worst_penalized_change']) for trials in all_trials]
    return winners, all_trials


def train(data, spec):
    fit_slots = train_view_slots(data)
    depth, depth_spec = read_features(data, 'train', data.train, fit_slots)
    bank, sources = inputs(data)
    predictions = {name: np.full((len(data.train), TRAIN_VIEWS, 2), np.nan) for name in ARMS}
    cohorts, folds = [], []
    for fit, held in data.folds(common.SEED):
        train_rows, held_rows = (np.searchsorted(data.train, group) for group in (fit, held))
        records = readout(data, bank, depth[held_rows], fit, fit_slots[train_rows], depth[train_rows],
                          held, fit_slots[held_rows], data.targets[fit])
        for name, result in records.items():
            predictions[name][held_rows] = result
        cohorts.append(held_rows)
        folds.append({'fit': fit.tolist(), 'held': held.tolist()})
        print(f'Apple Depth Pro and matched RGB control fold {len(folds)}/5.', flush=True)
    if not all(np.isfinite(value).all() for value in predictions.values()):
        raise ValueError('Some original training objects have no held predictions.')
    old_result = read_json(paired_rgb.OUTPUT / 'results.json')
    with np.load(paired_rgb.OUTPUT / 'training-oof.npz', allow_pickle=False) as original:
        if not np.array_equal(original['ids'], data.train):
            raise ValueError('The stronger OOF evaluation objects do not match.')
        strong = common.transfer(original['strong_anchor'], original['virtual-scale'], original['rgb-full'],
                                 [x['strength'] for x in old_result['choices']])[np.arange(len(data.train))[:, None], fit_slots]
    selected, all_trials = locked_recipe(data, predictions, strong, cohorts)
    oof = OUTPUT / 'training-oof.npz'
    np.savez_compressed(oof, ids=data.train, view_slots=fit_slots, strong=strong, **predictions)
    target = data.targets[data.train, None, :]
    lock = {'plan_sha256': sha256(OUTPUT / 'experiment-plan.json'), 'dataset': data.fingerprint, 'seed': common.SEED,
            'images_per_prediction': 1, 'test_evaluations': 0, 'source_sha256': spec['source_sha256'],
            'training_features': depth_spec, 'inputs': sources, 'held_prediction_sha256': sha256(oof),
            'predictions_in_fold': 0, 'folds': folds, 'selected': selected, 'trials': all_trials,
            'training_mae_ml_kcal': {name: np.abs(value - target).mean((0, 1)).tolist() for name, value in predictions.items()},
            'strong_mae_ml_kcal': np.abs(strong - target).mean((0, 1)).tolist(),
            'eligible_for_development': any(s['strength'] > 0. for s in selected)}
    atomic_json(OUTPUT / 'training-lock.json', lock)
    print(f'Depth Pro selection {selected}, eligible={lock["eligible_for_development"]}.', flush=True)


def evaluate(data):
    plan_path = OUTPUT / 'experiment-plan.json'
    lock_path = OUTPUT / 'training-lock.json'
    lock = read_json(lock_path)
    with np.load(OUTPUT / 'training-oof.npz', allow_pickle=False) as archive:
        held_predictions = {name: archive[name] for name in ARMS}
        strong = archive['strong']
    fitted_groups = [np.searchsorted(data.train, part['held']) for part in lock['folds']]
    selected, _ = locked_recipe(data, held_predictions, strong, fitted_groups)
    if (lock['plan_sha256'] != sha256(plan_path) or not lock['eligible_for_development']
            or lock['selected'] != selected or lock['held_prediction_sha256'] != sha256(OUTPUT / 'training-oof.npz')):
        raise ValueError('Full evaluation requires exactly the qualified original training-only rule.')
    fit_slots = train_view_slots(data)
    train_depth, stamp = read_features(data, 'train', data.train, fit_slots)
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    depth, dev_stamp = read_features(data, 'dev', data.val, dev_slots)
    bank, evidence = inputs(data)
    if lock['training_features'] != stamp or lock['inputs'] != evidence:
        raise ValueError('An already locked input archive changed.')
    rhs = (data.train, fit_slots, train_depth)
    estimates = readout(data, bank, depth, *rhs, data.val, dev_slots, data.targets[data.train])
    order = np.random.default_rng(common.SEED).permutation(dev_slots.size)
    permuted = readout(data, bank, depth.reshape(-1, len(pilot.DESC))[order, None], *rhs,
                       np.repeat(data.val, VIEWS)[order], dev_slots.reshape(-1)[order, None], data.targets[data.train])
    drift = {name: float(np.max(np.abs(permuted[name].reshape(-1, 2) - value.reshape(-1, 2)[order])))
             for name, value in estimates.items()}
    if max(drift.values()) > .005:
        raise ValueError('Single-RGB predictions unexpectedly depend on input order.')
    anchor = open_ledger(ANCHOR, data)
    after = anchor.copy()
    for axis, choice in enumerate(selected):
        if choice['strength']:
            proposal = common.transfer(anchor, estimates['moge3'], estimates[choice['arm']], choice['strength'])
            after[..., axis] = proposal[..., axis]
    ledger = OUTPUT / 'locked-depthpro-transfer.csv'
    save_predictions(ledger, data, after, data.val)
    replay = open_ledger(ledger, data)
    if not np.allclose(after, replay, rtol=0., atol=1.e-8):
        raise ValueError('The locked forecast does not replay from original RGB identities.')
    row = {'metrics': metrics(data, replay, data.val), 'ledger_sha256': sha256(ledger), 'paired': paired(data, anchor, replay)}
    summary = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
               'training_lock_sha256': sha256(lock_path), 'dev_features': dev_stamp, 'chosen': selected,
               'raw_matched_readouts': {name: metrics(data, v, data.val) for name, v in estimates.items()},
               'candidates': {ledger.stem: row}, 'single_rgb_replay_count': dev_slots.size, 'max_reordered_readout_drift': drift}
    atomic_json(OUTPUT / 'results.json', summary)
    print(f'Apple Depth Pro locked development result {row["metrics"]["selection_score"]:.6%}.', flush=True)


def run(stage):
    data = Development.load(common.PREPARED)
    spec = plan(data)
    path = OUTPUT / 'experiment-plan.json'
    if stage == 'register':
        OUTPUT.mkdir(parents=True, exist_ok=False)
        atomic_json(path, spec)
    elif read_json(path) != spec:
        raise ValueError('The prospectively registered code or input scope changed.')
    elif stage == 'train':
        train(data, spec)
    else:
        evaluate(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('register', 'train', 'evaluate'))
    run(parser.parse_args().stage)
