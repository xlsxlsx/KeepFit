"""Reproduce the small Depth Pro ridge study on all original training objects."""

import argparse

import numpy as np

from . import metafood3d_v2_seed7_depthpro_compare as comparison
from . import metafood3d_v2_seed7_depthpro_pilot as pilot
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as paired_rgb
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-depthpro-ridge-replication-v1'
ARMS = {'moge3': None, 'with-depthpro-distance': [0], 'with-depthpro-geometry': list(range(6))}


def features(data):
    _, outline, _ = common.rgb_inputs(data)
    moge, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    return np.concatenate((outline[..., :16], moge[..., pilot.MOGE]), axis=-1).astype(np.float64), stamp['features_sha256']


def forecasts(base, truth, fit, fit_slots, fit_depth, held, held_slots, held_depth):
    known = base[fit[:, None], fit_slots]
    queries = base[held[:, None], held_slots]
    repeats = np.repeat(truth[fit], fit_slots.shape[1], axis=0)
    result = {}
    for name, fields in ARMS.items():
        x = np.concatenate((known, fit_depth[..., fields]), axis=-1) if fields is not None else known
        z = np.concatenate((queries, held_depth[..., fields]), axis=-1) if fields is not None else queries
        width = x.shape[-1]
        pred = np.column_stack([pilot.fit_volume(x.reshape(-1, width), z.reshape(-1, width), repeats[:, k])
                                for k in range(repeats.shape[1])])
        result[name] = pred.reshape(*held_slots.shape, repeats.shape[1])
    return result


def run(stage):
    data = Development.load(common.PREPARED)
    spec = comparison.plan(data)
    slots = comparison.train_view_slots(data)
    training, stamp = comparison.read_features(data, 'train', data.train, slots)
    bank, moge_sha = features(data)
    plan = {**spec, 'method': 'same pilot standardized log1p ridge, three equally weighted RGBs per training object',
            'pilot_ridge_penalty': pilot.PENALTY, 'control_fields': pilot.MOGE, 'ridge_moge_sha256': moge_sha,
            'ridge_source_sha256': sha256(__file__), 'training_features_sha256': stamp['archive_sha256']}
    plan['control_fields'] = list(plan['control_fields'])
    path = OUTPUT / 'experiment-plan.json'
    lock_path = OUTPUT / 'training-lock.json'
    fit_cache = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        OUTPUT.mkdir(parents=True, exist_ok=False)
        atomic_json(path, plan)
        held_values = {name: np.full((len(data.train), slots.shape[1], 2), np.nan) for name in ARMS}
        cohorts = []
        for fit, held in data.folds(common.SEED):
            a, b = (np.searchsorted(data.train, group) for group in (fit, held))
            forecasts_for_fold = forecasts(bank, data.targets, fit, slots[a], training[a], held, slots[b], training[b])
            for name, prediction in forecasts_for_fold.items():
                held_values[name][b] = prediction
            cohorts.append(b)
        if not all(np.isfinite(value).all() for value in held_values.values()):
            raise ValueError('The ridge repetition missed original RGB views.')
        prior = read_json(paired_rgb.OUTPUT / 'results.json')
        with np.load(paired_rgb.OUTPUT / 'training-oof.npz', allow_pickle=False) as archive:
            if not np.array_equal(archive['ids'], data.train):
                raise ValueError('The strong archived comparison rows changed.')
            strong = common.transfer(archive['strong_anchor'], archive['virtual-scale'], archive['rgb-full'],
                                     [x['strength'] for x in prior['choices']])[np.arange(len(data.train))[:, None], slots]
        selected, all_trials = comparison.locked_recipe(data, held_values, strong, cohorts)
        y = data.targets[data.train, None]
        tail = training_mass(data)[data.train] >= pilot.LARGE
        errors = {name: np.abs(amount - y).mean(1) for name, amount in held_values.items()}
        rng = np.random.default_rng(common.SEED)
        indices = rng.integers(0, len(y), size=(4000, len(y)))
        changes = {name: error - errors['moge3'] for name, error in errors.items()}
        np.savez_compressed(fit_cache, ids=data.train, view_slots=slots, strong=strong, **held_values)
        lock = {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
                'plan_sha256': sha256(path), 'held_prediction_sha256': sha256(fit_cache), 'selected': selected,
                'all_trials': all_trials, 'eligible_for_development': any(x['strength'] > 0. for x in selected),
                'original_training_views': slots.size, 'tail_original_objects': int(tail.sum()),
                'oof_mae_ml_kcal': {name: err.mean(0).tolist() for name, err in errors.items()},
                'tail_oof_mae_ml_kcal': {name: err[tail].mean(0).tolist() for name, err in errors.items()},
                'paired_oof_ci95_ml_kcal': {name: np.percentile(delta[indices].mean(1), (2.5, 97.5), axis=0).T.tolist()
                                            for name, delta in changes.items()}}
        atomic_json(lock_path, lock)
        print(f'Full ridge OOF {lock["oof_mae_ml_kcal"]}; eligible {lock["eligible_for_development"]}.', flush=True)
        return
    if read_json(path) != plan:
        raise ValueError('The original ridge protocol changed.')
    lock = read_json(lock_path)
    if (not lock['eligible_for_development'] or lock['plan_sha256'] != sha256(path)
            or lock['held_prediction_sha256'] != sha256(fit_cache)):
        raise ValueError('The expanded ridge must pass its training-only gate before development.')
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    dev, dev_stamp = comparison.read_features(data, 'dev', data.val, dev_slots)
    readings = forecasts(bank, data.targets, data.train, slots, training, data.val, dev_slots, dev)
    anchor = open_ledger(comparison.ANCHOR, data)
    adjusted = anchor.copy()
    for index, recipe in enumerate(lock['selected']):
        if recipe['strength']:
            adjusted[..., index] = common.transfer(anchor, readings['moge3'], readings[recipe['arm']], recipe['strength'])[..., index]
    output = OUTPUT / 'locked-ridge-depthpro.csv'
    save_predictions(output, data, adjusted, data.val)
    replay = open_ledger(output, data)
    if not np.allclose(replay, adjusted, atol=1.e-8, rtol=0.):
        raise ValueError('The locked ridge ledger did not replay on the original image identities.')
    score = metrics(data, replay, data.val)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
                'training_lock_sha256': sha256(lock_path), 'dev_features': dev_stamp, 'replayed_rgb_rows': dev_slots.size,
                'candidates': {output.stem: {'metrics': score, 'ledger_sha256': sha256(output), 'paired': paired(data, anchor, replay)}}})
    print(f'Expanded ridge locked development {score["selection_score"]:.6%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
