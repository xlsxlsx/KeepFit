"""Lock native-resolution DINOv2-L transfers on matched original training folds."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_depthpro_compare as depthpro
from . import metafood3d_v2_seed7_depthpro_ridge_replication as ridge
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_native_dino_features as extract
from . import metafood3d_v2_seed7_paired_rgb_compare as paired_rgb
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = extract.LOCK.parent
BASE = 'historical-224'
ANCHOR = ridge.OUTPUT / 'locked-ridge-depthpro.csv'
ARMS = (BASE, *extract.GROUPS)
DIFFERENCES = {'upsampled-over-224': ('upsampled-448', BASE), 'native-over-224': ('native-448', BASE),
               'native-over-upsampling': ('native-448', 'upsampled-448')}


def feature_split(data, split, ids, slots, legacy):
    file = extract.OUTPUT / f'{split}-features.npz'
    metadata = read_json(file.with_suffix('.json'))
    if (metadata['archive_sha256'] != sha256(file) or metadata['dataset'] != data.fingerprint or metadata['split'] != split
            or metadata['test_evaluations'] != 0 or metadata['seed'] != common.SEED or metadata['images_per_prediction'] != 1
            or metadata['checkpoint_sha256'] != extract.original.HF_SHA or metadata['input_count'] != slots.size
            or metadata['source_pixels_sha256'] != sha256(extract.OUTPUT / f'{split}-pixels.json')):
        raise ValueError('The 448px feature file does not match the verified original image split.')
    with np.load(file, allow_pickle=False) as package:
        if (not np.array_equal(package['ids'], ids) or not np.array_equal(package['slots'], slots)
                or not np.array_equal(package['original_frame_ids'], data.view_indices[ids[:, None], slots])
                or not np.array_equal(package[BASE], legacy[ids[:, None], slots])):
            raise ValueError('A matched 448px branch no longer matches the exact RGB or original 224px features.')
        frames = {name: package[name] for name in ARMS}
    if any(x.shape != (*slots.shape, extract.original.DIMENSION) or not np.isfinite(x).all() for x in frames.values()):
        raise ValueError('A matched original feature bank is incomplete.')
    return frames, metadata


def matched_baselines(data, slots):
    expected = []
    base_archives = []
    for stage in (depthpro.OUTPUT, ridge.OUTPUT):
        path = stage / 'training-oof.npz'
        lock = read_json(stage / 'training-lock.json')
        if (lock['held_prediction_sha256'] != sha256(path) or lock['dataset'] != data.fingerprint or lock['seed'] != common.SEED
                or lock['images_per_prediction'] != 1 or lock['test_evaluations'] != 0):
            raise ValueError(f'The historical training references changed in {stage}.')
        with np.load(path, allow_pickle=False) as bank:
            if not np.array_equal(bank['ids'], data.train) or not np.array_equal(bank['view_slots'], slots):
                raise ValueError(f'Matched original training view slots changed in {stage}.')
            expected.append({key: bank[key] for key in bank.files if key not in ('ids', 'view_slots')})
        base_archives.append({'training_lock_sha256': sha256(stage / 'training-lock.json'), 'archive_sha256': sha256(path)})
    frozen = read_json(ridge.OUTPUT / 'results.json')
    if (frozen['training_lock_sha256'] != base_archives[-1]['training_lock_sha256']
            or frozen['candidates'][ANCHOR.stem]['ledger_sha256'] != sha256(ANCHOR) or frozen['seed'] != common.SEED
            or frozen['dataset'] != data.fingerprint or frozen['test_evaluations'] != 0 or frozen['images_per_prediction'] != 1):
        raise ValueError('The current single-RGB Depth Pro anchor changed.')
    stronger = expected[-1]['strong'].copy()
    for endpoint, recipe in enumerate(lock['selected']):
        corrected = common.transfer(expected[-1]['strong'], expected[-1]['moge3'], expected[-1][recipe['arm']], recipe['strength'])
        stronger[..., endpoint] = corrected[..., endpoint]
    return expected[0]['moge3'], stronger, base_archives


def matched_kernels(fit, query):
    center = fit.mean((0, 1))
    left = common.unit(fit.mean(1) - center)
    right = common.unit(query.reshape(-1, query.shape[-1]) - center)
    return paired_rgb.rgb_kernel(left, left), paired_rgb.rgb_kernel(right, left)


def forecasts(data, bank, fit, fit_slots, fit_full, held, held_slots, held_full):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('The one-image readout requires original training IDs and an isolated query.')
    (crop, _, parts), outline, moge = bank

    def take(x, function):
        return function(x[fit[:, None], fit_slots], x[held[:, None], held_slots])

    # Preserve the same addition order and dtype as the exact historical Depth Pro control.
    crop_gram, crop_cross = take(crop, matched_kernels)
    part_gram, part_cross = take(parts, matched_kernels)
    outline_gram, outline_cross = take(outline, depthpro.numeric_kernel)
    moge_gram, moge_cross = take(moge, depthpro.numeric_kernel)
    answers = {}
    for name in ARMS:
        full_gram, full_cross = matched_kernels(fit_full[name], held_full[name])
        gram = .5 * crop_gram + .25 * full_gram + .25 * part_gram + .4 * outline_gram + .3 * moge_gram
        cross = .5 * crop_cross + .25 * full_cross + .25 * part_cross + .4 * outline_cross + .3 * moge_cross
        values, _ = common.readout(gram, cross, np.log1p(data.targets[fit]))
        answers[name] = np.expm1(values.clip(0., 9.3)).reshape(*held_slots.shape, 2)
    return answers


def candidates(data, oof, strong, folds):
    truth = data.targets[data.train, None]
    references = {BASE: oof[BASE], 'strong-with-depthpro-energy': strong}
    records = [[], []]
    for name, (new, control) in DIFFERENCES.items():
        for strength in depthpro.STRENGTHS:
            designs = {}
            for key, values in references.items():
                candidate = common.transfer(values, oof[control], oof[new], strength)
                delta = (np.abs(candidate - truth) - np.abs(values - truth)).mean(1)
                effects = np.array([delta[part].mean(0) for part in folds])
                designs[key] = {'fold_delta': effects, 'fold_wins': (effects < 0.).sum(0),
                                'penalty': delta.mean(0) + .4 * effects.std(0), 'mae_delta': delta.mean(0)}
            for slot, outcomes in enumerate(records):
                allows = strength == 0. or all(x['fold_wins'][slot] >= depthpro.MIN_FOLD_WINS for x in designs.values())
                outcomes.append({'method': name, 'strength': strength, 'qualified': bool(allows),
                                 'worst_penalized_delta': max(float(x['penalty'][slot]) for x in designs.values()),
                                 'anchor_effects': {key: {'folds': a['fold_delta'][:, slot].tolist(),
                                                          'fold_wins': int(a['fold_wins'][slot]),
                                                          'mean_mae_delta': float(a['mae_delta'][slot])}
                                                    for key, a in designs.items()}})
    chosen = [min((row for row in part if row['qualified']), key=lambda p: p['worst_penalized_delta']) for part in records]
    return chosen, records


def run(stage):
    data = Development.load(common.PREPARED)
    bank, sources = depthpro.inputs(data)
    slots = depthpro.train_view_slots(data)
    train, train_meta = feature_split(data, 'train', data.train, slots, bank[0][1])
    expected, strong, proofs = matched_baselines(data, slots)
    lock_path = OUTPUT / 'training-lock.json'
    out_of_fold = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        result = {name: np.full_like(expected, np.nan) for name in ARMS}
        positions, identities = [], []
        for i, (fit, held) in enumerate(data.folds(common.SEED), 1):
            a, b = [np.searchsorted(data.train, group) for group in (fit, held)]
            one = forecasts(data, bank, fit, slots[a], {name: values[a] for name, values in train.items()},
                            held, slots[b], {name: values[b] for name, values in train.items()})
            for name, values in one.items():
                result[name][b] = values
            positions.append(b)
            identities.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'Native detail and upsampling control, original fold {i}/5.', flush=True)
        if any(not np.isfinite(value).all() for value in result.values()):
            raise ValueError('Missing original training OOF rows.')
        np.testing.assert_allclose(result[BASE], expected, atol=.001, rtol=2.e-6)
        choice, trials = candidates(data, result, strong, positions)
        truth = data.targets[data.train, None]
        measures = {name: np.abs(predicted - truth).mean((0, 1)).tolist() for name, predicted in result.items()}
        OUTPUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_of_fold, ids=data.train, slots=slots, strong=strong, **result)
        report = {'source_sha256': sha256(Path(__file__)), 'dataset': data.fingerprint, 'seed': common.SEED,
                  'images_per_prediction': 1, 'test_evaluations': 0, 'development_evaluations': 0,
                  'anchor_sha256': sha256(ANCHOR), 'train_feature_sha256': train_meta['archive_sha256'],
                  'actual_feature_sources': sources, 'past_reference_proof': proofs, 'folds': identities,
                  'historical_matched_replay_max_drift_ml_kcal': np.abs(result[BASE] - expected).max((0, 1)).tolist(),
                  'oof_predictions_sha256': sha256(out_of_fold), 'oof_mae_ml_kcal': measures,
                  'strong_oof_mae_ml_kcal': np.abs(strong - truth).mean((0, 1)).tolist(),
                  'training_view_count': slots.size, 'full_embedding_weight': .25, 'eligibility': 'At least four folds on both baselines',
                  'choices': choice, 'trials': trials, 'eligible_for_development': any(x['strength'] > 0 for x in choice)}
        atomic_json(lock_path, report)
        print(f'Native DINOv2 L folded errors {measures}; qualifies for development: {report["eligible_for_development"]}.', flush=True)
        return
    lock = read_json(lock_path)
    if (not lock['eligible_for_development'] or lock['train_feature_sha256'] != train_meta['archive_sha256']
            or lock['anchor_sha256'] != sha256(ANCHOR) or lock['oof_predictions_sha256'] != sha256(out_of_fold)
            or lock['source_sha256'] != sha256(Path(__file__))):
        raise ValueError('Evaluate only candidates locked and supported by both original training references.')
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    dev, dev_meta = feature_split(data, 'dev', data.val, dev_slots, bank[0][1])
    estimate = forecasts(data, bank, data.train, slots, train, data.val, dev_slots, dev)
    reference = open_ledger(ANCHOR, data)
    predicted = reference.copy()
    for i, option in enumerate(lock['choices']):
        if option['strength']:
            new, old = DIFFERENCES[option['method']]
            predicted[..., i] = common.transfer(reference, estimate[old], estimate[new], option['strength'])[..., i]
    ledger = OUTPUT / 'selected.csv'
    save_predictions(ledger, data, predicted, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), predicted)
    score = metrics(data, predicted, data.val)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'development_metadata': dev_meta, 'training_lock_sha256': sha256(lock_path),
                'locked': {'metrics': score, 'ledger_sha256': sha256(ledger), 'paired_delta': paired(data, reference, predicted)},
                'anchor': metrics(data, reference, data.val)})
    print(f'Native DINOv2-L locked development: {score["selection_score"]:.6%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
