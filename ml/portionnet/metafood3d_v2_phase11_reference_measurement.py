"""Evaluate optional gram or volume measurements as inputs to conditional food estimation."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from . import metafood3d_v2_mesh_scale_data as source
from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_phase7_scale_pairs as phase7
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase11-reference-measurement-v1')
FEATURE_MODELS = ('global-density', 'visual-class-density', 'visual-learned-density', 'visual-learned-rescale')
WEIGHTS = (0., .25, .5, .75, 1.)
SIGNS = (0., -.05, .05, -.10, .10, -.20, .20)
FLOOR = .01


def weights(data, ids):
    index = read_json(data.root / 'dataset.json')
    with ZipFile(source.verify_archive(index)) as archive:
        grams = source.archive_weights(archive, {'audit': index['audit'], 'objects': [data.objects[i] for i in ids]})
    if not np.isfinite(grams).all() or not (grams > 0).all():
        raise ValueError('Every optional mass measurement requires a verified positive value.')
    return grams.astype(np.float64), index['audit']['workbook_sha256']


def fold_reference(data):
    reference, slots, energy = tail.incumbent.updated_reference(data)
    path = phase7.OUTPUT / 'training-oof.npz'
    decision = read_json(phase7.OUTPUT / 'training-lock.json')
    if decision['oof_sha256'] != sha256(path) or decision['phase6_sha256'] != sha256(phase7.PARENT):
        raise ValueError('The archived Phase 6 original-RGB reference changed.')
    with np.load(path, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['ids'], data.train)
        np.testing.assert_array_equal(cache['slots'], slots)
        reference[..., 0] = tail.apply(reference[..., 0], cache['phase6'], phase7.PARENT_STRENGTH)
    aligned = reference[np.arange(len(slots))[:, None], slots].copy()
    aligned[..., 1] = energy
    return aligned, slots, sha256(path)


def density(data, visual, fit, held, grams, slots):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Only labelled original training specimens can fit mass or density.')
    volume, energy = data.targets[fit].astype(np.float64).T
    mass = grams[np.searchsorted(data.train, fit)]
    actual = np.log(np.column_stack((volume / mass, energy / mass, energy / volume, mass)).clip(FLOOR))
    gram, cross = common.visual_kernel(visual, fit, held)
    index = (np.arange(len(held))[:, None] * VIEWS + slots).ravel()
    selected = cross[index]
    classes, member = np.unique(data.classes[fit], return_inverse=True)
    model, _ = common.readout(gram, selected, actual)
    labels = np.eye(len(classes))[member]
    category = (selected @ np.linalg.solve(gram.astype(np.float64) + .14 * np.eye(len(fit)), labels)).argmax(1)
    simple_prior = np.stack([np.median(actual[member == i], axis=0) for i in range(len(classes))])
    return {'global-density': np.broadcast_to(np.median(actual, axis=0), model.shape).reshape(*slots.shape, -1),
            'visual-class-density': simple_prior[category].reshape(*slots.shape, -1),
            'visual-learned-density': model.reshape(*slots.shape, -1)}, classes[category].reshape(slots.shape)


def conditional(kind, anchor, observations, views):
    result = {}
    given = observations[:, None]
    for arm, values in views.items():
        if kind == 'mass':
            result[arm] = np.maximum(given[..., None] * np.exp(values[..., :2].clip(-6., 4.)), 0.)
        else:
            result[arm] = np.stack((np.broadcast_to(given, anchor.shape[:2]),
                                    given * np.exp(values[..., 2].clip(-6., 5.))), axis=-1)
    if kind == 'mass':
        predicted = np.exp(views['visual-learned-density'][..., 3].clip(-6., 9.))
        result['visual-learned-rescale'] = anchor * (given / predicted.clip(1.)).clip(.15, 6.)[..., None]
    else:
        calculated_energy = anchor[..., 1] * (given / anchor[..., 0].clip(1.)).clip(.15, 6.)
        result['visual-learned-rescale'] = np.stack((np.broadcast_to(given, anchor.shape[:2]), calculated_energy), axis=-1)
    return result


def mix(kind, anchor, other, choices):
    estimate = anchor.copy()
    for dim, rule in enumerate(choices):
        if kind == 'volume' and dim == 0:
            estimate[..., dim] = next(iter(other.values()))[..., 0]
            continue
        if rule['weight']:
            estimate[..., dim] = (1. - rule['weight']) * anchor[..., dim] + rule['weight'] * other[rule['model']][..., dim]
    return estimate


def select(kind, anchor, reference, targets, estimates, ids):
    possible = {sign: conditional(kind, anchor, reference * (1. + sign), estimates) for sign in SIGNS}
    target = targets[:, None]
    choices, trials = [], []
    for dim in (0, 1):
        if kind == 'volume' and dim == 0:
            choices.append({'model': 'declared-volume', 'weight': 1.})
            trials.append([])
            continue
        attempt = []
        base_error = np.abs(anchor[..., dim] - target[..., dim]).mean(1)
        for option in FEATURE_MODELS:
            for weight in WEIGHTS:
                by_noise = []
                for noise in SIGNS:
                    prediction = (1. - weight) * anchor[..., dim] + weight * possible[noise][option][..., dim]
                    by_noise.append(np.abs(prediction - target[..., dim]).mean(1) - base_error)
                diff = np.mean(by_noise, axis=0)
                folds = [float(diff[i].mean()) for i in ids]
                mean = float(diff.mean())
                attempt.append({'model': option, 'weight': weight, 'average_noise_change': mean,
                                'exact_change': float(by_noise[0].mean()), 'fold_changes': folds,
                                'fold_wins': sum(a < 0. for a in folds),
                                'eligible': weight == 0. or mean < 0 and sum(a < 0. for a in folds) >= 4})
        choices.append(min((x for x in attempt if x['eligible']), key=lambda x: x['average_noise_change']))
        trials.append(attempt)
    return choices, trials


def settings(value):
    return f'{round(100 * value):+d}%'


def plans(data, visual, measured_mass, anchor, slots):
    panel = {key: np.full((*slots.shape, 4), np.nan) for key in FEATURE_MODELS[:3]}
    inferred = np.full(slots.shape, -1, dtype=data.classes.dtype)
    folds = []
    for fit, held in data.folds(7):
        held_pos = np.searchsorted(data.train, held)
        estimates, predicted = density(data, visual, fit, held, measured_mass, slots[held_pos])
        for arm, values in estimates.items():
            panel[arm][held_pos] = values
        inferred[held_pos] = predicted
        folds.append(held_pos)
    if not all(np.isfinite(p).all() for p in panel.values()) or (inferred < 0).any():
        raise ValueError('A held original training object is missing its density forecasts.')
    target = data.targets[data.train].astype(np.float64)
    references = {'mass': measured_mass, 'volume': target[:, 0]}
    records = {name: select(name, anchor, values, target, panel, folds) for name, values in references.items()}
    return records, panel, float((inferred == data.classes[data.train, None]).mean())


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    visual, _, dino_sha = common.rgb_inputs(data)
    known_mass, workbook_sha = weights(data, data.train)
    anchor, slots, anchor_oof_sha = fold_reference(data)
    evidence = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'dino_sha256': dino_sha,
                'workbook_sha256': workbook_sha, 'base_oof_sha256': anchor_oof_sha, 'baseline_sha256': sha256(phase7.PARENT),
                'train_images_per_object': slots.shape[1], 'reference_measurement_offsets': list(SIGNS),
                'test_evaluations': 0, 'images_per_prediction': 1,
                'selection': 'Average exact and six fixed signed measurement errors; reduce MAE in at least four of five original training folds.'}
    path = OUTPUT / 'training-lock.json'
    archive = OUTPUT / 'training-density-oof.npz'
    if stage == 'train':
        if path.exists():
            raise FileExistsError(path)
        records, predictions, accuracy = plans(data, visual, known_mass, anchor, slots)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        np.savez(archive, ids=data.train, slots=slots, **predictions)
        atomic_json(path, {**evidence, 'archive_sha256': sha256(archive), 'records': records,
                           'OOF_class_accuracy': accuracy, 'n_original_training_objects': len(data.train), 'development_evaluations': 0})
        print({name: x[0] for name, x in records.items()}, flush=True)
        return
    lock = read_json(path)
    if any(lock[k] != v for k, v in evidence.items()) or lock['archive_sha256'] != sha256(archive):
        raise ValueError('Only the frozen measurement-conditional model may score the fixed development images.')
    base = open_ledger(phase7.PARENT, data)
    views = np.broadcast_to(np.arange(VIEWS), base.shape[:2])
    inferred, labels = density(data, visual, data.train, data.val, known_mass, views)
    declared_mass, check = weights(data, data.val)
    if check != workbook_sha:
        raise ValueError('The measured inputs must come from the same verified label revision.')
    references = {'mass': declared_mass, 'volume': data.targets[data.val, 0].astype(np.float64)}
    report = {}
    for kind, measurement in references.items():
        rules = lock['records'][kind][0]
        table = {}
        for value in SIGNS:
            comparison = conditional(kind, base, measurement * (1. + value), inferred)
            updated = mix(kind, base, comparison, rules)
            filename = OUTPUT / f'{kind}-{settings(value)}.csv'
            if filename.exists():
                raise FileExistsError(filename)
            save_predictions(filename, data, updated, data.val)
            np.testing.assert_array_equal(open_ledger(filename, data), updated)
            table[settings(value)] = {'metrics': metrics(data, updated, data.val),
                                       'vs_rgb_only': paired(data, base, updated), 'ledger_sha256': sha256(filename)}
            if value == 0.:
                table[settings(value)]['conditional_controls'] = {name: metrics(data, x, data.val) for name, x in comparison.items()}
        report[kind] = {'rules': rules, 'measurement_conditions': table}
    atomic_json(OUTPUT / 'results.json', {'source_sha256': sha256(__file__), 'training_lock_sha256': sha256(path),
                  'rgb_only': metrics(data, base, data.val), 'declared_quantity_results': report,
                  'visual_class_accuracy': float((labels == data.classes[data.val, None]).mean()),
                  'objects': len(data.val), 'images_per_condition': len(data.val) * VIEWS, 'test_evaluations': 0})
    print({name: {level: (row['metrics']['volume_mae_ml'], row['metrics']['energy_mae_kcal'])
                 for level, row in x['measurement_conditions'].items()} for name, x in report.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
