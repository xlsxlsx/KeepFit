"""Test measured gram supervision from visually screened independent full-dish RGB."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_mesh_virtual as virtual
from .common import atomic_json, read_json, sha256
from .dinov2_rgb import MODEL_DIR, META_NAME, WIDTH, load_encoder
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_seed7_density_gate import DINO
from .metafood3d_v2_seed7_ecustfd_rgb import kernel
from .metafood3d_v2_seed7_geometry_gate import HEADS, REF_WEIGHT, SOURCE, train_ledger
from .metafood3d_v2_seed7_ordinal_exemplars import ANCHOR
from .metafood3d_v2_seed7_strong_geometry_gate import matched_rgb, train_rgb
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .vlm_food_benchmark_pilot import OUTPUT as FIXTURE, COMMIT


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-vlm-mass-v1'
MODES = ('raw', 'class-gated', 'mass-shuffled')
WEIGHTS = MODEL_DIR / META_NAME


@torch.inference_mode()
def inputs(data):
    stamp = read_json(DINO.with_suffix('.json'))
    fixture = FIXTURE / 'images.npz'
    meta = read_json(FIXTURE / 'manifest.json')
    src = stamp['inputs']
    if (stamp['sha256'] != sha256(DINO) or src['dataset'] != data.fingerprint or src['weights'] != sha256(WEIGHTS)
            or meta['dataset'] != data.fingerprint or meta['release_commit'] != COMMIT or meta['archive_sha256'] != sha256(fixture)
            or len(meta['specimens']) != 10 or len(meta['visually_excluded']) != 5 or meta['test_evaluations'] != 0):
        raise ValueError('A required frozen feature or visually screened independent input has changed.')
    with np.load(DINO, allow_pickle=False) as store:
        full = store['full'].reshape(len(data.objects), VIEWS, WIDTH)
    with np.load(fixture, allow_pickle=False) as store:
        rgb = store['rgb'][:, 0]
        grams = store['mass_g']
        classes = np.asarray([data.labels.index(name) for name in store['classes']])
        if (store['ids'].tolist() != [row['image_id'] for row in meta['specimens']]
                or not np.array_equal(grams, [row['mass_g'] for row in meta['specimens']])):
            raise ValueError('Independent mass labels changed in the verified image bundle.')
    model, _ = load_encoder(WEIGHTS, common.SEED)
    ext = np.concatenate([model(batch)[:, :WIDTH].numpy() for batch in torch.from_numpy(rgb).split(8)])
    return common.unit(full), (common.unit(ext), np.log1p(grams), classes), meta


def mass_fit(data, full, outside, mass, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Mass supervision must use disjoint whole training objects.')
    ext_features, ext_mass, ext_classes = outside
    center = full[fit].mean((0, 1))
    support = common.unit(full[fit].mean(1) - center)
    images = common.unit(full[query].reshape(-1, WIDTH) - center)
    ext = common.unit(ext_features - center)
    labels = np.log1p(mass[fit])
    intercept = labels.mean()
    fitting = kernel(support, support)
    fitting.flat[::len(fitting) + 1] += .25
    local = intercept + kernel(images, support) @ np.linalg.solve(fitting, labels - intercept)
    additional = np.concatenate((support, ext))
    penalty = np.repeat([.25, .5], [len(fit), len(ext)])
    domain = np.repeat([0., 1.], [len(fit), len(ext)])
    fitted = kernel(additional, additional) + np.diag(penalty) + .10 * np.outer(domain, domain)
    rng = np.random.default_rng(common.SEED)
    shuffled = ext_mass.copy()
    for cls in np.unique(ext_classes):
        subset = ext_classes == cls
        shuffled[subset] = rng.permutation(shuffled[subset])
    pairs = np.vstack((np.repeat(labels[:, None], 2, axis=1), np.stack((ext_mass, shuffled), axis=1)))
    assigned, scrambled = (intercept + kernel(images, additional) @ np.linalg.solve(fitted, pairs - intercept)).T
    similarity = images @ support.T
    votes = np.exp(12. * (similarity - similarity.max(1, keepdims=True)))
    relevant = np.isin(data.classes[fit], ext_classes)
    probability = votes[:, relevant].sum(1) / votes.sum(1)
    known = np.clip((probability - .25) / .50, 0., 1.)
    delta = (assigned - local).clip(-.5, .5)
    return {name: y.reshape(len(query), VIEWS) for name, y in zip(
        (*MODES, 'local-log-mass', 'external-support'),
        (delta, known * delta, (scrambled - local).clip(-.5, .5), local, probability), strict=True)}


def corrected(base, delta, strength):
    output = base.copy()
    if strength:
        output[..., 1] = np.expm1(np.log1p(base[..., 1]) + strength * delta).clip(0.)
    return output


def run():
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    full, outside, author = inputs(data)
    mass = training_mass(data)
    cropped, framed, rgb_files = matched_rgb(data)
    prior = virtual.OUTPUT / 'training-lock.json'
    lock = read_json(prior)
    published = read_json(virtual.OUTPUT / 'results.json')
    virtual_oof = virtual.OUTPUT / 'training-oof.npz'
    if (published['training_lock_sha256'] != sha256(prior)
            or published['candidates']['locked-virtual-transfer']['ledger_sha256'] != sha256(ANCHOR)
            or lock['training_oof_sha256'] != sha256(virtual_oof) or published['dataset'] != data.fingerprint
            or published['test_evaluations'] != 0 or published['seed'] != common.SEED):
        raise ValueError('The current locked reference or its training record changed.')
    with np.load(virtual_oof, allow_pickle=False) as bank:
        if not np.array_equal(bank['ids'], data.train):
            raise ValueError('The prior mesh adjustment is not in original OOF identity order.')
        add_mesh = (np.log1p(bank['virtual-scale']) - np.log1p(bank['matched-weight'])).clip(-.5, .5)
        add_mesh *= np.asarray(lock['oof_selected_strength'])
    geometry_lock = read_json(SOURCE / 'training-lock.json')
    left, right = (train_ledger(data, SOURCE / f'{name}-oof.csv') for name in HEADS)
    add_geo = (np.log1p(right) - np.log1p(left)).clip(-.5, .5) * REF_WEIGHT
    shape = (len(data.train), VIEWS)
    oof = {key: np.full(shape, np.nan) for key in (*MODES, 'local-log-mass', 'external-support')}
    anchor_oof = np.full((*shape, 2), np.nan)
    positions, folds = [], []
    for i, (fit, held) in enumerate(data.folds(common.SEED)):
        if (geometry_lock['folds'][i]['held_objects'] != held.tolist() or lock['folds'][i]['query_ids'] != held.tolist()):
            raise ValueError('Archived calibration sources use different whole-object training folds.')
        ids = np.searchsorted(data.train, held)
        rgb, params = train_rgb(data, cropped, framed, fit)
        anchor_oof[ids] = np.expm1(np.log1p(rgb[held]) + add_geo[ids] + add_mesh[ids]).clip(0.)
        for key, value in mass_fit(data, full, outside, mass, fit, held).items():
            oof[key][ids] = value
        positions.append(ids)
        folds.append({'fit': fit.tolist(), 'held': held.tolist(), 'proxy_anchor_params': params})
        print(f'Completed original training fold {i + 1}/5.', flush=True)
    if not np.isfinite(anchor_oof).all() or any(not np.isfinite(value).all() for value in oof.values()):
        raise ValueError('Incomplete matched mass fold predictions.')
    true_energy = data.targets[data.train, None, 1]
    true_mass = mass[data.train, None]
    old_e = np.abs(anchor_oof[..., 1] - true_energy)
    old_m = np.abs(np.expm1(oof['local-log-mass']) - true_mass).mean()
    choices, trials = {}, {}
    for name in MODES:
        rules = []
        for strength in common.STRENGTHS:
            new = corrected(anchor_oof, oof[name], strength)
            change = np.abs(new[..., 1] - true_energy) - old_e
            error = np.asarray([change[i].mean() for i in positions])
            mae_mass = np.abs(np.expm1(oof['local-log-mass'] + strength * oof[name]) - true_mass).mean()
            rank = float(error.mean() + .25 * error.std())
            rules.append({'strength': float(strength), 'oof': metrics(data, new, data.train), 'mae_g': float(mae_mass),
                          'energy_mae_change_by_fold_kcal': error.tolist(), 'adjusted_objective_kcal': rank,
                          'qualified': bool(rank < 0 and (error < 0).sum() >= 4 and mae_mass <= old_m)})
        trials[name] = rules
        choices[name] = min((row for row in rules if row['qualified']), default=rules[0], key=lambda row: row['adjusted_objective_kcal'])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    training_lock = OUTPUT / 'training-lock.json'
    atomic_json(training_lock, {'dataset': data.fingerprint, 'seed': common.SEED, 'inference_images_per_row': 1,
                'test_evaluations': 0, 'no_development_labels_used_for_training_or_selection': True,
                'source_sha256': sha256(Path(__file__)), 'anchor_sha256': sha256(ANCHOR),
                'external_photo_and_mass_sha256': author['archive_sha256'], 'author_revision': author['release_commit'],
                'rgb_oof_files': rgb_files, 'geometry_lock_sha256': sha256(SOURCE / 'training-lock.json'),
                'virtual_oof_sha256': sha256(virtual_oof), 'folds': folds, 'training_proxy_oof': metrics(data, anchor_oof, data.train),
                'unmodified_metafood_mass_mae_g': float(old_m), 'trial_rules': trials, 'choice': choices})
    incumbent = open_ledger(ANCHOR, data)
    estimates = mass_fit(data, full, outside, mass, data.train, data.val)
    report = {}
    for name, option in choices.items():
        forecast = corrected(incumbent, estimates[name], option['strength'])
        path = OUTPUT / f'{name}.csv'
        save_predictions(path, data, forecast, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), forecast)
        score = metrics(data, forecast, data.val)
        report[name] = {'rule': option, 'score': score, 'ledger_sha256': sha256(path), 'paired': paired(data, incumbent, forecast)}
        print(f'{name}: {score["selection_score"]:.6%}, transfer {option["strength"]}.', flush=True)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'seed': common.SEED, 'anchor': metrics(data, incumbent, data.val),
                'only_estimated_energy_changes': True, 'training_lock_sha256': sha256(training_lock),
                'test_evaluations': 0, 'inference_images_per_row': 1, 'candidates': report})


if __name__ == '__main__':
    run()
