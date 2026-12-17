"""Test seed-7 energy corrections routed solely through predicted specimen mass."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_depthpro_compare as comparison
from . import metafood3d_v2_seed7_depthpro_pilot as pilot
from . import metafood3d_v2_seed7_depthpro_ridge_replication as ridge
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-depthpro-mass-energy-v1'
ANCHOR = ridge.OUTPUT / 'locked-ridge-depthpro.csv'
REFERENCE = 'moge3'


def signed_reference(data, slots):
    folder = ridge.OUTPUT
    paths = {name: folder / name for name in ('experiment-plan.json', 'training-lock.json', 'training-oof.npz',
                                              'training-verification.json', 'results.json')}
    plan, lock, verify, results = (read_json(paths[name]) for name in ('experiment-plan.json', 'training-lock.json',
                                                                        'training-verification.json', 'results.json'))
    digests = {name: sha256(path) for name, path in paths.items()}
    anchor_hash = sha256(ANCHOR)
    if (not all(row['dataset'] == data.fingerprint and row['seed'] == 7 and row['test_evaluations'] == 0
                for row in (plan, lock, results)) or digests['experiment-plan.json'] != lock['plan_sha256']
            or digests['training-lock.json'] != results['training_lock_sha256']
            or digests['training-lock.json'] != verify['training_lock_sha256']
            or digests['training-oof.npz'] != lock['held_prediction_sha256'] or verify['test_evaluations'] != 0
            or verify['held_prediction_sha256'] != digests['training-oof.npz'] or verify['all_held_folds_replayed'] != 5
            or results['candidates'][ANCHOR.stem]['ledger_sha256'] != anchor_hash
            or not np.array_equal(plan['training_view_slots'], slots) or not np.array_equal(plan['objects'], data.train)):
        raise ValueError('The verified 26.850540% reference no longer matches the fixed original split.')
    v, energy = lock['selected']
    if v['strength'] != 0. or energy['strength'] != .125 or energy['arm'] != 'with-depthpro-geometry':
        raise ValueError('The prior energy-only transfer is different from the frozen experiment.')
    with np.load(paths['training-oof.npz'], allow_pickle=False) as archive:
        if not np.array_equal(archive['ids'], data.train) or not np.array_equal(archive['view_slots'], slots):
            raise ValueError('Archived strong predictions refer to nonmatching RGB identities.')
        strong = common.transfer(archive['strong'][..., 1], archive[REFERENCE][..., 1],
                                 archive[energy['arm']][..., 1], energy['strength'])
    if strong.shape != slots.shape or not np.isfinite(strong).all():
        raise ValueError('The parent strong OOF cache is incomplete.')
    return strong, {'parent_artifacts_sha256': digests, 'anchor_sha256': anchor_hash, 'prior_energy_recipe': energy}, results


def targets(data):
    mass = training_mass(data)[data.train].astype(np.float64)
    kcal = data.targets[data.train, 1].astype(np.float64)
    target = np.full((len(data.objects), 2), np.nan)
    target[data.train] = np.column_stack((mass, kcal / mass))
    if not np.isfinite(target[data.train]).all() or np.any(mass <= 0.) or np.any(kcal < 0.):
        raise ValueError('Recorded training grams and energy are not valid physical measurements.')
    return target


def fit_predict(data, bank, label, fit, fit_slots, fit_depth, query, query_slots, query_depth):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Mass and kcal/g labels must come solely from disjoint original training objects.')
    fit_base = bank[fit[:, None], fit_slots]
    query_base = bank[query[:, None], query_slots]
    fit_y = np.repeat(label[fit], fit_slots.shape[1], axis=0)
    dims = fit_base.shape[-1]
    d = pilot.fit_volume(fit_base.reshape(-1, dims), query_base.reshape(-1, dims), fit_y[:, 1]).reshape(query_slots.shape)
    estimates = {}
    for name, columns in ridge.ARMS.items():
        x = fit_base if columns is None else np.concatenate((fit_base, fit_depth[..., columns]), axis=-1)
        z = query_base if columns is None else np.concatenate((query_base, query_depth[..., columns]), axis=-1)
        width = x.shape[-1]
        estimates[name] = pilot.fit_volume(x.reshape(-1, width), z.reshape(-1, width), fit_y[:, 0]).reshape(query_slots.shape)
    return estimates, d


def choose(data, masses, density, strong, cohorts):
    pred = {name: values * density for name, values in masses.items()}
    truth = data.targets[data.train, None, 1]
    base = pred[REFERENCE]
    refs = {'matched-physical': base, 'strong-paired-ridge': strong}
    base_errors = {name: np.abs(value - truth).mean(1) for name, value in refs.items()}
    by_arm = []
    for name, amounts in pred.items():
        weights = (0.,) if name == REFERENCE else comparison.STRENGTHS[1:]
        for weight in weights:
            evidence = {}
            for key, initial in refs.items():
                corrected = common.transfer(initial, base, amounts, weight) if weight else initial
                change = np.abs(corrected - truth).mean(1) - base_errors[key]
                folds = np.array([change[rows].mean() for rows in cohorts])
                evidence[key] = {'mean_change_kcal': float(change.mean()), 'mae_kcal': float((base_errors[key] + change).mean()),
                                 'fold_change_kcal': folds.tolist(), 'fold_wins': int((folds < 0.).sum()),
                                 'penalized_change_kcal': float(change.mean() + .4 * folds.std())}
            eligible = weight == 0. or all(x['fold_wins'] >= comparison.MIN_FOLD_WINS and x['mean_change_kcal'] < 0.
                                            for x in evidence.values())
            by_arm.append({'arm': name, 'strength': weight, 'eligible': eligible, 'evidence': evidence,
                           'worst_penalized_mae_change_kcal': max(v['penalized_change_kcal'] for v in evidence.values())})
    best = min((x for x in by_arm if x['eligible']), key=lambda row: row['worst_penalized_mae_change_kcal'])
    return best, by_arm, pred


def run(args):
    data = Development.load(common.PREPARED)
    slots = comparison.train_view_slots(data)
    strong, signature, parent = signed_reference(data, slots)
    depth, source = comparison.read_features(data, 'train', data.train, slots)
    if source['plan_sha256'] != sha256(comparison.FEATURES / 'train-plan.json'):
        raise ValueError('Training Depth Pro descriptors differ from the signed input plan.')
    bank, moge = ridge.features(data)
    protocol = {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
                'source_sha256': sha256(Path(__file__)), 'predictor_source_sha256': sha256(Path(ridge.__file__)),
                'recorded_grams_workbook_sha256': read_json(data.root / 'dataset.json')['audit']['workbook_sha256'],
                'depthpro_training_archive_sha256': source['archive_sha256'], 'moge3_sha256': moge,
                'outline_sha256': sha256(common.FOREGROUND), 'n_original_training_objects': len(data.train),
                'n_training_images': slots.size, 'training_folds': 5, 'ridge_penalty': pilot.PENALTY, 'arms': ridge.ARMS,
                'target_quantities': ['recorded mass in grams', 'recorded kcal divided by recorded mass'],
                'shared_energy_density': 'same no-Depth-Pro ridge kcal/g for every arm',
                'energy_readout': 'predicted grams × shared predicted kcal per gram',
                'selection': 'for each strength, improve pooled MAE and at least four object folds on both matched and updated strong references',
                'strengths': list(comparison.STRENGTHS), 'unchanged_volume_by_design': True, **signature}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / 'experiment-plan.json'
    if args.stage == 'register':
        if plan_path.exists() and read_json(plan_path) != protocol:
            raise ValueError('The physical mass-first procedure is already locked to a different protocol.')
        atomic_json(plan_path, protocol)
        print(f'Registered {sha256(plan_path)}.', flush=True)
        return
    if read_json(plan_path) != protocol:
        raise ValueError('The prospective physical energy plan changed.')
    lock = out / 'training-lock.json'
    archive = out / 'training-oof.npz'
    label = targets(data)
    if args.stage == 'train':
        grams = {arm: np.full(slots.shape, np.nan) for arm in ridge.ARMS}
        density = np.full(slots.shape, np.nan)
        cohorts, scopes = [], []
        for i, (fit, held) in enumerate(data.folds(7), 1):
            a, b = (np.searchsorted(data.train, group) for group in (fit, held))
            prediction, d = fit_predict(data, bank, label, fit, slots[a], depth[a], held, slots[b], depth[b])
            for name, g in prediction.items():
                grams[name][b] = g
            density[b] = d
            cohorts.append(b)
            scopes.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
            print(f'Physical-energy fold {i}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in (*grams.values(), density)):
            raise ValueError('Physical readout is missing held original views.')
        chosen, grid, energy = choose(data, grams, density, strong, cohorts)
        np.savez_compressed(archive, ids=data.train, view_slots=slots, shared_kcal_per_gram=density,
                            strong_energy=strong, **{f'{kind}_{name}': x for kind, values in (('mass', grams), ('energy', energy))
                                                     for name, x in values.items()})
        gram_mae = {name: float(np.abs(x - label[data.train, None, 0]).mean()) for name, x in grams.items()}
        target_e = data.targets[data.train, None, 1]
        energy_mae = {name: float(np.abs(x - target_e).mean()) for name, x in {'strong': strong, **energy}.items()}
        atomic_json(lock, {'dataset': data.fingerprint, 'seed': 7, 'original_training_images': slots.size,
                           'plan_sha256': sha256(plan_path), 'held_predictions_sha256': sha256(archive), 'folds': scopes,
                           'test_evaluations': 0, 'development_evaluations': 0, 'mass_oof_mae_g': gram_mae,
                           'physical_energy_oof_mae_kcal': energy_mae,
                           'shared_no_pro_kcal_per_gram_mae': float(np.abs(density - label[data.train, None, 1]).mean()),
                           'training_grid': grid, 'selected': chosen, 'eligible_for_development': bool(chosen['strength'])})
        print(f'Train mass MAE {gram_mae}; energy MAE {energy_mae}; selected {chosen}.', flush=True)
        return
    resolved = read_json(lock)
    if (not resolved['eligible_for_development'] or resolved['plan_sha256'] != sha256(plan_path)
            or resolved['held_predictions_sha256'] != sha256(archive) or not resolved['selected']['strength']):
        raise ValueError('The physical energy branch failed or changed after its training-only gate.')
    validation_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    dev, dev_source = comparison.read_features(data, 'dev', data.val, validation_slots)
    if dev_source != parent['dev_features']:
        raise ValueError('Development descriptors differ from the independent ridge replay.')
    grams, density = fit_predict(data, bank, label, data.train, slots, depth, data.val, validation_slots, dev)
    chosen = resolved['selected']
    before, after = grams[REFERENCE] * density, grams[chosen['arm']] * density
    anchor = open_ledger(ANCHOR, data)
    result = anchor.copy()
    result[..., 1] = common.transfer(anchor[..., 1], before, after, chosen['strength'])
    raw = out / 'development-physical-components.npz'
    np.savez(raw, ids=data.val, view_slots=validation_slots, shared_kcal_per_gram=density,
             physical_control_mass=grams[REFERENCE], physical_pro_mass=grams[chosen['arm']])
    path = out / 'locked-physical-mass-energy.csv'
    save_predictions(path, data, result, data.val)
    if not np.array_equal(open_ledger(path, data), result):
        raise ValueError('The final ledger did not replay exactly.')
    atomic_json(out / 'results.json', {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
                'training_lock_sha256': sha256(lock), 'development_features_sha256': dev_source['archive_sha256'],
                'development_physical_components_sha256': sha256(raw), 'prediction_ledger_sha256': sha256(path),
                'reference': metrics(data, anchor, data.val), 'candidate': metrics(data, result, data.val),
                'paired': paired(data, anchor, result), 'selected': chosen})
    print(f'Development physical energy {metrics(data, result, data.val)["selection_score"]:.8%}.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('register', 'train', 'evaluate'), required=True)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
