"""Replay the physical energy study and evaluate its four-fold positive gate."""

import argparse

import numpy as np

from . import metafood3d_v2_seed7_depthpro_mass_energy as study
from .common import atomic_json, read_json, sha256


def reference_transfer(anchor, control, candidate, strength):
    difference = np.clip(np.log1p(candidate) - np.log1p(control), -.5, .5)
    return np.expm1((np.log1p(anchor) + difference * strength).clip(0.)) if strength else anchor


def independent_ridge(x, y, held, penalty):
    moments = np.mean(x, axis=0)
    scale = np.sqrt(np.mean((x - moments) ** 2, axis=0)).clip(.04)
    x_train = ((x - moments) / scale).clip(-5., 5.)
    x_held = ((held - moments) / scale).clip(-5., 5.)
    response = np.log1p(y)
    mean = response.mean()
    covariance = x_train.T @ x_train
    covariance.flat[::len(covariance) + 1] += penalty * len(x_train)
    beta = np.linalg.solve(covariance, x_train.T @ (response - mean))
    return np.expm1((mean + x_held @ beta).clip(0., 9.3))


def verify_training(data, slots, depth, bank, labels, strong, signed, plan, folder):
    package = folder / 'training-oof.npz'
    with np.load(package, allow_pickle=False) as saved:
        snapshot = {key: saved[key] for key in saved.files}
    np.testing.assert_array_equal(snapshot['ids'], data.train)
    np.testing.assert_array_equal(snapshot['view_slots'], slots)
    np.testing.assert_array_equal(snapshot['strong_energy'], strong)
    distance = {}
    groups = []
    arms = plan['arms']
    seen = set()
    for proof, (fit, held) in zip(signed['folds'], data.folds(7), strict=True):
        assert proof['fit_ids'] == fit.tolist() and proof['held_ids'] == held.tolist()
        assert not set(fit) & set(held) and not seen & set(held)
        seen.update(held)
        i, j = (np.searchsorted(data.train, rows) for rows in (fit, held))
        groups.append(j)
        a, b = bank[fit[:, None], slots[i]], bank[held[:, None], slots[j]]
        for name, fields in {'density': None, **arms}.items():
            p, q = (np.concatenate((a, depth[i][..., fields]), -1), np.concatenate((b, depth[j][..., fields]), -1)) if fields is not None else (a, b)
            dims = p.shape[-1]
            endpoint = 1 if name == 'density' else 0
            y = np.repeat(labels[fit, endpoint], slots.shape[1])
            pred = independent_ridge(p.reshape(-1, dims), y, q.reshape(-1, dims), plan['ridge_penalty']).reshape(slots[j].shape)
            key = 'shared_kcal_per_gram' if name == 'density' else f'mass_{name}'
            drift = float(np.max(np.abs(pred - snapshot[key][j])))
            distance[name] = max(drift, distance.get(name, 0.))
            assert drift < 1.e-11
    assert seen == set(data.train)
    truth = data.targets[data.train, None, 1]
    control = snapshot[f'energy_{study.REFERENCE}']
    density = snapshot['shared_kcal_per_gram']
    ma = labels[data.train, None, 0]
    for key in arms:
        np.testing.assert_array_equal(snapshot[f'energy_{key}'], snapshot[f'mass_{key}'] * density)
        np.testing.assert_allclose(np.abs(snapshot[f'mass_{key}'] - ma).mean(), signed['mass_oof_mae_g'][key], rtol=0., atol=1.e-10)
        np.testing.assert_allclose(np.abs(snapshot[f'energy_{key}'] - truth).mean(), signed['physical_energy_oof_mae_kcal'][key], rtol=0., atol=1.e-10)
    for row in signed['training_grid']:
        candidate = snapshot[f'energy_{row["arm"]}']
        wins_or_not = []
        for name, base in (('matched-physical', control), ('strong-paired-ridge', strong)):
            after = reference_transfer(base, control, candidate, row['strength'])
            change = (np.abs(after - truth) - np.abs(base - truth)).mean(1)
            stats = row['evidence'][name]
            fold = [float(change[j].mean()) for j in groups]
            wins = sum(value < 0. for value in fold)
            np.testing.assert_allclose(fold, stats['fold_change_kcal'], rtol=0., atol=1.e-10)
            assert abs(change.mean() - stats['mean_change_kcal']) < 1.e-10 and wins == stats['fold_wins']
            wins_or_not.append(wins >= study.comparison.MIN_FOLD_WINS and change.mean() < 0.)
        assert row['eligible'] == (row['strength'] == 0. or all(wins_or_not))
    return {'independent_ridge_max_abs': distance, 'source_identities_replayed': slots.size,
            'matched_physical_factorization_replayed': True, 'grouped_folds_verified': len(groups),
            'grid_replayed': len(signed['training_grid']), 'test_evaluations': 0, 'development_evaluations': 0}


def evaluate(data, slots, depth, bank, labels, parent, locked, lock_path, folder):
    if not locked['chosen']['strength']:
        return
    dev_slots = np.tile(np.arange(study.VIEWS), (len(data.val), 1))
    dev, stamp = study.comparison.read_features(data, 'dev', data.val, dev_slots)
    if stamp != parent['dev_features']:
        raise ValueError('Independent development features differ from the signed previous run.')
    masses, density = study.fit_predict(data, bank, labels, data.train, slots, depth, data.val, dev_slots, dev)
    anchor = study.open_ledger(study.ANCHOR, data)
    recipe = locked['chosen']
    control = masses[study.REFERENCE] * density
    proposed = masses[recipe['arm']] * density
    prediction = anchor.copy()
    prediction[..., 1] = reference_transfer(anchor[..., 1], control, proposed, recipe['strength'])
    content = folder / 'positive-gate-dev-components.npz'
    np.savez(content, ids=data.val, view_slots=dev_slots, shared_kcal_per_gram=density, control_mass=masses[study.REFERENCE],
             pro_mass=masses[recipe['arm']])
    path = folder / 'positive-gate-mass-energy.csv'
    study.save_predictions(path, data, prediction, data.val)
    replayed = study.open_ledger(path, data)
    np.testing.assert_array_equal(replayed, prediction)
    output = {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
              'training_rule_sha256': sha256(lock_path), 'development_feature_archive_sha256': stamp['archive_sha256'],
              'development_components_sha256': sha256(content), 'prediction_ledger_sha256': sha256(path),
              'incumbent': study.metrics(data, anchor, data.val), 'candidate': study.metrics(data, replayed, data.val),
              'paired_vs_incumbent': study.paired(data, anchor, replayed), 'chosen': recipe}
    atomic_json(folder / 'positive-gate-results.json', output)
    print(f'Stated four-fold positive gate, development composite {output["candidate"]["selection_score"]:.8%}.', flush=True)


def run(stage):
    folder = study.OUTPUT
    plan_path = folder / 'experiment-plan.json'
    lock_path = folder / 'training-lock.json'
    cached = folder / 'training-oof.npz'
    signed, plan = read_json(lock_path), read_json(plan_path)
    data = study.Development.load(study.common.PREPARED)
    if (signed['plan_sha256'] != sha256(plan_path) or signed['held_predictions_sha256'] != sha256(cached)
            or plan['dataset'] != data.fingerprint or plan['seed'] != 7 or plan['source_sha256'] != sha256(study.__file__)):
        raise ValueError('The registered training artifacts do not match the mass-first study.')
    slots = study.comparison.train_view_slots(data)
    strong, signature, parent = study.signed_reference(data, slots)
    depth, sidecar = study.comparison.read_features(data, 'train', data.train, slots)
    bank, moge_hash = study.ridge.features(data)
    if (signature['anchor_sha256'] != plan['anchor_sha256'] or sidecar['archive_sha256'] != plan['depthpro_training_archive_sha256']
            or moge_hash != plan['moge3_sha256']):
        raise ValueError('The source controls no longer match the trained comparison.')
    labels = study.targets(data)
    rule_path = folder / 'positive-gate-lock.json'
    if stage == 'verify-and-lock':
        verification = verify_training(data, slots, depth, bank, labels, strong, signed, plan, folder)
        pool = [row for row in signed['training_grid'] if row['eligible']]
        chosen = min(pool, key=lambda row: max(x['mean_change_kcal'] for x in row['evidence'].values()))
        required = {'dataset': data.fingerprint, 'seed': 7, 'images_per_prediction': 1, 'test_evaluations': 0,
                    'development_evaluations': 0, 'training_lock_sha256': sha256(lock_path), 'source_sha256': sha256(__file__),
                    'rule': 'requested four of five and improvement pooled on both references; minimize the worse pooled change',
                    'choice_timing': 'after training output and before any development predictions from this branch',
                    'original_variance_penalized_choice': signed['selected'], 'chosen': chosen, 'verification': verification}
        if rule_path.exists() and read_json(rule_path) != required:
            raise ValueError('The positive-gate decision already exists with different contents.')
        atomic_json(rule_path, required)
        print(f'Signed before development {sha256(rule_path)}, selected {chosen}.', flush=True)
        return
    locked = read_json(rule_path)
    if locked['training_lock_sha256'] != sha256(lock_path) or locked['source_sha256'] != sha256(__file__):
        raise ValueError('The positive decision changed after independent verification.')
    evaluate(data, slots, depth, bank, labels, parent, locked, rule_path, folder)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('verify-and-lock', 'evaluate'))
    run(p.parse_args().stage)
