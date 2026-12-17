"""Transfer an allometric slope from measured RGB-D portions to one-RGB estimates."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape_surface as previous
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge_features import FEATURE_NAMES
from .metafood3d_v2_seed7_moge3_dense_compare import DENSE, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .nutrition5k_item_geometry_data import OUT as NUTRI_DEPTH, REGION_MANIFEST


OUTPUT = common.ROOT / 'metafood3d-v2-phase4-support-depth-v1'
ARMS = ('anchor-kernel', 'native-slope', 'external-slope', 'area-only', 'geometric-product')
CHANNELS = ('projected-axial', 'projected-short', 'visible-relative')
WEIGHTS = (0., .125, .25, .5, .75, 1.)


def for_external():
    audit_path = NUTRI_DEPTH / 'geometry-audit.json'
    features_path = NUTRI_DEPTH / 'geometry-descriptors.npz'
    audit = read_json(audit_path)
    manifest = read_json(REGION_MANIFEST)
    if (audit['geometry_descriptors_sha256'] != sha256(features_path)
            or audit['source_region_manifest_sha256'] != sha256(REGION_MANIFEST)
            or audit['source_region_fingerprint'] != manifest['fingerprint']
            or audit['weight_labels_used_to_estimate_or_screen']):
        raise ValueError('External optical-depth audited inputs changed.')
    with np.load(features_path, allow_pickle=False) as archive:
        ids = [row['sample_id'] for row in manifest['rows']]
        np.testing.assert_array_equal(archive['sample_ids'], ids)
        is_train = np.array([row['split'] == 'train' for row in manifest['rows']])
        use = archive['eligible'] & is_train
        area = archive['rgb_control'][use, 0]
        thickness = archive['geometry'][use, 5]
    rows = [row for row, keep in zip(manifest['rows'], use, strict=True) if keep]
    classes = np.array([row['class_key'] for row in rows])
    days = np.array([row['date_group'] for row in rows])
    x = np.log(np.column_stack((area, thickness)).astype(np.float64).clip(1.e-4))
    y = np.log(np.asarray([row['weight_g'] for row in rows]))

    def decompose(selected):
        z, response = x[selected].copy(), y[selected].copy()
        names = classes[selected]
        for name in np.unique(names):
            take = names == name
            z[take] -= z[take].mean(0)
            response[take] -= response[take].mean()
        # The classical volume law is a weak prior; fit optical exponents directly in log units.
        ridge = np.eye(2) * 2.
        return np.linalg.solve(z.T @ z + ridge, z.T @ response + ridge @ np.ones(2)).clip(0., 2.)

    fitted = decompose(np.ones(len(y), bool))
    left_days = [decompose(days != day).tolist() for day in np.unique(days)]
    proof = {'source_hashes': {str(p): sha256(p) for p in (audit_path, features_path, REGION_MANIFEST)},
             'training_ingredient_ids': [row['sample_id'] for row in rows], 'classes': sorted(set(classes)),
             'day_groups': sorted(set(days)), 'number_over_187g': int((np.exp(y) >= 187.).sum()),
             'measured_depth_used_at_inference': False, 'slope': fitted.tolist(), 'leave_day_out_slopes': left_days}
    return fitted, proof


def features(source_rgb, outline, geometry):
    names = {name: i for i, name in enumerate(FEATURE_NAMES)}
    a = geometry[..., names['log_projected_area_m2']]
    z = geometry[..., names['depth_log_span']]
    return source_rgb, outline, geometry, {
        'projected-axial': np.stack((a, z), axis=-1),
        'projected-short': np.stack((a, geometry[..., names['pca_log_short']]), axis=-1),
        'visible-relative': np.stack((outline[..., 0], z - geometry[..., names['depth_log_p50']]), axis=-1),
    }


def readout(gram, cross, f, q, labels, external):
    center = np.median(f, axis=(0, 1))
    low, high = np.quantile(f, (.01, .99), axis=(0, 1))
    lo, hi = low - .7, high + .7
    fit = f.clip(lo, hi) - center
    ask = q.clip(lo, hi).reshape(-1, 2) - center
    x = np.median(fit, axis=1)
    nuisance = fit - fit.mean(1, keepdims=True)
    covariance = np.einsum('nvi,nvj->ij', nuisance, nuisance) / VIEWS
    kernel = gram.astype(np.float64)
    kernel.flat[::len(kernel) + 1] += common.PENALTY
    middle = labels.mean(0)
    center_x = x.mean(0)
    x, ask = x - center_x, ask - center_x
    inverse = np.linalg.solve(kernel, np.column_stack((x, labels - middle)))
    p = x.T @ inverse[:, :2] + .4 * covariance + np.eye(2)
    target = x.T @ inverse[:, 2:]
    known = np.linalg.solve(p, target).clip(0., 2.)
    options = {
        'native-slope': known,
        'external-slope': np.linalg.solve(p + 4. * np.eye(2), target + 4. * external[:, None]).clip(0., 2.),
        'area-only': np.stack((known[0], np.zeros(2))),
        'geometric-product': np.ones((2, 2)),
    }
    direct = middle + cross @ inverse[:, 2:]
    remainder = ask - cross @ inverse[:, :2]
    vals = {'anchor-kernel': direct, **{name: direct + remainder @ beta for name, beta in options.items()}}
    return ({name: np.expm1(value.clip(0., 9.3)).reshape(len(q), VIEWS, 2) for name, value in vals.items()},
            {name: beta.tolist() for name, beta in options.items()})


def forecast(data, bank, fit, held, extra):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('A model may only fit original training specimens.')
    rgb, outline, geometry, groups = bank
    gram, cross = common.visual_kernel(rgb, fit, held)
    for value, weight in ((outline, .4), (geometry, common.GEO_WEIGHT)):
        g, c = common.physical_kernel(value, fit, held)
        gram += weight * g
        cross += weight * c
    labels = np.log1p(data.targets[fit].astype(np.float64))
    return {name: readout(gram, cross, x[fit], x[held], labels, extra) for name, x in groups.items()}


def gate(data, archive, strong, slots, energy):
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    y = data.targets[data.train, None]
    selection, grids = [], []
    idx = np.arange(len(data.train))[:, None], slots
    for endpoint in (0, 1):
        tested = []
        for channel in CHANNELS:
            base = archive[f'{channel}:native-slope'][..., endpoint]
            for name in ('external-slope', 'area-only', 'geometric-product'):
                arm = archive[f'{channel}:{name}'][..., endpoint]
                for s in WEIGHTS:
                    evidence = {}
                    refs = {'matched': (base, base, arm), 'strong': (strong[..., endpoint], base, arm)}
                    if endpoint == 1:
                        refs['energy_exact_views'] = energy, base[idx], arm[idx]
                    for key, (reference, control, proposal) in refs.items():
                        adjusted = common.transfer(reference, control, proposal, s) if s else reference
                        change = (np.abs(adjusted - y[..., endpoint]) - np.abs(reference - y[..., endpoint])).mean(1)
                        folds = [float(change[group].mean()) for group in groups]
                        evidence[key] = {'mean_change': float(change.mean()), 'wins': sum(x < 0. for x in folds), 'folds': folds}
                    accepted = s == 0. or all(x['mean_change'] < 0. and x['wins'] >= 4 for x in evidence.values())
                    tested.append({'channel': channel, 'group': name, 'strength': s, 'accepted': accepted, 'evidence': evidence,
                                   'worst_change': max(x['mean_change'] for x in evidence.values())})
        # An analytical comparison can pass the gate while the external prior is unhelpful.
        selection.append(min((x for x in tested if x['accepted']), key=lambda x: x['worst_change']))
        grids.append(tested)
    return selection, grids


def run(args):
    data = Development.load(common.PREPARED)
    rgb, outline, rgb_proof = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(DENSE, data, WEIGHT_SHA256)
    bank = features(rgb, outline, geometry)
    extra, external = for_external()
    strong, slots, energy = previous.updated_reference(data)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'source': sha256(__file__), 'test_evaluations': 0,
            'images_per_prediction': 1, 'rgb_sha256': rgb_proof, 'moge_sha256': stamp['features_sha256'],
            'anchor_sha256': sha256(previous.PARENT), 'external': external}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan_path, lock, oof = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock.exists() or oof.exists():
            raise FileExistsError(lock)
        atomic_json(plan_path, plan)
        estimates = {f'{group}:{arm}': np.full((len(data.train), VIEWS, 2), np.nan) for group in CHANNELS for arm in ARMS}
        folds = []
        for fit, held in data.folds(common.SEED):
            answer = forecast(data, bank, fit, held, extra)
            positions = np.searchsorted(data.train, held)
            for channel, (parts, _) in answer.items():
                for key in parts:
                    estimates[f'{channel}:{key}'][positions] = parts[key]
            folds.append({'fit': fit.tolist(), 'held': held.tolist(), 'coefficients': {k: v[1] for k, v in answer.items()}})
            print(f'External optical-depth fold {len(folds)}/5.', flush=True)
        if not all(np.isfinite(p).all() for p in estimates.values()):
            raise ValueError('Incomplete grouped predictions.')
        chosen, tests = gate(data, estimates, strong, slots, energy)
        np.savez_compressed(oof, ids=data.train, frames=data.view_indices[data.train], **estimates)
        atomic_json(lock, {'choices': chosen, 'tests': tests, 'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(oof),
                           'folds': folds, 'development_evaluations': 0, 'test_evaluations': 0,
                           'scores': {k: metrics(data, p, data.train) for k, p in estimates.items()}})
        print('Locked:', [(x['group'], x['strength']) for x in chosen], flush=True)
        return
    signed = read_json(lock)
    if (read_json(plan_path) != plan or signed['plan_sha256'] != sha256(plan_path)
            or signed['oof_sha256'] != sha256(oof)):
        raise ValueError('The training plan or OOF result changed.')
    if not any(item['strength'] for item in signed['choices']):
        print('Zero transfer weights. Development labels unopened.', flush=True)
        return
    result = output / 'results.json'
    if result.exists():
        raise FileExistsError(result)
    values = forecast(data, bank, data.train, data.val, extra)
    anchor = open_ledger(previous.PARENT, data)
    candidate = anchor.copy()
    for endpoint, choice in enumerate(signed['choices']):
        if choice['strength']:
            arms = values[choice['channel']][0]
            candidate[..., endpoint] = common.transfer(anchor[..., endpoint], arms['native-slope'][..., endpoint],
                                                        arms[choice['group']][..., endpoint], choice['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
    record = {'anchor': metrics(data, anchor, data.val), 'metrics': metrics(data, candidate, data.val),
              'paired': paired(data, anchor, candidate), 'lock_sha256': sha256(lock), 'ledger_sha256': sha256(ledger),
              'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(result, record)
    print(f"Locked original development score {record['metrics']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
