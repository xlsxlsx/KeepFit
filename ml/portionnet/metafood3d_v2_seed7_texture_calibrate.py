"""Test whether native RGB texture adds measurable mass information to a matched model."""

import argparse
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_mass_density import OUTPUT as BANKS, ROOT, SEED
from .metafood3d_v2_seed7_mass_density_calibrate import PHYSICAL, inputs
from .metafood3d_v2_seed7_texture_proxies import CALIBERS, OUTPUT
from .metafood3d_v2_under30 import Development, OUTPUT as UNDER30, VIEWS, foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


ANCHOR = ROOT / 'metafood3d-v2-seed7-ecustfd-density-v1/metaf-direct.csv'
FAMILIES = ('common', 'lobes', 'texture224', 'texture336')
PENALTIES = (.035, .35)
STRENGTHS = (.25, .50, .75)
MAX_DELTA = .50
AGREEMENT_BAND = .40
MINIMUM_FOLD_WINS = 4
LARGE_MASS = 187.
LOBES_END = 13


def descriptions(data, output):
    path = output / 'descriptors.npz'
    stamp = read_json(output / 'descriptors.json')
    if (stamp['seed'] != SEED or stamp['dataset'] != data.fingerprint or stamp['sha256'] != sha256(path)
            or stamp['test_evaluations'] != 0 or stamp['images_per_prediction'] != 1):
        raise ValueError('Texture input provenance differs from the original seed-7 RGB data.')
    with np.load(path, allow_pickle=False) as cache:
        if (not np.array_equal(cache['indices'], data.view_indices) or not np.array_equal(cache['train_ids'], data.train)
                or not np.array_equal(cache['dev_ids'], data.val) or cache['pair_pixels'].tolist() != list(CALIBERS)):
            raise ValueError('The single-image texture identities or bandwidth controls changed.')
        value = cache['values'].astype(np.float64)
    if (value.shape != (len(data.objects), VIEWS, 2, 51) or not np.isfinite(value).all()
            or not np.array_equal(value[:, :, 0, :LOBES_END], value[:, :, 1, :LOBES_END])):
        raise ValueError('Missing or inconsistent same-image silhouette and texture descriptors.')
    return value, stamp


def posterior(logits):
    exponent = np.exp(logits - logits.max(-1, keepdims=True))
    return exponent / exponent.sum(-1, keepdims=True)


def base_features(logs, classes, outline):
    signals = np.stack((logs[..., 0], logs[..., 2], logs[..., 4] - logs[..., 2], logs[..., 1] - logs[..., 4]), -1)
    return np.concatenate((signals, posterior(classes), outline[..., :16]), -1)


def channels(common, detail, family):
    if family == 'common':
        return common
    if family == 'lobes':
        return np.concatenate((common, detail[..., 0, :LOBES_END]), -1)
    band = 0 if family == 'texture224' else 1
    return np.concatenate((common, detail[..., band, :]), -1)


def normalize(raw, center, spread):
    value = ((raw.reshape(-1, raw.shape[-1]) - center) / spread).clip(-5., 5.)
    return np.column_stack((np.ones(len(value)), value, .25 * value ** 2))


def fit_model(raw, target, penalty):
    flat = raw.reshape(-1, raw.shape[-1])
    center = np.median(flat, axis=0)
    spread = np.maximum(flat.std(0), .025)
    x = normalize(raw, center, spread)
    y = target.ravel().clip(-1.4, 1.4)
    eye = np.eye(x.shape[1]) * (len(y) * penalty)
    eye[0, 0] *= .01
    coefficient = np.zeros(x.shape[1], dtype=np.float64)
    for _ in range(9):
        weight = .25 / np.maximum(.25, np.abs(y - x @ coefficient))
        weighted = x.T * weight
        coefficient = np.linalg.solve(weighted @ x + eye, weighted @ y)
    return center, spread, coefficient


def corrections(model, raw):
    center, spread, coefficient = model
    return (normalize(raw, center, spread) @ coefficient).reshape(raw.shape[:2]).clip(-MAX_DELTA, MAX_DELTA)


def training(data, detail, common, logs, mass):
    actual = mass[data.train]
    observed = np.exp(logs[..., 2])
    target = np.log(actual[:, None]) - logs[..., 2]
    errors = np.abs(observed - actual[:, None])
    changes = {(surface, penalty): np.full_like(target, np.nan) for surface in FAMILIES for penalty in PENALTIES}
    folds = data.folds(SEED)
    for index, (fit, held) in enumerate(folds, 1):
        fi, hi = np.searchsorted(data.train, fit), np.searchsorted(data.train, held)
        if np.intersect1d(fit, held).size or not np.array_equal(data.train[fi], fit) or not np.array_equal(data.train[hi], held):
            raise ValueError('Texture crossfit training and validation objects are not isolated.')
        for surface, penalty in changes:
            model = fit_model(channels(common[fi], detail[fit], surface), target[fi], penalty)
            changes[(surface, penalty)][hi] = corrections(model, channels(common[hi], detail[held], surface))
        print(f'Compared mass descriptors on original object fold {index}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in changes.values()):
        raise ValueError('Texture correction OOF coverage is incomplete.')
    rows = [{'recipe': ['none', 0., 0.], 'mass_mae': float(errors.mean()),
             'large_mass_mae': float(errors[actual >= LARGE_MASS].mean()), 'objective': float(errors.mean()), 'fold_delta': [0.] * 5}]
    for (surface, penalty), estimates in changes.items():
        for strength in STRENGTHS:
            error = np.abs(observed * np.exp(strength * estimates) - actual[:, None])
            deltas = [(error - errors)[np.searchsorted(data.train, held)].mean() for _, held in folds]
            rows.append({'recipe': [surface, penalty, strength], 'mass_mae': float(error.mean()),
                         'large_mass_mae': float(error[actual >= LARGE_MASS].mean()), 'fold_delta': deltas,
                         'objective': float(error.mean() + .4 * np.std(deltas))})
    selected = {surface: min([row for row in rows if row['recipe'][0] == surface], key=lambda x: x['objective'])
                for surface in ('none', *FAMILIES)}
    low = selected['texture224']
    native = selected['texture336']
    winner = min(selected.values(), key=lambda x: x['objective'])
    native_folds = np.asarray(native['fold_delta']) - np.asarray(low['fold_delta'])
    deploy = winner['recipe'][0] == 'texture336' and np.count_nonzero(native_folds < 0.) >= MINIMUM_FOLD_WINS
    return selected, winner, bool(deploy), rows, changes


def infer(data, detail, train_common, dev_common, train_logs, dev_logs, weights, rows):
    fit = np.log(weights[data.train, None]) - train_logs[..., 2]
    values = {}
    for label, row in rows.items():
        if label == 'none':
            values[label] = np.exp(dev_logs[..., [0, 4]]).mean(0)
            continue
        surface, penalty, strength = row['recipe']
        model = fit_model(channels(train_common, detail[data.train], surface), fit, penalty)
        shifts = np.stack([corrections(model, channels(context, detail[data.val], surface)) for context in dev_common])
        volume, energy = np.exp(dev_logs[..., 0]).mean(0), np.exp(dev_logs[..., 4] + strength * shifts).mean(0)
        values[label] = np.stack((volume, energy), -1)
    return values


def run(args):
    data = Development.load(PREPARED)
    detail, signed = descriptions(data, args.output)
    logits, dev_logits, logs, dev_logs, _, physical = inputs(data, args.banks, args.physical)
    outline = foreground_cache(data, UNDER30).astype(np.float64)
    mass = training_mass(data).astype(np.float64)
    train_common = base_features(logs, logits[2], outline[data.train])
    dev_common = [base_features(physical_logs, semantic, outline[data.val]) for physical_logs, semantic in zip(dev_logs, dev_logits[2], strict=True)]
    anchor_meta = read_json(args.anchor.with_name('results.json'))
    anchor_sha = sha256(args.anchor)
    if (anchor_meta['dataset'] != data.fingerprint or anchor_meta['seed'] != SEED
            or anchor_meta['candidates'][args.anchor.stem]['ledger_sha256'] != anchor_sha):
        raise ValueError('The locked RGB baseline was altered.')
    protocol = {'dataset': data.fingerprint, 'seed': SEED, 'test_evaluations': 0, 'images_per_prediction': 1,
                'source_sha256': sha256(Path(__file__)), 'descriptor_sha256': signed['sha256'], 'physical_sha256': physical['sha256'],
                'anchor_sha256': anchor_sha, 'objective': 'mass MAE + .4 times SD of paired fold MAE changes',
                'transfer_conditions': 'native texture wins penalized objective and beats 224-bandwidth texture on at least four folds',
                'min_folds_improved': MINIMUM_FOLD_WINS, 'energies_update_with_fixed_effective_density': True}
    choices, winner, deploy, grid, adjustments = training(data, detail, train_common, logs, mass)
    atomic_json(args.output / 'training-lock.json', {'protocol': protocol, 'choices': choices, 'winner': winner,
                                                    'transfer_selected': deploy, 'grid': grid})
    native = choices['texture336']['recipe']
    low = choices['texture224']['recipe']
    np.savez(args.output / 'mass-oof.npz', ids=data.train, estimated_mass=np.exp(logs[..., 2]),
             texture336_mass=np.exp(logs[..., 2] + native[2] * adjustments[tuple(native[:2])]),
             texture224_mass=np.exp(logs[..., 2] + low[2] * adjustments[tuple(low[:2])]))
    matches = infer(data, detail, train_common, dev_common, logs, dev_logs, mass, choices)
    incumbent = open_ledger(args.anchor, data)
    transfer = incumbent.copy()
    if deploy:
        known = np.log(incumbent[..., 1].clip(1.e-5))
        predicted = np.log(matches['texture224'][..., 1].clip(1.e-5))
        gap = np.log(matches['texture336'][..., 1].clip(1.e-5)) - predicted
        agreement = np.exp(-.5 * ((known - predicted) / AGREEMENT_BAND) ** 2)
        transfer[..., 1] *= np.exp(agreement * gap)
    result = {'protocol': protocol, 'choices': choices, 'winner': winner, 'transfer_selected': deploy, 'scores': {}}
    sources = [(name, values, matches['none']) for name, values in matches.items()]
    sources.extend((('incumbent', incumbent, incumbent), ('incumbent-transferred', transfer, incumbent)))
    for name, estimate, reference in sources:
        if not np.array_equal(estimate[..., 0], reference[..., 0]):
            raise ValueError('Volume changed in the fixed-density mass test.')
        path = args.output / f'{name}.csv'
        save_predictions(path, data, estimate, data.val)
        result['scores'][name] = {'metrics': metrics(data, estimate, data.val), 'ledger_sha256': sha256(path),
                                  'paired': paired(data, reference, estimate)}
        print(name, result['scores'][name]['metrics'], flush=True)
    atomic_json(args.output / 'summary.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--anchor', type=Path, default=ANCHOR)
    parser.add_argument('--banks', type=Path, default=BANKS)
    parser.add_argument('--physical', type=Path, default=PHYSICAL)
    run(parser.parse_args())
