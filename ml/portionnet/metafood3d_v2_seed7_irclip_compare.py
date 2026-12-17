"""Compare frozen food and generic vision encoders with the same single-image geometry readout."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as matched
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_dino_large_compare import ledger_arrays
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = matched.ROOT / 'metafood3d-v2-seed7-irclip-compare-v1'
IR_FEATURES = matched.ROOT / 'metafood3d-v2-irclip-large-v1/irclip-features.npz'
CLIP_FEATURES = matched.ROOT / 'metafood3d-v2-clip-b16-v1/clip-b16-features.npz'
ANCHOR = matched.ROOT / 'metafood3d-v2-seed7-mesh-virtual-v1/locked-virtual-transfer.csv'
ARMS = ('dino-large', 'clip-base', 'irclip-large', 'irclip-recipe-projection', 'dino-irclip-mean')
CONTROL = ARMS[0]
FOOD_ARMS = ARMS[2:]
GROUPS = ('crop', 'full', 'parts')
WEIGHTS = (.50, .25, .25)
MODES = ('direct', 'mass', 'density', 'physical')
STRENGTHS = (.0, .125, .25, .5, .75, 1.)
STABILITY = .40
FOLD_WINS = 4
LARGE_MASS = 187.
MAX_SHIFT = .5


def verify_features(data, path, expected_width, names=GROUPS):
    stamp = read_json(path.with_suffix('.json'))
    cfg = stamp['inputs']
    rgb = read_json(data.root / 'dataset.json')['cache_sha256']['rgb.npy']
    if (stamp['sha256'] != sha256(path) or cfg['dataset'] != data.fingerprint or cfg['full_rgb_sha256'] != rgb
            or cfg['views'] != len(data.objects) * VIEWS or cfg['inference_images_per_row'] != 1 or cfg['test_views'] != 0):
        raise ValueError(f'{path.name} does not match the frozen one-image data or RGB identity sequence.')
    with np.load(path, allow_pickle=False) as archive:
        arrays = [archive[k].astype(np.float32, copy=False) for k in names]
    if any(x.shape != (len(data.objects) * VIEWS, expected_width) or not np.isfinite(x).all() for x in arrays):
        raise ValueError('The expected crop, full-image, and foreground-pooled embedding shapes changed.')
    return [x.reshape(len(data.objects), VIEWS, expected_width) for x in arrays], stamp


def forecasts(data, rgb, outline, geometry, fit, query, expected, known, include_classes=True):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Use disjoint fitting and held-object IDs from the original split.')
    outline_fit, outline_query = matched.physical_kernel(outline, fit, query)
    geom_fit, geom_query = matched.physical_kernel(geometry, fit, query)
    outline_fit, outline_query = .4 * outline_fit + matched.GEO_WEIGHT * geom_fit, .4 * outline_query + matched.GEO_WEIGHT * geom_query
    visual = {arm: matched.visual_kernel(values, fit, query) for arm, values in rgb.items()}
    if 'irclip-large' in visual:
        visual['dino-irclip-mean'] = tuple(.5 * (a + b) for a, b in zip(visual['irclip-large'], visual[CONTROL], strict=True))
    target = expected[fit]
    if include_classes:
        target = np.column_stack((target, known[fit]))
    result, class_estimates = {}, {}
    seen = known[fit].sum(0) > 0
    for arm, (a, b) in visual.items():
        out, _ = matched.readout(a + outline_fit, b + outline_query, target)
        value = out[:, :4].reshape(len(query), VIEWS, 4)
        value[..., :2] = value[..., :2].clip(0., 9.3)
        value[..., 2] = value[..., 2].clip(-7., 9.3)
        value[..., 3] = value[..., 3].clip(-7., 3.)
        result[arm] = value
        if include_classes:
            class_estimates[arm] = np.where(seen, out[:, 4:], -np.inf).argmax(-1).reshape(len(query), VIEWS)
    return result, class_estimates


def amounts(out):
    return np.expm1(out[..., :2])


def changes(base, variant):
    difference = variant - base
    return {'volume': difference[..., 0].clip(-MAX_SHIFT, MAX_SHIFT),
            'direct': difference[..., 1].clip(-MAX_SHIFT, MAX_SHIFT), 'mass': difference[..., 2].clip(-MAX_SHIFT, MAX_SHIFT),
            'density': difference[..., 3].clip(-MAX_SHIFT, MAX_SHIFT),
            'physical': (difference[..., 2] + difference[..., 3]).clip(-MAX_SHIFT, MAX_SHIFT)}


def select(data, oof):
    control = oof[CONTROL]
    target = data.targets[data.train].astype(np.float64)
    error = np.abs(amounts(control) - target[:, None]).mean(1)
    positions = [np.searchsorted(data.train, held) for _, held in data.folds(matched.SEED)]
    records = {'volume': [], 'energy': []}
    chosen = []
    for index, outcome in enumerate(records):
        baseline = {'variant': CONTROL, 'mode': 'none', 'strength': 0., 'mae': float(error[:, index].mean()),
                    'objective': float(error[:, index].mean()), 'fold_delta': [0.] * 5, 'eligible': True}
        records[outcome].append(baseline)
        for variant in (key for key in FOOD_ARMS if key in oof):
            delta = changes(control, oof[variant])
            for route in (('volume',) if index == 0 else MODES):
                for strength in STRENGTHS[1:]:
                    prediction = np.expm1(control[..., index] + strength * delta[route]).clip(0.)
                    absolute = np.abs(prediction - target[:, None, index]).mean(1)
                    loss = absolute - error[:, index]
                    shifts = np.array([loss[fold].mean() for fold in positions])
                    mae = absolute.mean()
                    records[outcome].append({'variant': variant, 'mode': route, 'strength': strength,
                        'mae': float(mae), 'objective': float(mae + STABILITY * shifts.std()), 'fold_delta': shifts.tolist(),
                        'eligible': bool(np.count_nonzero(shifts < 0.) >= FOLD_WINS)})
        chosen.append(min((x for x in records[outcome] if x['eligible']), key=lambda x: x['objective']))
    return chosen, records


def endpoint_probe(data, outputs, classes, mass):
    actual = data.targets[data.train].astype(np.float64)
    reference_mass = np.exp(outputs[CONTROL][..., 2])
    classes_true = data.classes[data.train, None]
    weighted_mass = np.broadcast_to(mass[:, None], (len(mass), VIEWS))
    large = mass >= LARGE_MASS
    true_density = actual[:, 1] / mass
    recs = {}
    for name, output in outputs.items():
        foreground_mass, density = np.exp(output[..., 2]), np.exp(output[..., 3])
        combined = foreground_mass * density
        fixed = reference_mass * density
        recs[name] = {'direct': metrics(data, amounts(output), data.train),
                      'physical_energy_mae': float(np.abs(combined - actual[:, None, 1]).mean()),
                      'dino_mass_fixed_energy_mae': float(np.abs(fixed - actual[:, None, 1]).mean()),
                      'density_mae_kcal_per_g': float(np.abs(density - true_density[:, None]).mean()),
                      'mass_mae_g': float(np.abs(foreground_mass - mass[:, None]).mean()),
                      'large_mass_mae_g': float(np.abs(foreground_mass - mass[:, None])[large].mean()),
                      'large_physical_energy_mae_kcal': float(np.abs(combined - actual[:, None, 1])[large].mean()),
                      'accuracy': float((classes[name] == classes_true).mean()),
                      'mass_weighted_accuracy': float((weighted_mass * (classes[name] == classes_true)).sum() / weighted_mass.sum())}
    return recs


def run(args):
    data = Development.load(matched.PREPARED)
    source_meta = read_json(dense.OUTPUT / 'results.json')
    frozen = read_json(args.anchor.with_name('results.json'))
    anchor_sha = sha256(args.anchor)
    if (frozen['dataset'] != data.fingerprint or frozen['seed'] != matched.SEED or frozen['test_evaluations'] != 0
            or frozen['training_lock_sha256'] != sha256(args.anchor.with_name('training-lock.json'))
            or frozen['candidates'][args.anchor.stem]['ledger_sha256'] != anchor_sha):
        raise ValueError('The locked mesh-virtual reference changed.')
    caches, _, geom, execution = dense.geometry(data, matched.BASE, dense.DENSE)
    dino, outline, dino_hash = matched.rgb_inputs(data)
    clip, clip_meta = verify_features(data, CLIP_FEATURES, 512)
    rgb = {CONTROL: dino, 'clip-base': clip}
    irclip_meta = None
    if not args.controls_only:
        irclip, irclip_meta = verify_features(data, args.ir_features, 1024)
        rgb['irclip-large'] = irclip
        recipe, _ = verify_features(data, args.ir_features, 768, tuple(f'recipe_{key}' for key in GROUPS))
        rgb['irclip-recipe-projection'] = recipe
    mass = training_mass(data)[data.train].astype(np.float64)
    y = data.targets[data.train].astype(np.float64)
    target = np.zeros((len(data.objects), 4), dtype=np.float64)
    target[data.train] = np.column_stack((np.log1p(y), np.log(mass), np.log(y[:, 1].clip(1.e-5) / mass)))
    membership = np.zeros((len(data.objects), len(data.labels)), dtype=np.float64)
    membership[data.train, data.classes[data.train]] = 1.
    args.output.mkdir(parents=True, exist_ok=False)
    names = ARMS if not args.controls_only else ARMS[:2]
    oof = {name: np.full((len(data.train), VIEWS, 4), np.nan) for name in names}
    class_oof = {name: np.full((len(data.train), VIEWS), -1, dtype=np.int32) for name in names}
    folds = []
    for fi, (fit, held) in enumerate(data.folds(matched.SEED), 1):
        values, category = forecasts(data, rgb, outline, caches[1], fit, held, target, membership)
        ids = np.searchsorted(data.train, held)
        for name, value in values.items():
            if np.isfinite(oof[name][ids]).any():
                raise ValueError('Duplicate held training rows.')
            oof[name][ids] = value
            class_oof[name][ids] = category[name]
        folds.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist()})
        print(f'Shared 1225-token geometry and encoder fold {fi}/5.', flush=True)
    if any(not np.isfinite(x).all() for x in oof.values()) or any((x < 0).any() for x in class_oof.values()):
        raise ValueError('Some training-held predictions were not produced.')
    prior = ledger_arrays(data, dense.OUTPUT / 'moge3-dense-1225-oof.csv', data.train)
    np.testing.assert_allclose(amounts(oof[CONTROL]), prior, rtol=2.e-6, atol=.001)
    selected, scanned = select(data, oof)
    replays = endpoint_probe(data, oof, class_oof, mass)
    train_out = args.output / 'training-oof.npz'
    np.savez(train_out, ids=data.train, names=names, quantities=np.stack([oof[name] for name in names]),
             classes=np.stack([class_oof[name] for name in names]))
    lock = {'seed': matched.SEED, 'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)), 'images_per_prediction': 1,
            'test_evaluations': 0, 'anchor_sha256': anchor_sha, 'training_oof_sha256': sha256(train_out),
            'geometry_sha256': geom['features_sha256'], 'moge3_execution': execution, 'dino_sha256': dino_hash,
            'clip_source': clip_meta, 'irclip_source': irclip_meta, 'rgb_group_weights': dict(zip(GROUPS, WEIGHTS, strict=True)),
            'endpoints': ['log1p_volume', 'log1p_direct_energy', 'log_mass', 'log_kcal_per_gram'],
            'ridge_penalty': matched.PENALTY, 'geometry_kernel_weight': matched.GEO_WEIGHT, 'folds': folds,
            'geometry_ordinary_oof_max_abs_drift': float(np.abs(amounts(oof[CONTROL]) - prior).max()),
            'oof_diagnostics': replays, 'required_improved_folds': FOLD_WINS, 'fold_variance_penalty': STABILITY,
            'locked_volume_energy': selected, 'grid': scanned}
    lock_path = args.output / 'training-lock.json'
    atomic_json(lock_path, lock)
    if args.controls_only:
        print('Controls-only run complete. Development truth was never evaluated.', flush=True)
        return
    dev, _ = forecasts(data, rgb, outline, caches[1], data.train, data.val, target, membership, include_classes=False)
    ordinary = dense.OUTPUT / 'moge3-dense-1225.csv'
    if sha256(ordinary) != source_meta['candidates']['moge3-dense-1225']['ledger_sha256']:
        raise ValueError('Historical DINOv2-L control ledger changed.')
    np.testing.assert_allclose(amounts(dev[CONTROL]), open_ledger(ordinary, data), rtol=2.e-6, atol=.001)
    old = open_ledger(args.anchor, data)
    extra = np.zeros_like(old)
    for i, recipe in enumerate(selected):
        if recipe['strength']:
            extra[..., i] = recipe['strength'] * changes(dev[CONTROL], dev[recipe['variant']])[recipe['mode']]
    new = np.expm1(np.log1p(old) + extra).clip(0.) if extra.any() else old.copy()
    outcomes = {'incumbent': (old, old), 'locked-food-encoder': (new, old)}
    outcomes.update({name: (amounts(value), amounts(dev[CONTROL])) for name, value in dev.items()})
    result = {}
    for name, (candidate, reference) in outcomes.items():
        path = args.output / f'{name}.csv'
        save_predictions(path, data, candidate, data.val)
        row = metrics(data, candidate, data.val)
        result[name] = {'metrics': row, 'paired': paired(data, reference, candidate), 'ledger_sha256': sha256(path)}
        print(f'{name}: {row["selection_score"]:.8%}', flush=True)
    atomic_json(args.output / 'results.json', {'dataset': data.fingerprint, 'seed': matched.SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'training_lock_sha256': sha256(lock_path), 'locked_volume_energy': selected,
                'candidates': result, 'oof_diagnostics': replays})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--ir-features', type=Path, default=IR_FEATURES)
    parser.add_argument('--anchor', type=Path, default=ANCHOR)
    parser.add_argument('--controls-only', action='store_true')
    run(parser.parse_args())
