"""Learn a metric direction only from same-angle training mesh scale contrasts."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from . import metafood3d_v2_moge3_mesh_pairs as mesh
from . import metafood3d_v2_seed7_area_exponent as earlier
from . import metafood3d_v2_seed7_area_mass as area
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_moge3_dense_features import WEIGHT_SHA256
from .metafood3d_v2_moge_features import FEATURE_NAMES
from .metafood3d_v2_seed7_geometry_gate import ANCHOR, HEADS, REF_WEIGHT, SOURCE, train_ledger
from .metafood3d_v2_seed7_strong_geometry_gate import matched_rgb, train_rgb
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-causal-scale-v1'
RIDGE = .15
READOUTS = ('scale-free', 'metric-area', 'paired-scale')
TRANSFERS = {'area-over-free': ('metric-area', 'scale-free'), 'paired-over-free': ('paired-scale', 'scale-free'),
             'paired-over-area': ('paired-scale', 'metric-area')}


def verified_render_features(data, feature_dir):
    expected, render, hashes = mesh.checked_items(data)
    protocol_path = feature_dir / 'protocol.json'
    archive_path = feature_dir / 'features.npz'
    protocol = read_json(protocol_path)
    summary = read_json(feature_dir / 'summary.json')
    original = np.asarray([i for i, _, _ in expected])
    shape = (len(original), len(render['linear_scales']), len(render['angles']), len(FEATURE_NAMES))
    if (summary['archive_sha256'] != sha256(archive_path) or summary['protocol_sha256'] != sha256(protocol_path)
            or protocol['source_identities'] != original.tolist() or protocol['dataset'] != data.fingerprint
            or protocol['source_render_sha256'] != [h for _, _, h in expected] or protocol['model_sha256'] != WEIGHT_SHA256
            or protocol['num_tokens'] != 1225 or protocol['refine_steps'] != 0 or protocol['seed'] != common.SEED
            or protocol['development_evaluations'] != 0 or protocol['test_evaluations'] != 0 or not protocol['training_only']
            or protocol['features'] != list(FEATURE_NAMES) or any(protocol[k] != v for k, v in hashes.items())):
        raise ValueError('The independent measurement of review-passed paired renders cannot be verified.')
    with np.load(archive_path, allow_pickle=False) as records:
        ids, scales, angles, features = (records[key] for key in ('object_ids', 'scales', 'angles', 'features'))
    if (features.shape != shape or not np.array_equal(ids, original) or not np.isfinite(features).all()
            or not np.array_equal(scales, np.asarray(render['linear_scales'], dtype=scales.dtype))
            or not np.array_equal(angles, np.asarray(render['angles'], dtype=angles.dtype))):
        raise ValueError('A train-only mesh identity, scale, angle, or descriptor was changed.')
    return (ids, scales.astype(np.float64), features), summary


def pair_differences(features, scales):
    bounds = list(combinations(range(len(scales)), 2))
    deltas = np.stack([features[:, hi] - features[:, lo] for lo, hi in bounds], axis=1)
    log_ratio = 3. * np.log([scales[hi] / scales[lo] for lo, hi in bounds])
    target = np.broadcast_to(log_ratio[None, :, None], deltas.shape[:3])
    return deltas.reshape(-1, features.shape[-1]), target.ravel()


def scale_direction(data, dense, aux, fit, held):
    ids, scales, raw = aux
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('The scale fit must exclude every held source object.')
    retained = np.isin(ids, fit)
    withheld = np.isin(ids, held)
    if np.any(retained & withheld):
        raise ValueError('Held render observations entered direction fitting.')
    lower, center, upper = np.quantile(dense[fit].reshape(-1, len(FEATURE_NAMES)), (.05, .5, .95), axis=0)
    spread = ((upper - lower) / 3.2897).clip(.035)

    def standardize(values):
        return ((values - center) / spread).clip(-6., 6.)

    x, y = pair_differences(standardize(raw[retained]), scales)
    gram = x.T @ x / len(x) + RIDGE * np.eye(x.shape[1])
    coefficient = np.linalg.solve(gram, x.T @ y / len(x))
    state = {'fit_render_sources': ids[retained].tolist(), 'held_render_sources': ids[withheld].tolist(),
             'ridge_direction_in_normalized_features': coefficient.tolist(), 'median': center.tolist(), 'scale': spread.tolist(),
             'paired_train_rows': len(x)}
    if np.any(withheld):
        x_held, expected = pair_differences(standardize(raw[withheld]), scales)
        predicted = x_held @ coefficient
        plain, _ = pair_differences(raw[withheld], scales)
        metric = 1.5 * plain[:, 19]
        state['held_render_diagnostic'] = {'rows': len(expected), 'paired_scale_log_mae': float(np.abs(predicted - expected).mean()),
            'area_scale_log_mae': float(np.abs(metric - expected).mean()), 'null_scale_log_mae': float(np.abs(expected).mean()),
            'paired_increase_recall': float((predicted > 0).mean()), 'area_increase_recall': float((metric > 0).mean())}
    return standardize(dense) @ coefficient, state


def estimate_quantities(data, rgb, outline, dense, aux, fit, query, targets):
    size, state = scale_direction(data, dense, aux, fit, query)
    x, q = common.visual_kernel(rgb, fit, query)
    ax, aq = common.physical_kernel(outline, fit, query)
    sx, sq = common.physical_kernel(area.relative_geometry(dense), fit, query)
    gram, cross = x + .4 * ax + common.GEO_WEIGHT * sx, q + .4 * aq + common.GEO_WEIGHT * sq
    base, _ = common.readout(gram, cross, targets[fit])
    forecasts = {'scale-free': base.clip(0., 9.3).reshape(len(query), VIEWS, 2)}
    state['volume_and_mass_exponents'] = {}
    for name, raw in zip(('metric-area', 'paired-scale'), (1.5 * dense[..., 19].astype(np.float64), size), strict=True):
        lo, hi = np.quantile(raw[fit], (.005, .995))
        size = raw.clip(lo - .45, hi + .45)
        _, learned, info = earlier.joint_fit(gram, cross, targets[fit], size[fit], size[query])
        forecasts[name] = learned.clip(0., 9.3).reshape(len(query), VIEWS, 2)
        state['volume_and_mass_exponents'][name] = info['exponent_on_area_to_power_1_5']
    return forecasts, state


def target_forecast(reference, forecasts, arm, strength):
    newer, older = TRANSFERS[arm]
    correction = (forecasts[newer] - forecasts[older]).clip(-.5, .5)
    return np.expm1(np.maximum(0., np.log1p(reference) + strength * correction))


def lock_strengths(data, base, forecasts, positions, arm):
    expected = data.targets[data.train, None]
    before = np.abs(base - expected)
    units = data.targets[data.train].mean(0)
    trials = []
    for amount in common.STRENGTHS:
        trial = target_forecast(base, forecasts, arm, amount)
        diff = (np.abs(trial - expected) - before) / units
        errors = np.array([diff[group].mean((0, 1)) for group in positions])
        ranking = errors.mean(0) + .25 * errors.std(0)
        trials.append({'strength': float(amount), 'oof': metrics(data, trial, data.train), 'fold_changes': errors.tolist(),
                       'objective_volume_energy': ranking.tolist(), 'qualified': ((errors < 0).sum(0) >= 4).tolist()})
    choice = []
    for slot in range(2):
        ranking = sorted(trials, key=lambda row: row['objective_volume_energy'][slot])
        best = next((row for row in ranking if row['qualified'][slot] and row['objective_volume_energy'][slot] < 0), trials[0])
        choice.append(best['strength'])
    return choice, trials


def run(output, auxiliary):
    data = Development.load(common.PREPARED)
    aux, verified = verified_render_features(data, auxiliary)
    geometry, _, dense_stamp, _ = comparison.geometry(data, common.BASE, comparison.DENSE)
    dense = geometry[1]
    rgb, outline, dino_digest = common.rgb_inputs(data)
    cropped, framed, rgb_proof = matched_rgb(data)
    raw_vol_mass = np.column_stack((data.targets[data.train, 0], training_mass(data)[data.train]))
    targets = np.zeros((len(data.objects), 2), np.float64)
    targets[data.train] = np.log1p(raw_vol_mass)
    histories = read_json(SOURCE / 'training-lock.json')
    weight = np.asarray(histories['oof_locked_strengths']['dense3-over-base2'])
    if (not np.array_equal(weight, REF_WEIGHT) or sha256(SOURCE / 'training-lock.json') != read_json(SOURCE / 'results.json')['training_lock_sha256']):
        raise ValueError('Frozen geometry offset weights changed.')
    left, right = (train_ledger(data, SOURCE / f'{name}-oof.csv') for name in HEADS)
    direction = (np.log1p(right) - np.log1p(left)).clip(-.5, .5)
    shape = (len(data.train), VIEWS, 2)
    oof = {arm: np.full(shape, np.nan) for arm in READOUTS}
    oof_static = np.full(shape, np.nan)
    positions, fold_records = [], []
    for number, (fit, held) in enumerate(data.folds(common.SEED), 1):
        routes, state = estimate_quantities(data, rgb, outline, dense, aux, fit, held, targets)
        ids = np.searchsorted(data.train, held)
        for name, values in routes.items():
            oof[name][ids] = values
        base, settings = train_rgb(data, cropped, framed, fit)
        oof_static[ids] = np.expm1(np.log1p(base[held]) + direction[ids] * weight).clip(0.)
        positions.append(ids)
        fold_records.append({'fit': fit.tolist(), 'held': held.tolist(), 'rgb_mix': settings, **state})
        result = state['held_render_diagnostic']
        print(f'Training fold {number}/5: {len(state["fit_render_sources"])} fit render sources, '
              f'{len(state["held_render_sources"])} held, pair log error {result["paired_scale_log_mae"]:.4f}.', flush=True)
    if not np.isfinite([*oof.values(), oof_static]).all():
        raise ValueError('Incomplete original training-fold predictions.')
    chosen, sweeps = {}, {}
    for arm in TRANSFERS:
        chosen[arm], sweeps[arm] = lock_strengths(data, oof_static, oof, positions, arm)
    quantity_errors = {arm: np.abs(np.expm1(value) - raw_vol_mass[:, None]).mean((0, 1)).tolist() for arm, value in oof.items()}
    source_ids = aux[0]
    source_classes = Counter(data.labels[i] for i in data.classes[source_ids])
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'training-lock.json'
    anchor_digest = sha256(ANCHOR)
    atomic_json(lock, {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
                'no_development_labels_in_fit': True, 'source_sha256': sha256(Path(__file__)), 'anchor_sha256': anchor_digest,
                'paired_render_feature_sha256': verified['archive_sha256'], 'render_training_only_objects': len(source_ids),
                'render_source_classes': source_classes, 'render_summary': verified, 'original_moge3_sha256': dense_stamp['features_sha256'],
                'dino_sha256': dino_digest, 'rgb_source_hashes': rgb_proof, 'geometry_frozen_weights': weight.tolist(),
                'paired_target': '3*ln(scale_high / scale_low), same source and angle', 'pair_ridge': RIDGE,
                'folds': fold_records, 'strong_reference_oof': metrics(data, oof_static, data.train),
                'readout_oof_mae_ml_g': quantity_errors, 'transfer_oof_trials': sweeps, 'training_locked_transfer': chosen})
    if anchor_digest != read_json(ANCHOR.parent / 'results.json')['ledger_sha256']:
        raise ValueError('Current development reference changed.')
    reference = open_ledger(ANCHOR, data)
    dev, state = estimate_quantities(data, rgb, outline, dense, aux, data.train, data.val, targets)
    rows = {}
    for arm, mix in chosen.items():
        forecast = target_forecast(reference, dev, arm, mix) if np.any(mix) else reference
        path = output / f'{arm}.csv'
        save_predictions(path, data, forecast, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), forecast)
        scores = metrics(data, forecast, data.val)
        rows[arm] = {'locked_volume_and_energy_strength': mix, 'metrics': scores, 'ledger_sha256': sha256(path),
                     'paired_vs_anchor': paired(data, reference, forecast)}
        print(f'{arm}: {scores["selection_score"]:.6%}, strength {mix}', flush=True)
    atomic_json(output / 'results.json', {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'training_lock_sha256': sha256(lock), 'anchor_sha256': anchor_digest,
                'anchor': metrics(data, reference, data.val), 'candidates': rows, 'full_training_fit': state})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--auxiliary', type=Path, default=mesh.OUTPUT)
    args = parser.parse_args()
    run(args.output, args.auxiliary)
