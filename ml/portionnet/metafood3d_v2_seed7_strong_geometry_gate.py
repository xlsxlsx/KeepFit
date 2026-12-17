"""Learn a single-RGB geometry gate against a verified crop/full cross-fit anchor."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_crossfit import OUTPUT as CROP
from .metafood3d_v2_break25_full_crossfit import OUTPUT as FULL
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_geometry_gate import ANCHOR, HEADS, REF_WEIGHT, ROOT, SEED, SOURCE
from .metafood3d_v2_seed7_geometry_gate import make_features, paired_inputs
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = ROOT / 'metafood3d-v2-seed7-strong-geometry-gate-v1'
MIX = (0., .25, .50, .75, 1.)
SCALE = (.875, .925, .975, 1., 1.025, 1.075)
ARMS = {'static': ('static', 1.), 'geometry-half': ('geometry', .5), 'geometry': ('geometry', 1.),
        'appearance-half': ('appearance', .5), 'appearance': ('appearance', 1.)}
REFERENCE = 'fixed'


def matched_rgb(data):
    crop_path = CROP / 'training-oof.npz'
    full_path = FULL / 'paired-predictions.npz'
    control = read_json(FULL / 'results.json')
    protocol = control['protocol']
    crop_lock = read_json(CROP / 'results.json')
    if (sha256(full_path) != control['archive_sha256'] or protocol['dataset'] != data.fingerprint
            or protocol['seed'] != SEED or protocol['test_evaluations'] != 0 or protocol['images_per_prediction'] != 1
            or crop_lock['dataset'] != data.fingerprint or crop_lock['seed'] != SEED or crop_lock['test_evaluations'] != 0
            or crop_lock['calibration_heads'] != ['direct', 'factor', 'size_fusion', 'mean']
            or protocol['head_order'] != ['direct', 'factor', 'half_energy']):
        raise ValueError('The paired RGB cross-fit sources no longer describe the original five-fold experiment.')
    with np.load(crop_path, allow_pickle=False) as cache:
        crop = cache['predicted']
        if not np.array_equal(cache['ids'], data.train):
            raise ValueError('Crop training identities have changed.')
    with np.load(full_path, allow_pickle=False) as cache:
        full, full_dev, full_dev_folds = (cache[key] for key in ('oof', 'development', 'development_by_fold'))
        if not np.array_equal(cache['train_ids'], data.train) or not np.array_equal(cache['dev_ids'], data.val):
            raise ValueError('Full RGB training or development identities have changed.')
    crop_dev = []
    proofs = {}
    for i, (fit, held) in enumerate(data.folds(SEED), 1):
        sources = [('crop', CROP, crop, 'configuration', 'training_ids', 'held_training_ids', 'fold', 'predictions_sha256'),
                   ('full', FULL, full, 'protocol', 'fit_training_objects', 'held_training_objects', 'held', 'prediction_sha256')]
        for name, stage, expected, key, fit_key, held_key, array, digest_key in sources:
            folder = stage / f'fold-{i}'
            lock = read_json(folder / 'complete.json')
            meta = lock[key]
            path = folder / 'predictions.npz'
            if (meta['dataset'] != data.fingerprint or not np.array_equal(meta[fit_key], fit)
                    or not np.array_equal(meta[held_key], held) or lock[digest_key] != sha256(path)):
                raise ValueError(f'Object-disjoint fold {i} differs for {name}.')
            proofs[f'{name}:{i}'] = lock[digest_key]
            with np.load(path, allow_pickle=False) as archive:
                position = np.searchsorted(data.train, held)
                if not np.array_equal(archive[array], expected[position]):
                    raise ValueError(f'Combined predictions differ from archived fold {i} for {name}.')
                if name == 'crop':
                    crop_dev.append(archive['development'])
                elif not np.array_equal(archive['development'], full_dev_folds[i - 1]):
                    raise ValueError(f'Full RGB development rows changed in fold {i}.')
    if not np.array_equal(full_dev, full_dev_folds.mean(0)):
        raise ValueError('Full-frame development ensemble cannot be replayed.')
    cropped = np.zeros((len(data.objects), VIEWS, 2), dtype=np.float64)
    framed = cropped.copy()
    cropped[data.train], cropped[data.val] = crop[..., 2, :], np.mean(crop_dev, axis=0)[..., 2, :]
    framed[data.train] = np.stack((full[..., 0, 0], full[..., 2, 1]), axis=-1)
    framed[data.val] = np.stack((full_dev[..., 0, 0], full_dev[..., 2, 1]), axis=-1)
    if not np.isfinite([cropped, framed]).all() or np.min([cropped, framed]) < 0.:
        raise ValueError('Invalid paired crop/full physical estimates.')
    return cropped, framed, {'crop_archive_sha256': sha256(crop_path), 'full_archive_sha256': control['archive_sha256'],
                             'source_fold_prediction_sha256': proofs}


def estimate(anchor, direction, weights=REF_WEIGHT):
    return np.expm1(np.log1p(anchor) + direction * weights).clip(0.)


def train_rgb(data, cropped, framed, fit):
    truth = data.targets[fit, None]
    choices = []
    for target in range(2):
        ranked = []
        for mix in MIX:
            blend = (1 - mix) * cropped[fit, :, target] + mix * framed[fit, :, target]
            for scale in SCALE:
                mae = np.abs(blend * scale - truth[..., target]).mean()
                ranked.append((float(mae), mix, scale))
        choices.append(min(ranked)[1:])
    mix, scale = np.array(choices).T
    return (((1 - mix) * cropped + mix * framed) * scale), {'full_shares': mix.tolist(), 'scales': scale.tolist()}


def static_fit(data, base, direction, fit):
    actual = data.targets[fit, None]
    levels = np.linspace(0., 1., 9)
    trials = np.stack([np.abs(estimate(base[fit], direction[fit], weight) - actual).mean((0, 1)) for weight in levels])
    return levels[trials.argmin(0)]


def feature_bank(inputs, amounts, rgb, direction, fit, active):
    features, standard = make_features(inputs, amounts, fit, active)
    anchor = torch.from_numpy(np.log1p(estimate(rgb, direction)).astype(np.float32))
    center = anchor[fit].mean((0, 1))
    spread = anchor[fit].flatten(0, 1).std(0).clamp_min(.10)
    standard.update({'strong_log_anchor_center': center, 'strong_log_anchor_scale': spread})
    return torch.cat((features, ((anchor - center) / spread).clamp(-6., 6.)), -1), standard


def fit_gate(data, feature, base, direction, fit, query):
    reference = torch.from_numpy(REF_WEIGHT)
    readout = nn.Linear(feature.shape[-1], 2)
    with torch.no_grad():
        readout.weight.zero_()
        readout.bias.zero_()
    optimizer = torch.optim.LBFGS(readout.parameters(), lr=.75, max_iter=25, history_size=10, line_search_fn='strong_wolfe')
    train = feature[fit].flatten(0, 1)
    log_base = torch.from_numpy(np.log1p(base[fit]).astype(np.float32)).flatten(0, 1)
    change = torch.from_numpy(direction[fit]).flatten(0, 1)
    truth = torch.from_numpy(data.targets[fit].repeat(VIEWS, axis=0))
    normalizer = truth.mean(0)

    def weights(values):
        return (reference + .65 * readout(values).tanh()).clamp(0., 1.)

    def closure():
        optimizer.zero_grad(set_to_none=True)
        gate = weights(train)
        proposed = (log_base + gate * change).expm1().clamp_min(0.)
        abs_error = F.smooth_l1_loss((proposed - truth) / normalizer, torch.zeros_like(truth), beta=.035)
        loss = abs_error + .045 * (gate - reference).square().mean() + .012 * readout.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        predicted = weights(feature[query]).numpy()
    return predicted, readout.state_dict()


def learn(data, paired_rgb, amounts, inputs, fit, query, target_anchor=None):
    seed_everything(SEED)
    rgb, combo = train_rgb(data, *paired_rgb, fit)
    direction = amounts[..., 1, :] - amounts[..., 0, :]
    projected = rgb.copy()
    if target_anchor is not None:
        # Current anchor already contains the fixed global geometry correction.
        projected[query] = estimate(target_anchor, direction[query], -REF_WEIGHT)
    by_kind = {'static': static_fit(data, rgb, direction, fit)}
    fitted = {'rgb_combo': combo, 'static': by_kind['static'].tolist()}
    for kind in ('geometry', 'appearance'):
        bank, normalizers = feature_bank(inputs, amounts, projected, direction, fit, kind)
        by_kind[kind], state = fit_gate(data, bank, projected, direction, fit, query)
        fitted[kind] = {'state': state, 'normalizers': normalizers}
    weights = {name: REF_WEIGHT + strength * (by_kind[kind] - REF_WEIGHT) for name, (kind, strength) in ARMS.items()}
    weights[REFERENCE] = REF_WEIGHT
    return {name: estimate(projected[query], direction[query], gate) for name, gate in weights.items()}, rgb[query], fitted


def compare_folds(data, candidates, folds):
    baseline = candidates[REFERENCE]
    means = data.targets[data.train].astype(np.float64).mean(0)
    absolute = data.targets[data.train, None]
    baseline_error = np.abs(baseline - absolute) / means
    rows = {}
    for name in ARMS:
        diff = np.abs(candidates[name] - absolute) / means - baseline_error
        values = np.asarray([diff[ids].mean() for ids in folds])
        penalty = values.mean() + .25 * values.std()
        rows[name] = {'delta_by_fold': values.tolist(), 'rank': float(penalty),
                      'qualified': bool(penalty < 0 and (values < 0).sum() >= len(values) - 1)}
    best = min((key for key, row in rows.items() if row['qualified']), key=lambda k: rows[k]['rank'], default=REFERENCE)
    return best, rows


def empty(train):
    return {key: np.full((len(train), VIEWS, 2), np.nan) for key in (REFERENCE, *ARMS)}


def run(output):
    torch.set_num_threads(4)
    data = Development.load(PREPARED)
    cropped, framed, source = matched_rgb(data)
    oof_geometry, inputs, geometry_reference, geometry_proof = paired_inputs(data)
    amounts = np.zeros((len(data.objects), VIEWS, 2, 2), np.float32)
    amounts[data.train] = oof_geometry
    folds = data.folds(SEED)
    positions = [np.searchsorted(data.train, held) for _, held in folds]
    oof, nested = empty(data.train), np.full((len(data.train), VIEWS, 2), np.nan)
    rgb_oof = nested.copy()
    nested_rules = []
    for outer, (fit, held) in enumerate(folds):
        inner = empty(data.train)
        for j, (_, inner_held) in enumerate(folds):
            if j == outer:
                continue
            inner_fit = np.setdiff1d(fit, inner_held)
            predictions, _, _ = learn(data, (cropped, framed), amounts, inputs, inner_fit, inner_held)
            for key, trial in predictions.items():
                inner[key][positions[j]] = trial
        nested_choice, inner_scores = compare_folds(data, inner, [p for j, p in enumerate(positions) if j != outer])
        predictions, first_level, fitted = learn(data, (cropped, framed), amounts, inputs, fit, held)
        for key, trial in predictions.items():
            oof[key][positions[outer]] = trial
        rgb_oof[positions[outer]] = first_level
        nested[positions[outer]] = predictions[nested_choice]
        nested_rules.append({'rule': nested_choice, 'held_training_objects': held.tolist(), 'inner_scores': inner_scores,
                             'base_calibration': fitted['rgb_combo'], 'static_weights': fitted['static']})
        print(f'Nested outer fold {outer + 1}/5 chose {nested_choice}.', flush=True)
    selected, rules = compare_folds(data, oof, positions)
    nested_changes = metrics(data, nested, data.train)
    fixed_oof = metrics(data, oof[REFERENCE], data.train)
    nested_support = nested_changes['selection_score'] < fixed_oof['selection_score']
    if not nested_support:
        selected = REFERENCE
    output.mkdir(parents=True, exist_ok=True)
    anchor_digest = sha256(ANCHOR)
    lock_file = output / 'training-lock.json'
    config = {'dataset': data.fingerprint, 'seed': SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
              'developed_on_training_only': True, 'source_sha256': sha256(Path(__file__)),
              'source_inputs': {**source, **geometry_proof}, 'current_anchor_sha256': anchor_digest,
              'crop_and_full_rgb_oof': metrics(data, rgb_oof, data.train), 'static_geometry_weights': REF_WEIGHT.tolist(),
              'oof_fixed': fixed_oof, 'oof_by_rule': {key: metrics(data, pred, data.train) for key, pred in oof.items()},
              'nested_oof': nested_changes, 'nested_support': nested_support, 'nested_rules': nested_rules,
              'rule_support': rules, 'selected': selected}
    atomic_json(lock_file, config)
    if anchor_digest != read_json(ANCHOR.parent / 'results.json')['ledger_sha256']:
        raise ValueError('Strong current development anchor changed.')
    for column, name in enumerate(HEADS):
        path = SOURCE / f'{name}.csv'
        if sha256(path) != geometry_reference['candidates'][name]['ledger_sha256']:
            raise ValueError('Development geometry forecast changed.')
        amounts[data.val, :, column] = np.log1p(open_ledger(path, data))
    incumbent = open_ledger(ANCHOR, data)
    current, _, state = learn(data, (cropped, framed), amounts, inputs, data.train, data.val, target_anchor=incumbent)
    surrogate, _, _ = learn(data, (cropped, framed), amounts, inputs, data.train, data.val)
    if not np.allclose(current[REFERENCE], incumbent, rtol=2.e-7, atol=1.e-7):
        raise ValueError('Fixed geometry replay does not reconstruct the current anchor.')
    current[REFERENCE] = incumbent
    current['selected'] = current[selected]
    checkpoint = output / 'gate.pt'
    atomic_checkpoint(checkpoint, {'params': state, 'training_lock_sha256': sha256(lock_file)})
    candidates = {}
    for key, estimate_value in current.items():
        ledger = output / f'{key}.csv'
        save_predictions(ledger, data, estimate_value, data.val)
        np.testing.assert_array_equal(open_ledger(ledger, data), estimate_value)
        candidates[key] = {'metrics': metrics(data, estimate_value, data.val), 'ledger_sha256': sha256(ledger),
                           'paired_vs_anchor': paired(data, incumbent, estimate_value)}
        print(f'{key} on current anchor: {candidates[key]["metrics"]["selection_score"]:.6%}', flush=True)
    atomic_json(output / 'results.json', {'dataset': data.fingerprint, 'seed': SEED, 'selected_rule': selected,
                'images_per_prediction': 1, 'test_evaluations': 0, 'training_lock_sha256': sha256(lock_file),
                'checkpoint_sha256': sha256(checkpoint), 'current_anchor_sha256': anchor_digest,
                'matched_rgb_surrogate_dev': {key: metrics(data, value, data.val) for key, value in surrogate.items()},
                'candidates': candidates})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args().output)
