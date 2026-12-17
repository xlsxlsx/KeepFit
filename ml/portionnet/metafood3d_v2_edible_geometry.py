"""Compare a full silhouette and a food mask in a single-view geometry readout."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_direct_geometry import context, zero_linear
from .metafood3d_v2_direct_geometry_labels import scaled_kernels
from .metafood3d_v2_edible_geometry_inputs import FEATURES, MASKS, OUTPUT
from .metafood3d_v2_focused_cafsd import OUTPUT as PREVIOUS
from .metafood3d_v2_portion_difference import validation_summary, weight_ledger
from .metafood3d_v2_under25 import ASSETS, GATE, PREPARED, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30 import mean_and_std, save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_validation import bootstrap, read_ledger
from .metafood3d_v2_under30_semantics import appearance_kernel, ridge


ARMS = {'rgb_control': (None, False), 'foreground_outline': ('foreground', False),
        'foreground_depth': ('foreground', True), 'food_outline': ('food', False),
        'food_depth': ('food', True), 'area_matched_depth': ('area_matched', True)}
PAIRS = {'food_depth': 'foreground_depth', 'food_outline': 'foreground_outline',
         'food_depth_vs_area_matched': 'area_matched_depth', 'food_depth_vs_outline': 'food_outline',
         'foreground_depth_vs_outline': 'foreground_outline'}
BATCH = 96
EPOCHS = 18
BLEND = .35
FOOD_COVERAGE = .80


def load_inputs(study, folder):
    prov = read_json(folder / 'geometry-provenance.json')
    path = folder / 'region-geometry-descriptors.npz'
    data = study.data
    if (prov['descriptor_sha256'] != sha256(path) or prov['dataset_fingerprint'] != data.fingerprint
            or prov['development_depth_or_point_cloud_inputs'] != 0 or prov['seed'] != SCREEN_SEED):
        raise ValueError('Matched geometry descriptors have changed.')
    with np.load(path, allow_pickle=False) as source:
        if not np.array_equal(source['train_objects'], data.train) or not np.array_equal(source['dev_objects'], data.val):
            raise ValueError('Training and development identities changed in the geometry cache.')
        data_arrays = {key: source[key] for key in ('rgb', 'teacher', 'predicted_geometry_on_training_depth_support',
                                                    'extent', 'registration', 'cloud_log_dimensions')}
    if not np.allclose(data_arrays['rgb'][..., 1, 0], data_arrays['rgb'][..., 2, 0], atol=1e-5, rtol=1e-6):
        raise ValueError('Food and area-matched controls have different projected areas.')
    return data_arrays, prov


def anchor(study, root):
    report = read_json(root / 'verified-gate.json')
    chosen = report['best_arm']
    record = report['best_candidates_including_same_split_exploration'][chosen]
    path = root / 'quantity-gated' / 'evaluation' / chosen / 'validation-rgb-predictions.csv'
    if sha256(path) != record['prediction_sha256']:
        raise ValueError('Latest single-image reference does not match its verification.')
    with path.open(encoding='utf-8', newline='') as stream:
        prediction = read_ledger(stream, study.data)
    return prediction, {'arm': chosen, 'prediction_sha256': record['prediction_sha256'],
                        'score': report['score'], 'source': str(root)}


def tube_features(features, arm):
    mask, depth = ARMS[arm]
    if mask is None:
        return features.new_zeros((*features.shape[:2], len(FEATURES)))
    value = features[..., MASKS.index(mask), :].clone()
    if not depth:
        value[..., 6:] = 0.
    return value


def fold_probe(study, args, inputs):
    data = study.data
    volume, weight = study.tensor(data.targets[data.train, 0]), study.tensor(study.labels_g[data.train])
    target = torch.stack((volume, weight), -1)
    log_target = target.log()
    teacher = study.tensor(inputs['teacher'])
    box = study.tensor(inputs['cloud_log_dimensions']).sum(-1)
    shape = study.tensor(study.outline[data.train])
    raw = [study.tensor(np.load(args.assets / filename, allow_pickle=False)[data.train, :, :parts])
           for filename, parts in (('imagenet-crop.npy', 768), ('spatial-texture.npy', 1280))]
    train_local = {int(index): loc for loc, index in enumerate(data.train)}
    predictions = {arm: np.empty((len(data.train), VIEWS, 2), dtype=np.float64) for arm in ARMS}
    folds = []
    for fitted, held in data.folds(SCREEN_SEED):
        fit, query = (np.array([train_local[int(i)] for i in collection]) for collection in (fitted, held))
        a, b, _ = appearance_kernel(raw, fit, query)
        c, e = scaled_kernels(shape, fit, query)
        rgb, cross = a + .35 * c, b + .35 * e
        intercept = (log_target[fit, 0] - box[fit]).median()
        typical_area = (2 / 3) * (box[:, None] + intercept)
        for arm, (mask, _) in ARMS.items():
            local = tube_features(teacher, arm)
            gram, test = rgb, cross
            if mask is not None:
                geom, geom_test = scaled_kernels(local, fit, query)
                gram, test = rgb + .28 * geom, cross + .28 * geom_test
            area_offset = (local[..., 0] - teacher[..., 0, 0]).clamp_min(-2.6) if mask else 0.
            scale = (typical_area + area_offset).expand(-1, VIEWS)[..., None]
            guess, *_ = ridge(gram, test, log_target[fit] - scale[fit].mean(1), gram.new_tensor([.4]))
            predictions[arm][query] = (guess[0] + scale[query]).clamp(-6., 10.).exp().cpu().numpy()
        folds.append({'training_objects': len(fit), 'held_objects': held.tolist()})
    large = study.labels_g[data.train] >= 187.
    stats = {}
    for arm, estimate in predictions.items():
        error = abs(estimate - target.cpu().numpy()[:, None]).mean(1)
        stats[arm] = {'volume_mae_ml': float(error[:, 0].mean()), 'weight_mae_g': float(error[:, 1].mean()),
                      'large_volume_mae_ml': float(error[large, 0].mean()), 'large_weight_mae_g': float(error[large, 1].mean())}
        print(f"Training-only observed geometry {arm}: V {stats[arm]['volume_mae_ml']:.2f}, "
              f"W {stats[arm]['weight_mae_g']:.2f}.", flush=True)
    path = args.output / 'true-surface-crossfit.npz'
    np.savez_compressed(path, observed=target.cpu().numpy(), train_objects=data.train, **predictions)
    true_span = inputs['teacher'][..., 9]
    fitted_span = inputs['predicted_geometry_on_training_depth_support'][..., 9]
    depth_error = abs(fitted_span - true_span).mean((0, 1))
    atomic_json(args.output / 'true-surface-crossfit.json',
                {'seed': SCREEN_SEED, 'folds': folds, 'captured_foreground_is_visible_surface': True,
                 'inference_inputs': 'True point-cloud box size in all arms, true render depth in depth arms, training split only',
                 'prediction_sha256': sha256(path), 'metrics': stats,
                 'in_sample_depth_log_span_mae': dict(zip(MASKS, depth_error.tolist(), strict=True))})


class ThicknessReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.25),
                                   nn.Linear(128, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(.18))
        self.output = zero_linear(nn.Linear(80, 3))

    def forward(self, features, base, log_area, span):
        coeff = self.output(self.trunk(features))
        relief = span + .85 * coeff[:, 2].tanh()
        height = base[:, 0].log() / 3 + 2.25 * (coeff[:, 0] + .10 * relief).tanh()
        vol = log_area + height
        log_mass = vol + (base[:, 1] / base[:, 0]).log() + .88 * coeff[:, 1].tanh()
        return torch.stack((vol, log_mass), -1).clamp(-5., 10.).exp(), relief, height.exp()


def readout_inputs(study, visual, base, inputs, arm):
    mask, depth = ARMS[arm]
    data = study.data
    digits = study.tensor(inputs['rgb'])
    features = tube_features(digits, arm)
    mean, spread = mean_and_std(features[data.train])
    spread = spread.clamp_min(.025)
    digital = ((features - mean) / spread).clamp(-5., 5.).flatten(0, 1)
    relative = (features[..., 0] - digits[..., 0, 0]).clamp(-2.6, 0.) if mask else digits[..., 0, 0] * 0
    extent = study.tensor(inputs['extent']) if mask else study.tensor(np.zeros_like(inputs['extent']))
    # A size-calibrated footprint proxy with the same projected-area rule in both mask arms.
    cropped_area = (2 / 3) * (base[..., 0].log() + .50 * extent.sum(-1)) + relative
    predicted_span = ((features[..., 9] - mean[9]) / spread[9]).clamp(-5., 5.)
    wanted_span = None
    if depth:
        expected = study.tensor(inputs['teacher'][..., MASKS.index(mask), 9])
        wanted_span = ((expected - mean[9]) / spread[9]).clamp(-5., 5.).flatten()
    packed = torch.cat((visual, digital, extent.flatten(0, 1)), -1)
    norm = {'geometry_center': mean.cpu(), 'geometry_spread': spread.cpu()}
    return packed, cropped_area.flatten(), predicted_span.flatten(), wanted_span, norm


def fit_head(study, args, arm, visual, base, inputs, plan, protocol):
    data, device = study.data, study.device
    x, area, span, label_span, norm = readout_inputs(study, visual, base, inputs, arm)
    frame = (data.train[:, None] * VIEWS + np.arange(VIEWS)).ravel()
    frame = torch.as_tensor(frame, device=device)
    y = study.tensor(np.column_stack((data.targets[data.train, 0], study.labels_g[data.train])))
    base = base.flatten(0, 1)
    scale = y.mean(0)
    seed_everything(SCREEN_SEED)
    model = ThicknessReadout(x.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00048, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .00048, epochs=len(plan),
                                                    steps_per_epoch=(len(frame) + BATCH - 1) // BATCH, pct_start=.17)
    history = []
    for epoch, order in enumerate(plan, 1):
        start = time.perf_counter()
        model.train()
        collected = torch.zeros(3, device=device)
        for batch in torch.as_tensor(order, device=device).split(BATCH):
            ix = frame[batch]
            truth = y[batch // VIEWS]
            estimated, h, _ = model(x[ix], base[ix], area[ix], span[ix])
            physical = F.smooth_l1_loss(estimated / scale, truth / scale, beta=.15)
            log = F.smooth_l1_loss(estimated.log(), truth.log(), beta=.25)
            surface = (F.smooth_l1_loss(h, label_span[batch], beta=.36)
                       if label_span is not None else physical.new_zeros(()))
            stability = ((estimated / base[ix]).log().square()).mean()
            total = physical + .28 * log + .10 * surface + .045 * stability
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.5, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            collected += len(batch) * torch.stack((total.detach(), physical.detach(), surface.detach()))
        values = (collected / len(frame)).tolist()
        history.append({'epoch': epoch, 'seconds': time.perf_counter() - start,
                        'loss': values[0], 'quantity_loss': values[1], 'surface_loss': values[2]})
        if epoch in (1, len(plan)):
            print(f'{arm} epoch {epoch}/{len(plan)}, portion loss {values[1]:.5f}, depth loss {values[2]:.5f}.', flush=True)
    root = args.output / 'models'
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{arm}.pt'
    atomic_checkpoint(path, {'state': model.state_dict(), 'config': {**protocol, 'arm': arm},
                              'history': history, 'geometry_normalization': norm})
    network = ThicknessReadout(x.shape[-1]).to(device).eval()
    network.load_state_dict(torch.load(path, weights_only=True, map_location=device)['state'])
    check = torch.as_tensor((data.val[:, None] * VIEWS + np.arange(VIEWS)).ravel(), device=device)
    with torch.inference_mode():
        y, surface, thickness = network(x[check], base[check], area[check], span[check])
    shape = len(data.val), VIEWS
    return (y.cpu().numpy().astype(np.float64).reshape(*shape, 2), thickness.cpu().numpy().reshape(*shape),
            area[check].exp().cpu().numpy().reshape(*shape), sha256(path), history)


def evaluate(study, folder, key, estimate, grams, weight_label, anchor, registration):
    data = study.data
    label = data.targets[data.val, None]
    weight_actual = weight_label[data.val, None]
    stats = validation_summary(data, estimate, grams, weight_label, 187.)
    err = abs(estimate - label)
    wg = abs(grams - weight_actual)
    visible = ((registration[..., 0] >= .50) & (registration[..., 1] < FOOD_COVERAGE)
               & (registration[..., 3] == 0))
    large = weight_actual[:, 0] >= 187.
    stats.update({'large_portion_volume_mae_ml': float(err[large, :, 0].mean()),
                  'roi_views': int(visible.sum()), 'roi_objects': int(visible.any(1).sum()),
                  'roi_volume_mae_ml': float(err[..., 0][visible].mean()) if visible.any() else None,
                  'roi_weight_mae_g': float(wg[visible].mean()) if visible.any() else None,
                  'vs_reference': bootstrap(data, abs(anchor - label), err)})
    folder.mkdir(parents=True, exist_ok=True)
    path, weight_path = folder / 'validation-rgb-predictions.csv', folder / 'validation-weight-predictions.csv'
    save_predictions(path, data, estimate, data.val)
    weight_ledger(weight_path, data, grams, weight_label)
    stats['prediction_sha256'] = sha256(path)
    stats['weight_predictions_sha256'] = sha256(weight_path)
    print(f"{key}: {stats['selection_score']:.6f}, V {stats['volume_mae_ml']:.2f}, "
          f"W {stats['weight_mae_g']:.2f}, E {stats['energy_mae_kcal']:.2f}.", flush=True)
    return stats, err


def run(args):
    study = Study.load(args.prepared, args.output)
    data = study.data
    inputs, provenance = load_inputs(study, args.output)
    reference, baseline = anchor(study, args.preceding)
    fold_probe(study, args, inputs)
    visual, base, existing = context(study)
    base_np = base[data.val].cpu().numpy().astype(np.float64)
    if not np.allclose(base_np[..., 0], reference[..., 0], rtol=5e-7, atol=1e-4):
        raise ValueError('The newest baseline uses different volume anchors.')
    rng = np.random.default_rng(SCREEN_SEED)
    plan = [rng.permutation(len(data.train) * VIEWS) for _ in range(args.epochs)]
    protocol = {'seed': SCREEN_SEED, 'epochs': args.epochs, 'views_per_batch': BATCH, 'threshold': GATE,
                'dataset_fingerprint': data.fingerprint, 'source_sha256': sha256(Path(__file__)),
                'input_sha256': provenance['descriptor_sha256'], 'data_order_sha256': hashlib.sha256(
                    np.stack(plan).tobytes()).hexdigest(), 'training_objects': len(data.train),
                'current_single_rgb_reference': baseline, 'visual_cache_sha256': existing['amount_cache_sha256'],
                'amount_blend': BLEND, 'roi_selection': {'vessel_score_at_least': .50, 'food_fraction_below': FOOD_COVERAGE},
                'arms': ARMS, 'development_geometry_inputs': 0, 'historical_test_inference_runs': 0,
                'selection_protocol': 'Fixed last epoch with predefined 35% log blend relative to the frozen reference'}
    atomic_json(args.output / 'protocol.json', protocol)
    outputs = {arm: fit_head(study, args, arm, visual, base, inputs, plan, protocol) for arm in ARMS}
    true_mass = study.labels_g.copy()
    true_mass[data.val] = training_mass(replace(data, train=data.val))[data.val]
    registration = inputs['registration'][data.val]
    volume_base, weight_base = np.moveaxis(base_np, -1, 0)
    validation, errors = {}, {}
    validation['reference'], errors['reference'] = evaluate(
        study, args.output / 'evaluation' / 'reference', 'reference', reference, weight_base,
        true_mass, reference, registration)
    thickness_rows, model_hashes = [], {}
    for arm, (quantity, thickness, area, digest, history) in outputs.items():
        model_hashes[arm] = digest
        for policy, weight, fixed_energy in (('direct', 1., False), ('blended', BLEND, False),
                                             ('volume_only', BLEND, True)):
            volume = volume_base * (quantity[..., 0] / volume_base) ** weight
            grams = weight_base * (quantity[..., 1] / weight_base) ** weight
            mass_factor = grams / weight_base
            kcal = reference[..., 1] if fixed_energy else reference[..., 1] * mass_factor
            key = f'{policy}/{arm}'
            validation[key], errors[key] = evaluate(
                study, args.output / 'evaluation' / key, key, np.stack((volume, kcal), -1), grams,
                true_mass, reference, registration)
        for i, obj in enumerate(data.val):
            row = data.objects[obj]
            thickness_rows.extend({'arm': arm, 'object_id': row['object_id'], 'rgb_member': member,
                                   'area_proxy': float(area[i, view]), 'effective_thickness_proxy': float(thickness[i, view]),
                                   'volume_ml': float(quantity[i, view, 0]), 'weight_g': float(quantity[i, view, 1])}
                                  for view, member in enumerate(row['views']))
    path = args.output / 'area-thickness-predictions.csv'
    save_csv(path, thickness_rows)
    comparisons = {}
    for policy in ('direct', 'blended', 'volume_only'):
        for name, against in PAIRS.items():
            arm = name.split('_vs_', 1)[0]
            left, right = f'{policy}/{arm}', f'{policy}/{against}'
            comparisons[f'{left} vs {right}'] = bootstrap(data, errors[right], errors[left])
    best = min(validation, key=lambda key: validation[key]['selection_score'])
    atomic_json(args.output / 'results.json', {'seed': SCREEN_SEED, 'threshold': GATE,
                'dataset_fingerprint': data.fingerprint, 'validation': validation, 'matched_comparisons': comparisons,
                'area_thickness_prediction_sha256': sha256(path), 'model_sha256': model_hashes,
                'fit_history': {name: values[4] for name, values in outputs.items()},
                'lowest_score': validation[best]['selection_score'], 'lowest_arm': best,
                'other_seeds_started': [], 'historical_test_inference_runs': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--preceding', type=Path, default=PREVIOUS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use a positive epoch count.')
    run(args)
