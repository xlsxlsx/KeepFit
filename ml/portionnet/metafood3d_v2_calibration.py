"""Test mass correction, then energy-density calibration, using the original split."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT as REFERENCE, SCREEN_SEED, VIEWS
from .metafood3d_v2_under30 import foreground_cache, kernel_features, mean_and_std, metrics, save_predictions
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_geometry import training_labels
from .metafood3d_v2_under30_rebalance import crop_embeddings
from .metafood3d_v2_validation import read_ledger
from .metafood3d_v2_under30_rgb import ASSETS
from .metafood3d_v2_under30_semantics import appearance_kernel, ridge

OUTPUT = Path('research/portionnet/metafood3d-v2-calibration-v1')
AUDIT = Path('research/portionnet/metafood3d-v2-next-v1/seed7-energy-error-audit.json')
PENALTIES = (.1, .5, 2., 8.)
STRENGTHS = (.25, .5, 1.)
RESIDUAL_PENALTIES = (.03, .15, .6)


@dataclass
class Inputs:
    data: Development
    log_labels: torch.Tensor
    shape: torch.Tensor
    appearance: list
    amounts: torch.Tensor
    logits: torch.Tensor
    baseline: np.ndarray
    device: torch.device

    @property
    def mass(self):
        return self.amounts[..., 2]

    @property
    def density(self):
        # Preserve the exact incumbent energy, including its output clamp.
        return self.amounts[..., 1] / self.mass


@torch.inference_mode()
def incumbent(args, data, device, sha):
    path = args.output / 'incumbent.npz'
    stamp = {'dataset_fingerprint': data.fingerprint, 'energy_checkpoint_sha256': sha,
             'input_projection_sha256': sha256(REFERENCE / 'spatial-projection.pt')}
    if path.exists() and path.with_suffix('.json').exists() and read_json(path.with_suffix('.json')) == stamp:
        with np.load(path, allow_pickle=False) as stored:
            return tuple(torch.as_tensor(stored[name], device=device) for name in ('amounts', 'logits'))
    source = REFERENCE / 'runs/spatial_crop_full_tune/best.pt'
    state = torch.load(source, map_location='cpu', weights_only=True)
    crop, full = crop_embeddings(args, data, device, REFERENCE / 'spatial-projection.pt', state['encoder'])
    values = unit_chunks(torch.cat((crop, full), -1))
    head = state['head']
    model = PortionExperts(head['shape_mean'], head['shape_std'], head['prior'], 0.).to(device).eval()
    model.load_state_dict(head)
    outline = torch.as_tensor(foreground_cache(data, REFERENCE), device=device).flatten(0, 1)
    amounts, logits = [], []
    for selection in torch.arange(len(crop), device=device).split(48):
        p, y = model(values[selection], outline[selection])
        amounts.append(y.exp().cpu().numpy())
        logits.append(p.cpu().numpy())
    arrays = {name: np.concatenate(parts).reshape(len(data.objects), VIEWS, -1)
              for name, parts in (('amounts', amounts), ('logits', logits))}
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    atomic_json(path.with_suffix('.json'), stamp)
    return tuple(torch.as_tensor(arrays[name], device=device) for name in ('amounts', 'logits'))


def load_inputs(args):
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    audit = read_json(AUDIT)
    previous = read_json(REFERENCE / 'verified-results.json')
    checkpoint = REFERENCE / 'runs/spatial_crop_full_tune/best.pt'
    pin = sha256(checkpoint)
    if audit['dataset_fingerprint'] != data.fingerprint or audit['energy_checkpoint_sha256'] != pin:
        raise ValueError('The experiment does not match the audited split and checkpoint.')
    baseline_path = REFERENCE / previous['best']['predictions']
    if sha256(baseline_path) != previous['best']['predictions_sha256'] or previous['best']['seed'] != SCREEN_SEED:
        raise ValueError('The previous validation ledger changed.')
    with baseline_path.open(encoding='utf-8', newline='') as stream:
        baseline = read_ledger(stream, data)
    amounts, logits = incumbent(args, data, device, pin)
    if amounts.shape != (len(data.objects), VIEWS, 4) or logits.shape != (len(data.objects), VIEWS, len(data.labels)):
        raise ValueError('Cached incumbent output dimensions changed.')
    if not np.allclose(amounts[data.val, :, 1].cpu(), baseline[..., 1], rtol=5e-5, atol=5e-4):
        raise ValueError('Current energy inference does not replay the previous best.')
    features = torch.as_tensor(foreground_cache(data, REFERENCE), device=device)
    crop = torch.as_tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False), device=device)
    spatial = torch.as_tensor(np.load(args.assets / 'spatial-texture.npy', allow_pickle=False), device=device)
    return Inputs(data, training_labels(data, device), features, [crop[..., :768], spatial], amounts, logits,
                  baseline, device)


def geometry_kernel(features, train, query):
    center, scale = mean_and_std(features[train])
    standard = (features - center) / scale
    anchor = standard[train].mean(1)
    return (kernel_features(anchor, anchor, True), kernel_features(standard[query], anchor, True),
            {'mean': center.cpu(), 'scale': scale.cpu(), 'anchors': anchor.cpu()})


def conditional_residual(features, base, expected, weights, train, query, penalty):
    center, scale = mean_and_std(features[train])
    x = ((features[train] - center) / scale).clamp(-4, 4)
    z = ((features[query] - center) / scale).clamp(-4, 4)
    model = nn.Linear(x.shape[-1], 1, device=x.device)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=70, line_search_fn='strong_wolfe')
    average = (expected[train].exp() * weights[train]).mean().clamp_min(1e-6)
    target = expected[train, None].expand_as(base[train])

    def objective():
        optimizer.zero_grad()
        update = .55 * model(x).squeeze(-1).tanh()
        logs = base[train] + update
        absolute = (logs.exp() - target.exp()) * weights[train, None] / average
        loss = (.35 * F.smooth_l1_loss(logs, target, beta=.20) +
                F.smooth_l1_loss(absolute, torch.zeros_like(absolute), beta=.04) +
                penalty * model.weight.square().sum() + .03 * model.bias.square().sum())
        loss.backward()
        return loss

    optimizer.step(objective)
    with torch.inference_mode():
        correction = .55 * model(z).squeeze(-1).tanh()
        prediction = (base[query] + correction).exp()
    return prediction, {'mean': center.cpu(), 'scale': scale.cpu(),
                        'parameters': {key: value.detach().cpu() for key, value in model.state_dict().items()}}


def mass_candidates(i, train, query):
    shape, baseline, labels = i.shape, i.mass, i.log_labels
    visual_g, visual_q, visual_state = appearance_kernel(i.appearance, train, query)
    outline_g, outline_q, outline_state = geometry_kernel(shape[..., :16], train, query)
    weights = torch.tensor(PENALTIES, device=i.device)
    expected = labels[:, 2]
    scale = 1.5 * shape[..., 0]
    shared_g, shared_q = visual_g + .35 * outline_g, visual_q + .35 * outline_q
    direct, a, c = ridge(shared_g, shared_q, (expected[train] - scale[train].mean(1))[:, None], weights)
    box, b, k = ridge(outline_g, outline_q, (labels[train, 3] - scale[train].mean(1))[:, None], weights)
    packing, p, q = ridge(visual_g, visual_q, (expected[train] - labels[train, 3])[:, None], weights)
    candidates = {}
    common = {'appearance': [(center.cpu(), anchor.cpu()) for center, anchor in visual_state], 'outline': outline_state}
    for index, penalty in enumerate(PENALTIES):
        for name, logs, state in (('rgb_scale', direct[index], {'coefficients': a[index].cpu(), 'intercept': c.cpu()}),
                                  ('box_supervised', box[index] + packing[index],
                                   {'box_coefficients': b[index].cpu(), 'box_intercept': k.cpu(),
                                    'packing_coefficients': p[index].cpu(), 'packing_intercept': q.cpu()})):
            grams = (scale[query] + logs.squeeze(-1)).clamp(-6, 9).exp()
            for mix in STRENGTHS:
                candidates[f'{name}-{penalty:g}-{mix:g}'] = (
                    (1 - mix) * baseline[query] + mix * grams,
                    {**common, **state, 'regularization': penalty, 'mix': mix})
    confidence = i.logits.softmax(-1).amax(-1)
    design = torch.cat([shape[..., :16], baseline.log()[..., None], i.amounts[..., :1].log(), confidence[..., None]], -1)
    true_density = (labels[:, 1] - labels[:, 2]).exp()
    for penalty in RESIDUAL_PENALTIES:
        candidates[f'weight_residual-{penalty:g}'] = conditional_residual(design, baseline.log(), expected, true_density,
                                                                         train, query, penalty)
    return candidates


def density_context(baseline, logits, expected, classes, train):
    counts = np.bincount(classes[train], minlength=logits.shape[-1])
    medians = torch.zeros(len(counts), device=baseline.device)
    for k in np.flatnonzero(counts):
        medians[k] = expected[train[classes[train] == k]].median()
    present = torch.as_tensor(counts > 0, device=baseline.device)
    probabilities = logits.softmax(-1)
    confidence, label = probabilities.max(-1)
    anchor = torch.where(present[label], medians[label], baseline.log())
    prior = torch.where(present.view(1, 1, -1), probabilities, torch.zeros_like(probabilities))
    soft = (prior @ medians) / prior.sum(-1).clamp_min(1e-7)
    spread = (prior * (medians - soft[..., None]).square()).sum(-1).sqrt()
    design = torch.stack([baseline.log(), anchor, soft, spread, confidence], dim=-1)
    return design, anchor, confidence, medians, present


def density_candidates(i, train, query):
    baseline, labels = i.density, i.log_labels
    expected = labels[:, 1] - labels[:, 2]
    design, anchor, confidence, medians, present = density_context(baseline, i.logits, expected, i.data.classes, train)
    candidates = {}
    for threshold in (.4, .65, .8):
        factor = ((confidence[query] - threshold) / (1 - threshold)).clamp(0, 1)
        for mix in STRENGTHS:
            logs = baseline[query].log().lerp(anchor[query], factor * mix)
            candidates[f'category-quantile-{threshold:g}-{mix:g}'] = (
                logs.exp(), {'median_log_density': medians.cpu(), 'present': present.cpu(),
                             'confidence_start': threshold, 'mix': mix})
    for penalty in RESIDUAL_PENALTIES:
        value, state = conditional_residual(design, baseline.log(), expected, labels[:, 2].exp(), train, query, penalty)
        candidates[f'density_residual-{penalty:g}'] = (value, {**state, 'median_log_density': medians.cpu(),
                                                                 'present': present.cpu()})
    gram, cross, source = appearance_kernel(i.appearance, train, query)
    logs, fit, offset = ridge(gram, cross, expected[train, None], torch.tensor(PENALTIES, device=i.device))
    common = {'appearance': [(center.cpu(), anchors.cpu()) for center, anchors in source], 'intercept': offset.cpu()}
    for a, penalty in enumerate(PENALTIES):
        fitted = logs[a, ..., 0].clamp(-6, 9).exp()
        for mix in STRENGTHS:
            candidates[f'density_texture-{penalty:g}-{mix:g}'] = (
                (1 - mix) * baseline[query] + mix * fitted, {**common, 'coefficients': fit[a].cpu(), 'mix': mix})
    return candidates


def summarize_component(i, predicted, other, indices, stage):
    label = i.log_labels[indices]
    truth = label[:, 2] if stage == 'mass' else label[:, 1] - label[:, 2]
    target = truth.exp()[:, None]
    observed = label[:, 1].exp()[:, None]
    return {'component_mae': float((predicted - target).abs().mean()),
            'energy_mae_kcal': float((predicted * other - observed).abs().mean())}


def write_review(args, i, stage, mass_ledger, density_ledger, calibration, validation_prediction):
    data = i.data
    energy = mass_ledger * density_ledger
    prediction = np.column_stack((i.baseline[..., 0].reshape(-1), energy.cpu().numpy().reshape(-1))).reshape(
        len(data.val), VIEWS, 2)
    if not np.allclose(validation_prediction, prediction, rtol=1e-6, atol=3e-5):
        raise ValueError('Mismatch between calibrated components and stage output.')
    path = args.output / f'{stage}-validation.csv'
    save_predictions(path, data, prediction, data.val)
    calibration['prediction_sha256'] = sha256(path)
    atomic_json(args.output / f'{stage}-results.json', calibration)


def run_stage(args, i, stage, other_oof, other_validation):
    data = i.data
    generate = mass_candidates if stage == 'mass' else density_candidates
    reference = i.mass if stage == 'mass' else i.density
    folds = data.folds(SCREEN_SEED)
    oof, group_ids = {}, []
    for n, (train, query) in enumerate(folds, 1):
        if np.intersect1d(train, query).size or np.intersect1d(data.val, query).size:
            raise ValueError('Invalid grouped fold.')
        for key, (prediction, _) in generate(i, train, query).items():
            if key not in oof:
                oof[key] = torch.zeros_like(reference)
            oof[key][query] = prediction
        group_ids.append([data.objects[k]['object_id'] for k in query])
        print(f'{stage} completed group {n}/{len(folds)}.', flush=True)
    ranked = [{'recipe': name, **summarize_component(i, values[data.train], other_oof[data.train], data.train, stage)}
              for name, values in oof.items()]
    ranked.sort(key=lambda row: (row['energy_mae_kcal'], row['component_mae'], row['recipe']))
    winner = ranked[0]['recipe']
    selection = {'seed': SCREEN_SEED, 'selection_rule': 'Minimum pooled training-fold energy MAE with other component fixed',
                 'cv_scope': 'Only new calibrators and priors are fitted inside the folds. The incumbent encoder and head '
                             'were previously trained on all training objects and are fixed inputs to this comparison.',
                 'groups': group_ids, 'selected_recipe': winner, 'training_cv': ranked,
                 'control_cv': summarize_component(i, reference[data.train], other_oof[data.train], data.train, stage)}
    atomic_json(args.output / f'{stage}-selection.json', selection)
    estimate, parameters = generate(i, data.train, data.val)[winner]
    model_path = args.output / f'{stage}-calibrator.pt'
    atomic_checkpoint(model_path, {'stage': stage, 'seed': SCREEN_SEED, 'recipe': winner, 'parameters': parameters,
                                   'train_objects': [data.objects[k]['object_id'] for k in data.train],
                                   'dataset_fingerprint': data.fingerprint})
    candidate = np.stack((i.baseline[..., 0], (estimate * other_validation).cpu().numpy()), -1)
    control = np.stack((i.baseline[..., 0], (reference[data.val] * other_validation).cpu().numpy()), -1)
    diagnostic = metrics(data, candidate, data.val)
    control_metrics = metrics(data, control, data.val)
    accepted = diagnostic['selection_score'] < control_metrics['selection_score']
    result = {'seed': SCREEN_SEED, 'stage': stage, 'selected_recipe': winner, 'validation': diagnostic,
              'validation_control': control_metrics, 'accepted': accepted, 'checkpoint_sha256': sha256(model_path),
              'candidate_passes_gate': diagnostic['selection_score'] <= GATE}
    mass_val, density_val = (estimate, other_validation) if stage == 'mass' else (other_validation, estimate)
    write_review(args, i, stage, mass_val, density_val, result, candidate)
    print(f"{stage} {winner}: score {diagnostic['selection_score']:.8f}, energy {diagnostic['energy_mae_kcal']:.3f}; "
          f"control {control_metrics['selection_score']:.8f}.", flush=True)
    return (oof[winner], estimate, result) if accepted else (reference, reference[data.val], result)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    inputs = load_inputs(args)
    data = inputs.data
    config = {'seed': SCREEN_SEED, 'gate': GATE, 'dataset_fingerprint': data.fingerprint,
              'fit_objects': len(data.train), 'validation_objects': len(data.val),
              'stages': ['mass', 'density'], 'penalties': PENALTIES, 'mix_strengths': STRENGTHS,
              'residual_penalties': RESIDUAL_PENALTIES, 'source_sha256': sha256(Path(__file__))}
    atomic_json(args.output / 'protocol.json', config)
    mass_oof, mass_val, mass_result = run_stage(args, inputs, 'mass', inputs.density, inputs.density[data.val])
    _, density_val, density_result = run_stage(args, inputs, 'density', mass_oof, mass_val)
    optimal = np.stack((inputs.baseline[..., 0], (mass_val * density_val).cpu().numpy()), -1)
    outcome = metrics(data, optimal, data.val)
    save_predictions(args.output / 'selected-validation.csv', data, optimal, data.val)
    gate = {'seed': SCREEN_SEED, 'threshold': GATE, 'score': outcome['selection_score'], 'passed': outcome['selection_score'] <= GATE,
            'selected_recipe': {'mass': mass_result['selected_recipe'] if mass_result['accepted'] else 'incumbent',
                                'density': density_result['selected_recipe'] if density_result['accepted'] else 'incumbent'},
            'original_validation': metrics(data, inputs.baseline, data.val), 'validation': outcome,
            'historical_test_inference_runs': 0, 'started_other_seeds': [],
            'selected_predictions_sha256': sha256(args.output / 'selected-validation.csv')}
    atomic_json(args.output / 'gate.json', gate)
    print(f"Selected seed-7 score {outcome['selection_score']:.8f}; threshold {GATE:.3f}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
