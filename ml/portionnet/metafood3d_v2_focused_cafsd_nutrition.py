"""Evaluate directed CAFSD and empirical nutrient priors with supervised RGB geometry."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_deep_portion_pairs import references
from .metafood3d_v2_direct_geometry import context, predict, spatial_maps
from .metafood3d_v2_direct_geometry_labels import OUTPUT as GEOMETRY
from .metafood3d_v2_focused_cafsd import ARMS, OUTPUT, balanced_embedding, classifier
from .metafood3d_v2_portion_difference import training_pairs, validation_summary, weight_ledger
from .metafood3d_v2_under25 import ASSETS, GATE, OUTPUT as PREVIOUS, PREPARED, SCREEN_SEED, VIEWS, Study
from .metafood3d_v2_under30 import save_predictions
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_validation import bootstrap, independent_metrics


PRIOR_RECIPES = ('per_specimen', 'per_code', 'per_code_and_appearance')
QUANTILES = (.35, .5, .65)
GEOMETRY_STRENGTHS = {'original': (0., 0.), 'geometry_both': (.5, .5), 'geometry_weight': (0., .5)}
THE_GEOMETRY_MODEL = 'box_depth_direct'
BRANCH_WEIGHT = .50


def load_classifiers(study, path, raw):
    data = study.data
    ledger = path / 'probabilities.npz'
    record = read_json(path / 'results.json')
    if (record['seed'] != SCREEN_SEED or record['dataset_fingerprint'] != data.fingerprint
            or record['oof_and_development_probabilities_sha256'] != sha256(ledger)):
        raise ValueError('The paired classifier stage does not match the prepared development split.')
    active = torch.as_tensor(np.bincount(data.classes[data.train], minlength=len(data.labels)) > 0,
                             device=study.device)
    with np.load(ledger, allow_pickle=False) as arrays:
        if not np.array_equal(arrays['train_objects'], data.train) or not np.array_equal(
                arrays['development_objects'], data.val):
            raise ValueError('Classifier output object order changed.')
        oof, development = {}, {}
        for name in ARMS:
            oof[name] = study.tensor(arrays[f'{name}_train'])
            development[name] = study.tensor(arrays[f'{name}_dev'])
            if not all(torch.isfinite(x).all() and torch.allclose(x.sum(-1), torch.ones_like(x[..., 0]), atol=2e-6)
                       for x in (oof[name], development[name])):
                raise ValueError(f'Invalid probability output for {name}.')
            source = path / f'{name}.pt'
            if sha256(source) != record['checkpoint_sha256'][name]:
                raise ValueError('CAFSD classifier checkpoint changed after training.')
            saved = torch.load(source, weights_only=True, map_location=study.device)
            model = classifier(raw.shape[-1], len(data.labels)).to(study.device).eval()
            model.load_state_dict(saved['head'])
            features = ((raw[data.val] - saved['in_domain_center']) / saved['in_domain_scale']).clamp(-6., 6.)
            with torch.inference_mode():
                restored = (model(features).masked_fill(~active, -torch.inf) / saved['temperature']).softmax(-1)
            if not torch.allclose(restored, development[name], atol=3e-7, rtol=3e-6):
                raise ValueError(f'Checkpoint cannot replay the classifier probabilities for {name}.')
    return oof, development, active, record


def code_ids(data, groups):
    ids = np.full(len(data.objects), -1, dtype=np.int64)
    for idx, rows in enumerate(groups.values()):
        ids[rows] = idx
    if (ids[data.train] < 0).any():
        raise ValueError('Training nutrition metadata is missing a food code.')
    return ids


def peer_weights(study, probability, fitted, codes, recipe, similarity=None):
    known = torch.as_tensor(study.data.classes[fitted], device=study.device)
    if recipe == 'per_specimen':
        counts = known.bincount(minlength=len(study.data.labels))
        return probability[..., known] / counts[known]
    local_codes = torch.as_tensor(codes[fitted], device=study.device)
    within = 1 / local_codes.bincount()[local_codes].float()
    evidence = within.expand_as(probability[..., known])
    if recipe == 'per_code_and_appearance':
        evidence = evidence * (4. * (similarity - 1)).exp()
    known = known.expand_as(evidence)
    summed = torch.zeros_like(probability).scatter_add(-1, known, evidence)
    return probability.gather(-1, known) * evidence / summed.gather(-1, known).clamp_min(1e-9)


def quantile(weights, values, fraction):
    order = values.argsort()
    cumulative = weights[..., order].cumsum(-1)
    index = (cumulative < fraction * cumulative[..., -1:]).sum(-1).clamp_max(len(order) - 1)
    return values[order[index]]


def similarity(raw, fit, query):
    unit = balanced_embedding(raw, fit)
    return unit[query] @ F.normalize(unit[fit].mean(1), dim=-1).T


def fit_priors(study, folder, raw, oof, codes, small, large):
    data = study.data
    targets = study.tensor(data.targets[data.train, 1])
    weights = study.tensor(study.labels_g[data.train])
    loc = np.full(len(data.objects), -1)
    loc[data.train] = np.arange(len(data.train))
    shapes = len(data.train), VIEWS
    methods = [(name, q) for name in PRIOR_RECIPES for q in QUANTILES]
    rows, selected = {}, {}
    estimates = {arm: torch.zeros((len(methods), *shapes), device=study.device) for arm in ARMS}
    for fitted, held in data.folds(SCREEN_SEED):
        lik = similarity(raw, fitted, held)
        g, e = study.tensor(study.labels_g[fitted]), study.tensor(data.targets[fitted, 1])
        for arm in ARMS:
            p = oof[arm][loc[held]]
            seq = []
            for name in PRIOR_RECIPES:
                weight = peer_weights(study, p, fitted, codes, name, lik)
                seq.extend(quantile(weight, e / g, q) for q in QUANTILES)
            estimates[arm][:, loc[held]] = torch.stack(seq)
    small_set, large_set = weights <= small, weights >= large
    scale = targets.mean()
    for arm, density in estimates.items():
        error = (density * weights[None, :, None] - targets[None, :, None]).abs()
        mae = error.mean((1, 2))
        heavy = error[:, large_set].mean((1, 2))
        small_mape = (error[:, small_set] / targets[None, small_set, None]).mean((1, 2))
        score = .55 * mae / scale + .30 * heavy / scale + .15 * small_mape
        rows[arm] = [{'recipe': recipe, 'density_quantile': frac, 'energy_equivalent_mae_kcal': float(mae[i]),
                      'large_energy_equivalent_mae_kcal': float(heavy[i]), 'small_energy_equivalent_mape': float(small_mape[i] * 100),
                      'criterion': float(score[i])} for i, (recipe, frac) in enumerate(methods)]
        selected[arm] = rows[arm][int(score.argmin())]
        winner = selected[arm]
        print(f"{arm}: training OOF prior {winner['recipe']}, q={winner['density_quantile']:.2f}, "
              f"density-equivalent MAE {winner['energy_equivalent_mae_kcal']:.2f} kcal.", flush=True)
    predictions = folder / 'training-oof-density.npz'
    np.savez_compressed(predictions, training_objects=data.train, **{
        arm: value.cpu().numpy() for arm, value in estimates.items()})
    atomic_json(folder / 'prior-selection.json',
                {'seed': SCREEN_SEED, 'methods': [list(x) for x in methods], 'selected': selected, 'rows': rows,
                 'small_training_cutoff_g': small, 'large_training_cutoff_g': large,
                 'criterion': '.55*energy-equivalent MAE/train mean kcal + .30*large energy-equivalent MAE/train mean kcal + .15*small MAPE',
                 'true_mass_usage': 'Training OOF cost only; absolute mass at inference comes from RGB',
                 'training_oof_density_sha256': sha256(predictions)})
    return selected


def geometry_correction(study, args, reference, source):
    data = study.data
    config = read_json(args.geometry / 'protocol.json')
    result = read_json(args.geometry / 'results.json')
    path = args.geometry / THE_GEOMETRY_MODEL / 'final.pt'
    if (config['dataset_fingerprint'] != data.fingerprint or config['seed'] != SCREEN_SEED
            or config['development_geometry_rows_read'] != 0 or config['reference'] != source
            or sha256(path) != result['validation'][THE_GEOMETRY_MODEL]['checkpoint_sha256']):
        raise ValueError('The geometry checkpoint is not the verified seed-7 point-cloud/depth model.')
    spatial, normalization = spatial_maps(study)
    image_context, _, summary = context(study)
    if (normalization['image_weights_sha256'] != config['sam2_sha256'] or
            summary['amount_cache_sha256'] != config['rgb_context_sha256']):
        raise ValueError('Geometry replay input weights changed.')
    delta = predict(study, THE_GEOMETRY_MODEL, spatial, image_context, path)
    v0, w0, energy, legacy, _ = reference
    v, w = np.moveaxis(np.exp(.5 * delta), -1, 0)
    volume = v0 * v
    gram = w0 * w
    kcal = energy * w + legacy * np.sqrt(v * w)
    estimate, _ = independent_metrics(data, np.stack((volume, kcal), -1))
    previous = result['validation'][f'{THE_GEOMETRY_MODEL}_half']
    if any(abs(estimate[key] - previous[key]) > 2e-6 for key in estimate):
        raise ValueError('The combined geometry replay deviates from the published original RGB predictions.')
    print(f"Replayed supervised RGB geometry, original half-strength score {estimate['selection_score']:.6f}.", flush=True)
    return delta, {'checkpoint_sha256': sha256(path), 'supervision_provenance': config['geometry_provenance'],
                   'extent_training_objects': config['geometric_label_objects'], 'depth_training_views': config['depth_label_frames'],
                   'geometry_checkpoint_seed': SCREEN_SEED, 'half_strength_previous_score': previous['selection_score']}


def calculate(study, references_rgb, offset, raw, classifiers, existing, codes, chosen, small):
    data = study.data
    v0, w0, base, legacy, _ = references_rgb
    kcal = study.tensor(data.targets[data.train, 1])
    v = study.tensor(data.targets[data.train, 0])
    w = study.tensor(study.labels_g[data.train])
    calories, bulk = kcal / w, w / v
    lik = similarity(raw, data.train, data.val)
    combined = {name: .65 * existing + .35 * p for name, p in classifiers.items()}
    predictions = {}
    model_inputs = {}
    for branch, (volume_strength, weight_strength) in GEOMETRY_STRENGTHS.items():
        v_factor, w_factor = (np.exp(offset[..., 0] * volume_strength), np.exp(offset[..., 1] * weight_strength))
        volume, grams, conventional = v0 * v_factor, w0 * w_factor, 2 * base * w_factor
        volume_gpu, mass_gpu = study.tensor(volume), study.tensor(grams)
        predictions[f'{branch}/calibrated_density'] = volume, conventional, grams
        predictions[f'{branch}/previous_cafsd'] = volume, .50 * conventional + legacy * np.sqrt(v_factor * w_factor), grams
        for name, p in combined.items():
            selected = chosen[name]
            choices = [('original_prior', 'per_specimen', .5),
                       ('selected_prior', selected['recipe'], selected['density_quantile'])]
            for setup, method, q in choices:
                weight = peer_weights(study, p, data.train, codes, method, lik)
                d, rho = quantile(weight, calories, q), quantile(weight, bulk, .5)
                inferred_mass = (volume_gpu * mass_gpu * rho).sqrt()
                prior = (inferred_mass * d).cpu().numpy()
                predictions[f'{branch}/{name}_{setup}'] = volume, (1 - BRANCH_WEIGHT) * conventional + BRANCH_WEIGHT * prior, grams
                if branch == 'geometry_both' and setup == 'selected_prior' and name.startswith('focused'):
                    # Assess a density-consistency filter with the same predicted V and W.
                    implied = (mass_gpu / volume_gpu).clamp_min(1e-5).log()
                    distance = implied[..., None] - bulk.clamp_min(1e-5).log()
                    weighted = weight * (-.5 * (distance / .70).square()).exp().clamp_min(.02)
                    estimate = quantile(weighted, calories, q)
                    predicted_energy = (mass_gpu * estimate).cpu().numpy()
                    width = quantile(weighted, calories.log(), .75) - quantile(weighted, calories.log(), .25)
                    confidence = .25 + .35 / (1. + width)
                    protect = (.5 + .5 * (mass_gpu / small).clamp(0., 1.))
                    share = (confidence * protect).cpu().numpy()
                    predictions[f'{branch}/{name}_density_consistency'] = (
                        volume, conventional * (1 - share) + predicted_energy * share, grams)
                    model_inputs[f'{name}_mean_consistency_prior_share'] = float(share.mean())
    return predictions, combined, model_inputs


def subgroup_info(study, args, plans, posteriors, active, small, large, density_cut):
    data = study.data
    label = training_mass(replace(data, train=data.val))
    m = label[data.val]
    e = data.targets[data.val, 1].astype(np.float64)
    masks = {'small': m <= small, 'large': m >= large, 'high_density': e / m >= density_cut}
    output = args.output / 'evaluation'
    object_rows, stats, errors = [], {}, {}
    for key, (volume, kcal, weight) in plans.items():
        family, name = key.split('/')
        here = output / family / name
        here.mkdir(parents=True, exist_ok=True)
        prediction = np.stack((volume, kcal), axis=-1)
        row = validation_summary(data, prediction, weight, label, large)
        ledger, grams = here / 'validation-rgb-predictions.csv', here / 'validation-weight-predictions.csv'
        save_predictions(ledger, data, prediction, data.val)
        weight_ledger(grams, data, weight, label)
        absolute = np.abs(prediction - data.targets[data.val, None])
        errors[key] = absolute
        row.update({f'{tag}_{stat}': value for tag, mask in masks.items() for stat, value in (
            ('objects', int(mask.sum())),
            ('energy_mae_kcal', float(absolute[mask, :, 1].mean())),
            ('energy_mape_pct', float(100 * (absolute[mask, :, 1] / e[mask, None]).mean())),
            ('volume_mae_ml', float(absolute[mask, :, 0].mean())))})
        record = {**row, 'prediction_sha256': sha256(ledger), 'weight_predictions_sha256': sha256(grams)}
        stats[key] = record
        object_rows.extend({'arm': key, 'object_id': data.objects[idx]['object_id'],
                            'reference_weight_g': float(m[i]), 'reference_energy_kcal': float(e[i]),
                            'volume_mae_ml': float(absolute[i, :, 0].mean()), 'energy_mae_kcal': float(absolute[i, :, 1].mean())}
                           for i, idx in enumerate(data.val))
        print(f"{key}: score {record['selection_score']:.6f}, energy {record['energy_mae_kcal']:.2f}, "
              f"large {record['large_energy_mae_kcal']:.2f}, small MAPE {record['small_energy_mape_pct']:.1f}%.", flush=True)
    save_csv(args.output / 'object-errors.csv', object_rows)
    truth = torch.as_tensor(data.classes[data.val], device=study.device)[:, None]
    class_audit = {}
    for name, scores in posteriors.items():
        predicted = scores.argmax(-1)
        right = predicted == truth
        density = data.targets[data.train, 1] / study.labels_g[data.train]
        class_prior = np.full(len(data.labels), np.median(density), dtype=np.float32)
        for index in active.nonzero().flatten().cpu().tolist():
            class_prior[index] = np.median(density[data.classes[data.train] == index])
        error = np.abs(class_prior[predicted.cpu().numpy()] * m[:, None] - e[:, None])
        class_audit[name] = {'top1': float(right.float().mean()), 'density_error_at_predicted_class_kcal': float(error.mean())}
    return stats, errors, class_audit


def run(args):
    study = Study.load(args.prepared, args.output)
    seed_everything(SCREEN_SEED)
    data = study.data
    prior_stage = args.output / 'classification'
    raw = study.tensor(np.load(args.assets / 'imagenet-crop.npy', allow_pickle=False))
    oof, dev, active, catalog = load_classifiers(study, prior_stage, raw)
    prior_weights = study.labels_g[data.train]
    small, large = np.quantile(prior_weights, [.25, .75]).tolist()
    density_cut = float(np.quantile(data.targets[data.train, 1] / prior_weights, .75))
    _, codebook, _ = training_pairs(data, study.labels_g)
    codes = code_ids(data, codebook)
    chosen = fit_priors(study, args.output, raw, oof, codes, small, large)
    reference, ref_sha = references(study, args.assets, args.preceding)
    delta, geometry = geometry_correction(study, args, reference, ref_sha)
    old = (study.tensor(study.logits[data.val]).masked_fill(~active, -torch.inf) / .75).softmax(-1)
    plans, probabilities, extra = calculate(study, reference, delta, raw, dev, old, codes, chosen, small)
    record, errors, class_audit = subgroup_info(study, args, plans, probabilities, active, small, large, density_cut)
    matches = {}
    for branch in GEOMETRY_STRENGTHS:
        for name, ref in (('uniform_cafsd_original_prior', 'metafood_only_original_prior'),
                          ('focused_cafsd_original_prior', 'uniform_cafsd_original_prior'),
                          ('focused_energy_cost_original_prior', 'focused_cafsd_original_prior'),
                          ('focused_cafsd_selected_prior', 'focused_cafsd_original_prior'),
                          ('focused_energy_cost_selected_prior', 'focused_energy_cost_original_prior')):
            a, b = f'{branch}/{name}', f'{branch}/{ref}'
            matches[f'{a} vs {b}'] = bootstrap(data, errors[b], errors[a])
    replay = args.output / 'rgb-predicted-geometry.npz'
    np.savez_compressed(replay, correction=delta, development_indices=data.val, baseline_volume=reference[0],
                        baseline_grams=reference[1], half_calibrated_kcal=reference[2], half_previous_cafsd_kcal=reference[3])
    best = min(record, key=lambda key: record[key]['selection_score'])
    geometry_best = min((key for key in record if key.startswith('geometry_')), key=lambda name: record[name]['selection_score'])
    preceding = read_json(args.preceding / 'verified-gate.json')['best']
    atomic_json(args.output / 'results.json',
                {'seed': SCREEN_SEED, 'threshold': GATE, 'dataset_fingerprint': data.fingerprint,
                 'source_sha256': sha256(Path(__file__)), 'previous_best': preceding['selection_score'],
                 'primary_geometry_variant': 'geometry_both', 'geometry_strengths': GEOMETRY_STRENGTHS,
                 'geometry_replay': geometry, 'geometry_ledger_sha256': sha256(replay),
                 'original_cafsd_reference': ref_sha, 'classifier_source_sha256': catalog['protocol_source_sha256'],
                 'kcal_per_gram_train_q75': density_cut, 'mass_cutoffs_g': [small, large], 'food_code_groups': len(codebook),
                 'prior_blend': BRANCH_WEIGHT, 'output_geometry_uses_single_original_rgb': True,
                 'probe_parameters': extra, 'probability_weights_original_and_new': [.65, .35],
                 'classification': class_audit, 'validation': record, 'matched_comparisons': matches,
                 'best_arm': best, 'best_geometry_arm': geometry_best, 'other_seeds_started': [],
                 'development_depth_or_point_cloud_inputs': 0, 'historical_test_inference_runs': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--geometry', type=Path, default=GEOMETRY)
    parser.add_argument('--preceding', type=Path, default=PREVIOUS)
    run(parser.parse_args())
