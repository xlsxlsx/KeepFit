"""Measure the effect of matched within-food log-weight differences on single RGB."""

import argparse
from copy import deepcopy
from dataclasses import replace
import hashlib
from io import BytesIO
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state
from .common import seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_calibration import OUTPUT as CALIBRATION
from .metafood3d_v2_validation import density_design, residual
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_smoke import XLSX_NS
from .metafood3d_v2_under30 import Development, GATE, OUTPUT as REFERENCE, SCREEN_SEED, VIEWS
from .metafood3d_v2_under30 import foreground_cache, metrics, save_predictions
from .metafood3d_v2_under30_experts import PortionExperts
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import training_mass
from .metafood3d_v2_under30_rebalance import crop_embeddings
from .metafood3d_v2_validation import read_ledger
from .metafood3d_v2_under30_rgb import ASSETS

OUTPUT = Path('research/portionnet/metafood3d-v2-portion-difference-v1')
AUDIT = Path('research/portionnet/metafood3d-v2-next-v2/seed7-direction-diagnostics.json')
PARENT = REFERENCE / 'runs/spatial_crop_full_tune/best.pt'
PROJECTION = REFERENCE / 'spatial-projection.pt'
ARMS = {'absolute': 0., 'absolute_and_difference': .5}
PAIR_RATIO = 1.5
BATCH = 128
PAIR_BATCH = 24
HEAD_LR = .00016
EPOCHS = 24


def training_pairs(data, mass):
    manifest = read_json(data.root / 'dataset.json')
    with ZipFile(manifest['archive']) as archive:
        workbook = archive.read(manifest['audit']['workbook_member'])
    if hashlib.sha256(workbook).hexdigest() != manifest['audit']['workbook_sha256']:
        raise ValueError('Nutrition annotations differ from the prepared data.')
    with ZipFile(BytesIO(workbook)) as archive:
        strings = [''.join(t.text or '' for t in row.findall('.//m:t', XLSX_NS))
                   for row in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        sheet = ET.fromstring(archive.read('xl/worksheets/sheet1.xml'))
    rows = {}
    for row in sheet.findall('.//m:row', XLSX_NS):
        cells = {}
        for cell in row:
            value = cell.findtext('m:v', namespaces=XLSX_NS)
            if value is not None:
                cells[cell.get('r').rstrip('0123456789')] = strings[int(value)] if cell.get('t') == 's' else value
        rows[int(row.get('r'))] = cells
    code_column = next(key for key, value in rows[1].items() if value == 'FNDDS Food Code')
    groups = {}
    for index in data.train:
        obj = data.objects[index]
        code = rows[obj['workbook_row']][code_column].strip()
        if not code:
            raise ValueError(f"Missing food code for {obj['object_id']}.")
        groups.setdefault((obj['class_name'], code), []).append(int(index))
    cutoff = float(np.quantile(mass[data.train], .75))
    records = []
    for (cls, code), group in sorted(groups.items()):
        for pair in combinations(group, 2):
            low, high = sorted(pair, key=lambda index: mass[index])
            ratio = float(mass[high]) / float(mass[low])
            if ratio >= PAIR_RATIO:
                records.append({'class_name': cls, 'fndds_code': code, 'low_index': low, 'high_index': high,
                                'low_object': data.objects[low]['object_id'], 'high_object': data.objects[high]['object_id'],
                                'low_g': float(mass[low]), 'high_g': float(mass[high]), 'large_to_small_ratio': ratio,
                                'crosses_large_portion_cutoff': bool(mass[low] < cutoff <= mass[high])})
    if not records or not all(r['low_index'] in data.train and r['high_index'] in data.train for r in records):
        raise ValueError('Invalid distinct-object training pairs.')
    return records, groups, cutoff


def mass_layer(amount):
    model = deepcopy(amount)
    original = model[-1]
    model[-1] = nn.Linear(original.in_features, 1)
    with torch.no_grad():
        model[-1].weight.copy_(original.weight[1:2])
        model[-1].bias.copy_(original.bias[1:2])
    return model


@torch.inference_mode()
def prepared_head_data(args, data, device, parent_hash):
    path = args.output / 'frozen-amount-inputs.npz'
    info = path.with_suffix('.json')
    source = {'dataset_fingerprint': data.fingerprint, 'parent_sha256': parent_hash,
              'projection_sha256': sha256(PROJECTION), 'portion_difference_source_sha256': sha256(Path(__file__))}
    state = torch.load(PARENT, map_location='cpu', weights_only=True)
    head = state['head']
    expert = PortionExperts(head['shape_mean'], head['shape_std'], head['prior'], 0.)
    expert.load_state_dict(head)
    initial = expert.amount.state_dict()
    if path.exists() and info.exists():
        stamp = read_json(info)
        if all(stamp.get(k) == v for k, v in source.items()) and sha256(path) == stamp.get('cache_sha256'):
            with np.load(path, allow_pickle=False) as cache:
                return (*[cache[name].copy() for name in ('features', 'offset')], initial)
    expert.to(device).eval()
    crop, full = crop_embeddings(args, data, device, PROJECTION, state['encoder'])
    visual = unit_chunks(torch.cat((crop, full), -1))
    shape = torch.as_tensor(foreground_cache(data, REFERENCE), device=device).flatten(0, 1)
    parts, offsets = [], []
    for indices in torch.arange(len(shape), device=device).split(48):
        embedding, outline = visual[indices], shape[indices]
        semantic = expert.semantic(embedding[:, :1280])
        probabilities = expert.category(semantic).softmax(-1)
        full = expert.full_frame(embedding[:, 1280:])
        geometry = expert.outline((outline - expert.shape_mean) / expert.shape_std)
        parts.append(torch.cat((semantic, full, geometry), -1).cpu().numpy())
        offsets.append((1.5 * outline[:, 0] + (probabilities @ expert.prior)[:, 1]).cpu().numpy())
    features, offset = np.concatenate(parts), np.concatenate(offsets)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, features=features, offset=offset)
    temporary.replace(path)
    atomic_json(info, {**source, 'cache_sha256': sha256(path)})
    return features, offset, initial


def predict(model, features, offset, indices):
    return (offset[indices] + model(features[indices]).squeeze(-1)).clamp(-6, 9)


@torch.inference_mode()
def predict_views(model, features, offset, objects):
    model.eval()
    view = (torch.as_tensor(objects, device=features.device)[:, None] * VIEWS +
            torch.arange(VIEWS, device=features.device)).flatten()
    return torch.cat([predict(model, features, offset, group).exp() for group in view.split(48)]).cpu().numpy().reshape(-1, VIEWS)


def pair_sampling(rows):
    classes, count = np.unique([r['class_name'] for r in rows], return_counts=True)
    per_class = dict(zip(classes, count, strict=True))
    weights = np.array([1 / per_class[r['class_name']] for r in rows], dtype=np.float64)
    weights /= weights.sum()
    crossed = weights * np.array([r['crosses_large_portion_cutoff'] for r in rows])
    if crossed.sum() > 0:
        weights = .5 * weights + .5 * crossed / crossed.sum()
    return weights


def training_plan(objects, rows, seed, epochs):
    rng = np.random.default_rng(seed)
    indices = (objects[:, None] * VIEWS + np.arange(VIEWS)).flatten()
    updates = (len(indices) + BATCH - 1) // BATCH
    pairs = np.array([(r['low_index'], r['high_index']) for r in rows])
    weights = pair_sampling(rows)
    plan = []
    digest = hashlib.sha256()
    for _ in range(epochs):
        images = rng.permutation(indices)
        drawn = rng.choice(len(rows), size=(updates, PAIR_BATCH), replace=True, p=weights)
        matched = pairs[drawn] * VIEWS + rng.integers(VIEWS, size=(updates, PAIR_BATCH, 2))
        digest.update(images.tobytes())
        digest.update(matched.tobytes())
        plan.append((images, matched))
    return plan, updates, digest.hexdigest()


def train_arm(model, features, offset, truth, plan, updates, coefficients, configuration, output):
    seed_everything(configuration['seed'])
    device = features.device
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=configuration['lr'], weight_decay=.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, configuration['lr'], epochs=len(plan),
                                                   steps_per_epoch=updates, pct_start=.15)
    output.mkdir(parents=True, exist_ok=True)
    config_stamp = fingerprint(configuration)
    checkpoint = output / 'last.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if saved['configuration_fingerprint'] != config_stamp:
            raise ValueError(f'Checkpoint belongs to another recipe: {output}.')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        restore_random_state(saved['random_state'])
        history = saved['history']
    else:
        history = []
    atomic_json(output / 'config.json', configuration)
    for epoch, (images, match) in enumerate(plan[len(history):], len(history) + 1):
        model.train()
        running = torch.zeros(2, device=device)
        for step, start in enumerate(range(0, len(images), BATCH)):
            point = torch.as_tensor(images[start:start + BATCH], device=device)
            pair = torch.as_tensor(match[step], device=device)
            sample = torch.cat((point, pair.flatten()))
            logs = predict(model, features, offset, sample)
            wanted = truth[sample // VIEWS]
            absolute = F.smooth_l1_loss(logs[:len(point)], wanted[:len(point)], beta=.20)
            gaps = logs[len(point):].reshape(-1, 2)
            target = wanted[len(point):].reshape(-1, 2)
            difference = F.smooth_l1_loss(gaps[:, 1] - gaps[:, 0], target[:, 1] - target[:, 0], beta=.20)
            loss = absolute + coefficients * difference
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            running += torch.stack((absolute.detach(), difference.detach()))
        ave = (running / updates).cpu().tolist()
        history.append({'epoch': epoch, 'supervised_weight_loss': ave[0], 'pair_log_difference_loss': ave[1],
                        'updates': schedule.last_epoch})
        atomic_checkpoint(checkpoint, {'configuration_fingerprint': config_stamp, 'model': model.state_dict(),
                                       'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                                       'random_state': random_state(), 'history': history})
        if epoch == 1 or epoch % 6 == 0 or epoch == len(plan):
            print(f"{configuration['arm']} seed {configuration['seed']} epoch {epoch}/{len(plan)}: "
                  f'weight {ave[0]:.5f}, pair {ave[1]:.5f}.', flush=True)
    atomic_json(output / 'history.json', history)
    atomic_checkpoint(output / 'model.pt', {'config': configuration, 'model': model.state_dict()})


def load_reference(data):
    prior = read_json(CALIBRATION / 'confirmed-gate.json')
    path = CALIBRATION / 'confirmed-validation.csv'
    if prior['seed'] != SCREEN_SEED or prior['selected_predictions_sha256'] != sha256(path):
        raise ValueError('The calibrated reference prediction ledger changed.')
    if prior['selected_recipe'] != {'mass': 'incumbent', 'density': 'density_residual-0.6', 'supplemental': True,
                                    'independent_mass': None, 'independent_density': None}:
        raise ValueError('This design expects the pinned calibrated density route.')
    with path.open(encoding='utf-8', newline='') as stream:
        baseline = read_ledger(stream, data)
    with np.load(CALIBRATION / 'incumbent.npz', allow_pickle=False) as stored:
        amounts = stored['amounts'][data.val].astype(np.float64)
        logits = stored['logits'][data.val].astype(np.float64)
    old_mass = amounts[..., 2]
    density = amounts[..., 1] / old_mass
    probabilities = np.exp(logits - logits.max(-1, keepdims=True))
    probabilities /= probabilities.sum(-1, keepdims=True)
    calibrated = torch.load(CALIBRATION / 'supplemental-calibrator.pt', map_location='cpu', weights_only=True)
    derived = residual(density, density_design(density, probabilities, calibrated), calibrated['parameters'])
    if not np.allclose(old_mass * derived, baseline[..., 1], atol=.001, rtol=3e-6):
        raise ValueError('The saved density head does not replay the calibrated reference.')
    return baseline, old_mass, baseline[..., 1] / old_mass


def validation_summary(data, prediction, grams, label, cutoff):
    score = metrics(data, prediction, data.val)
    large = label[data.val] >= cutoff
    weight_error = abs(grams - label[data.val, None]).mean(1)
    kcal_error = abs(prediction[..., 1] - data.targets[data.val, None, 1]).mean(1)
    score.update({'weight_mae_g': float(weight_error.mean()), 'large_portion_objects': int(large.sum()),
                  'large_portion_weight_mae_g': float(weight_error[large].mean()),
                  'large_portion_energy_mae_kcal': float(kcal_error[large].mean())})
    return score


def weight_ledger(path, data, grams, label):
    rows = [{'object_id': data.objects[index]['object_id'], 'rgb_member': member,
             'actual_weight_g': float(label[index]), 'predicted_weight_g': float(weight)}
            for index, views in zip(data.val, grams, strict=True)
            for member, weight in zip(data.objects[index]['views'], views, strict=True)]
    save_csv(path, rows)


def run_seed(args, data, device, tensors, initial, targets, pairs, cutoff, reference, seed, config):
    features, offset = tensors
    baseline, baseline_mass, density = reference
    label = targets.copy()
    label[data.val] = training_mass(replace(data, train=data.val))[data.val]
    target = torch.as_tensor(targets, device=device).log()
    plan, updates, plan_sha = training_plan(data.train, pairs, seed, args.epochs)
    summaries = []
    for arm, coefficient in ARMS.items():
        amount = PortionExperts(torch.zeros(29), torch.ones(29), torch.zeros((len(data.labels), 3)), 0.).amount
        amount.load_state_dict(initial)
        model = mass_layer(amount)
        directory = args.output / f'seed-{seed}' / arm
        side = {**config, 'arm': arm, 'seed': seed, 'coefficient': coefficient, 'training_plan_sha256': plan_sha,
                'updates_per_epoch': updates, 'lr': HEAD_LR}
        replay = predict_views(model.to(device), features, offset, data.val)
        if not np.allclose(replay, baseline_mass, atol=.002, rtol=1e-5):
            raise ValueError('Initial supervised head does not replay the reference weights.')
        train_arm(model, features, offset, target, plan, updates, coefficient, side, directory)
        checkpoint = torch.load(directory / 'model.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'])
        mass = predict_views(model, features, offset, data.val)
        predicted = np.stack((baseline[..., 0], mass * density), -1)
        validation = validation_summary(data, predicted, mass, label, cutoff)
        save_predictions(directory / 'validation-rgb-predictions.csv', data, predicted, data.val)
        weight_ledger(directory / 'validation-weight-predictions.csv', data, mass, label)
        summary = {'arm': arm, 'seed': seed, 'validation': validation, 'epochs': args.epochs,
                   'updates': args.epochs * updates, 'plan_sha256': plan_sha, 'model_sha256': sha256(directory / 'model.pt'),
                   'predictions_sha256': sha256(directory / 'validation-rgb-predictions.csv'),
                   'weights_sha256': sha256(directory / 'validation-weight-predictions.csv')}
        atomic_json(directory / 'summary.json', summary)
        summaries.append(summary)
        print(f"{arm} seed {seed}: score {validation['selection_score']:.8f}, energy {validation['energy_mae_kcal']:.3f}, "
              f"weight {validation['weight_mae_g']:.3f} g.", flush=True)
    selected = min(summaries, key=lambda row: row['validation']['selection_score'])
    return {'seed': seed, 'reference': validation_summary(data, baseline, baseline_mass, label, cutoff), 'runs': summaries,
            'selected': selected}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    audit = read_json(AUDIT)
    if audit['dataset_fingerprint'] != data.fingerprint or audit['model_seed'] != SCREEN_SEED:
        raise ValueError('The prior pair audit references a different split.')
    incumbent_pin = read_json(CALIBRATION / 'incumbent.json')
    parent_hash = sha256(PARENT)
    if parent_hash != incumbent_pin['energy_checkpoint_sha256'] or sha256(PROJECTION) != incumbent_pin['input_projection_sha256']:
        raise ValueError('The frozen encoder or projection changed.')
    target = training_mass(data)
    pairs, _, cutoff = training_pairs(data, target)
    expected = audit['same_class_weight_pairs']['also_same_fndds_food_code']
    if len(pairs) != expected['qualifying_pairs'] or len({row['class_name'] for row in pairs}) != expected['class_count'] or (
            sum(row['crosses_large_portion_cutoff'] for row in pairs) != expected['both_sides_of_training_mass_q75_pairs']):
        raise ValueError('The training pairs disagree with the previous diagnostic.')
    save_csv(args.output / 'training-pairs.csv', pairs)
    reference = load_reference(data)
    features, offset, initial = prepared_head_data(args, data, device, parent_hash)
    if features.shape != (len(data.objects) * VIEWS, 288) or offset.shape != (len(features),):
        raise ValueError('Invalid cached mass representation shape.')
    inputs = (torch.as_tensor(features, device=device), torch.as_tensor(offset, device=device))
    config = {'dataset_fingerprint': data.fingerprint, 'training_objects': len(data.train), 'validation_objects': len(data.val),
              'starting_head_sha256': parent_hash, 'frozen_inputs_sha256': sha256(args.output / 'frozen-amount-inputs.npz'),
              'density_sha256': sha256(CALIBRATION / 'supplemental-calibrator.pt'),
              'baseline_predictions_sha256': sha256(CALIBRATION / 'confirmed-validation.csv'),
              'source_sha256': sha256(Path(__file__)), 'paired_objects': len(pairs), 'pair_min_ratio': PAIR_RATIO,
              'classes_with_pairs': len({row['class_name'] for row in pairs}), 'large_portion_cutoff_g': cutoff,
              'large_crossing_pairs': sum(row['crosses_large_portion_cutoff'] for row in pairs),
              'pair_sampling': 'half class-balanced across all pairs, half class-balanced across pairs crossing cutoff',
              'epochs': args.epochs, 'batch_size': BATCH, 'pair_samples_per_update': PAIR_BATCH, 'arm_coefficients': ARMS,
              'selection': 'fixed final epoch for both arms; selection score determines promotion on original validation',
              'same_seed_reference': 'all repeats share the pre-trained seed-7 encoder, amount starting point, density and volume'}
    atomic_json(args.output / 'protocol.json', config)
    print(f"Verified {len(pairs)} same-food-code pairs, including {config['large_crossing_pairs']} crossing {cutoff:.0f} g.", flush=True)
    trial = run_seed(args, data, device, inputs, initial, target, pairs, cutoff, reference, SCREEN_SEED, config)
    score = trial['selected']['validation']['selection_score']
    passed = score <= GATE
    atomic_json(args.output / 'seed7-gate.json', {'threshold': GATE, 'passed': passed, 'score': score,
                'selected_arm': trial['selected']['arm'], 'source': 'fixed-budget single-RGB development result',
                'user_score_before': trial['reference']['selection_score']})
    runs = [trial]
    started = []
    if passed:
        for seed in (13, 2023):
            started.append(seed)
            atomic_json(args.output / 'replication-progress.json', {'eligible': True, 'seeds_started': started})
            runs.append(run_seed(args, data, device, inputs, initial, target, pairs, cutoff, reference, seed, config))
    atomic_json(args.output / 'results.json', {'seed7_gate_passed': passed, 'threshold': GATE, 'other_seeds_started': started,
                'historical_test_inference_runs': 0, 'results': runs})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error('Use at least two epochs.')
    run(args)
