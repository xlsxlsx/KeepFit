"""Matched end-to-end training controls and an objective-only Q4 variant."""

import argparse
import csv
import math
import os
import random
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json, restore_random_state
from .common import seed_everything, sha256
from .compare_frozen_students import load_backbones
from .compare_subset import save_csv
from .dataset import MergedBatchSampler
from .metafood3d_v2_data import PREPARED, holdout, load_index
from .metafood3d_v2_direction_audit import PREVIOUS, STUDY
from .metafood3d_v2_followup import METRICS, publish_fixed, read_parent, tensor_hash
from .metafood3d_v2_train import ACCUMULATION, BACKBONES, BACKBONE_LR, BATCH_SIZE, HEAD_LR
from .metafood3d_v2_train import PairedViews, ReproductionNet, evaluate_split, forward_batch
from .metafood3d_v2_train import train_epoch as reproduction_epoch
from .metafood3d_v2_train import train_loss
from .subset_model import feature_distillation

RGB, NO_DISTILLATION, DISTILLATION, Q4 = ('rgb_only', 'dual_no_distillation', 'dual_with_distillation', 'upper_quartile_weighted')
GEOMETRY_MODULES = ('points', 'bounds', 'geometry')
TRAIN_MODULES = ('vit', 'resnet', 'rgb', *GEOMETRY_MODULES, 'adapter', 'attention', 'fusion', 'classifier', 'volume', 'energy')


def log(message):
    date = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    print(f'[{date}] {message}', flush=True)


def objective(outputs, labels, log_targets, weights, distillation_weight):
    if weights is None:
        original = outputs if distillation_weight else (*outputs[:3], None)
        return train_loss(original, labels, log_targets)
    logits, logs, adapter, teacher = outputs
    logs = logs.float()
    classification = F.cross_entropy(logits.float(), labels, label_smoothing=.05)
    regression = ((F.l1_loss(logs, log_targets, reduction='none') +
                   F.huber_loss(logs, log_targets, delta=.5, reduction='none')) * weights).mean(0)
    distillation = (feature_distillation(adapter.float(), teacher.float()) if teacher is not None and distillation_weight
                    else logs.new_zeros(()))
    total = classification + .1 * (.4 * regression[0] + .6 * regression[1]) + distillation_weight * distillation
    return total, torch.stack([classification, *regression, distillation])


def weighting(samples, multiplier):
    train = [index for index, row in enumerate(samples.data['objects']) if row['split'] == 'train']
    raw = np.asarray([row['targets'] for row in samples.data['objects']])
    thresholds = np.quantile(raw[train], .75, axis=0)
    if multiplier == 1:
        return None, thresholds.tolist(), [1.0, 1.0]
    weights = np.where(raw >= thresholds, multiplier, 1.0)
    means = weights[train].mean(0)
    return torch.tensor(weights / means, dtype=torch.float32, device=samples.device), thresholds.tolist(), means.tolist()


def variant_epoch(model, samples, optimizer, scheduler, batches, options, weights, epoch, step, dtype, gradients):
    model.train()
    start_time = time.perf_counter()
    train_ids = samples.splits['train']
    modes, losses = Counter(), []
    expected = {name: options['multimodal'] or name not in GEOMETRY_MODULES for name in TRAIN_MODULES}
    review_gradients = epoch == 1 and not gradients
    for start in range(0, len(batches), ACCUMULATION):
        group = batches[start:start + ACCUMULATION]
        size = sum(map(len, group))
        optimizer.zero_grad(set_to_none=True)
        for indices in group:
            multimodal = options['multimodal'] and step % 10 < 7
            step += 1
            modes['rgb_and_point_cloud' if multimodal else 'rgb_only'] += 1
            batch = samples.batch([train_ids[index] for index in indices], multimodal)
            outputs = forward_batch(model, batch, multimodal, dtype)
            objects = batch[-1]
            loss, parts = objective(outputs, samples.labels[objects], samples.log_targets[objects],
                                    None if weights is None else weights[objects], options['distillation_weight'])
            (loss * (len(indices) / size)).backward()
            losses.append(torch.cat([loss.detach().view(1), parts.detach()]) * len(indices))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if review_gradients:
            for name in TRAIN_MODULES:
                gradients[name] = gradients.get(name, False) or any(
                    parameter.grad is not None and bool(torch.count_nonzero(parameter.grad))
                    for parameter in getattr(model, name).parameters())
            review_gradients = gradients != expected
        optimizer.step()
        scheduler.step()
    if gradients != expected:
        raise ValueError(f'Unexpected gradient coverage: {gradients}, expected {expected}.')
    names = ('loss', 'classification_ce', 'volume_log_loss', 'energy_log_loss', 'distillation_loss')
    values = (torch.stack(losses).sum(0) / len(train_ids)).tolist()
    return {**dict(zip(names, values, strict=True)), 'batches': dict(modes), 'optimizer_updates': math.ceil(len(batches) / ACCUMULATION),
            'last_lr': scheduler.get_last_lr(), 'seconds': time.perf_counter() - start_time}, step


def make_model(classes, seed, device, pretrained, epochs, updates_per_epoch):
    seed_everything(seed)
    model = ReproductionNet(classes)
    model.resnet.to(memory_format=torch.channels_last)
    model.to(device)
    optimizer = torch.optim.AdamW([{'params': [*model.vit.parameters(), *model.resnet.parameters()]},
                                  {'params': [p for name, p in model.named_parameters()
                                              if not name.startswith(('vit.', 'resnet.'))]}],
                                 lr=BACKBONE_LR, weight_decay=.01, fused=device.type == 'cuda')
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, [BACKBONE_LR, HEAD_LR], pct_start=.1,
                                                   epochs=epochs, steps_per_epoch=updates_per_epoch)
    load_backbones(model, pretrained)
    initial = fingerprint({name: tensor_hash(value.reshape(-1)) for name, value in model.state_dict().items()})
    return model, optimizer, scheduler, initial


def replay_original_epoch(study, samples, parent, pretrained, epochs, updates, dtype):
    target = study / 'original-trainer-replay.json'
    if target.exists():
        record = read_json(target)
        if record['reference_config_fingerprint'] != parent['summary']['config_fingerprint']:
            raise ValueError('Original-trainer replay reference changed.')
        return record
    model, optimizer, scheduler, initial = make_model(len(samples.data['labels']), parent['seed'], samples.device,
                                                      pretrained, epochs, updates)
    training, step = reproduction_epoch(model, samples, optimizer, scheduler, parent['seed'], 1, 0, dtype, {})
    validation, _ = evaluate_split(model, samples, 'val', False, dtype)
    expected = read_json(Path(parent['directory']) / 'history.json')[0]
    train_deltas = {key: training[key] - expected['training'][key] for key in
                   ('loss', 'classification_ce', 'volume_log_loss', 'energy_log_loss', 'distillation_loss')}
    val_deltas = {key: validation[key] - expected['validation_rgb_only'][key] for key in (*METRICS, 'selection_score')}
    matched = (all(abs(value) <= 1e-6 for value in train_deltas.values()) and
               all(abs(value) <= 1e-6 for value in val_deltas.values()) and
               training['batches'] == expected['training']['batches'] and
               training['last_lr'] == expected['training']['last_lr'] and step == 570)
    record = {'reference_config_fingerprint': parent['summary']['config_fingerprint'], 'initial_model_sha256': initial,
              'matched': matched, 'seed': parent['seed'], 'training_differences': train_deltas, 'validation_differences': val_deltas}
    atomic_json(target, record)
    log(f"Original first epoch replay matched old run: {matched}.")
    return record


def fit(path, samples, seed, arm, options, orders, epochs, updates, pretrained, dtype, protocol_sha):
    path.mkdir(parents=True, exist_ok=True)
    model, optimizer, scheduler, initial = make_model(len(samples.data['labels']), seed, samples.device, pretrained, epochs, updates)
    weights, q75, weight_means = weighting(samples, options['upper_quartile_weight'])
    config = {'seed': seed, 'arm': arm, 'options': options, 'epochs': epochs, 'protocol_sha256': protocol_sha,
              'dataset_fingerprint': samples.data['fingerprint'], 'initial_model_sha256': initial,
              'batch_orders_sha256': fingerprint(orders), 'train_target_means': samples.target_scale,
              'train_q75': q75, 'raw_weight_means': weight_means, 'micro_batch': BATCH_SIZE, 'accumulation': ACCUMULATION,
              'device': str(samples.device), 'amp': str(dtype), 'runner_sha256': sha256(Path(__file__))}
    stamp = fingerprint(config)
    publish_fixed(path / 'config.json', config)
    completed = path / 'summary.json'
    if completed.exists():
        result = read_json(completed)
        if result['config_fingerprint'] != stamp or sha256(path / result['best_checkpoint']) != result['checkpoint_sha256']:
            raise ValueError(f'Completed experiment artifact changed: {path}')
        return result
    last = path / 'last.pt'
    history, step, best_epoch, best_score, gradients = [], 0, 0, math.inf, {}
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['config_fingerprint'] != stamp:
            raise ValueError(f'Resume configuration mismatch: {path}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        restore_random_state(state['random_state'])
        history, step, best_epoch, best_score, gradients = (state[key] for key in
            ('history', 'micro_step', 'best_epoch', 'best_score', 'gradient_checks'))
        del state
        atomic_json(path / 'history.json', history)
        log(f'Resume {path.name} from epoch {len(history)}.')
    else:
        log(f'Start {path.name}, seed {seed}, {epochs} epochs.')

    for epoch in range(len(history) + 1, epochs + 1):
        training, step = variant_epoch(model, samples, optimizer, scheduler, orders[epoch - 1], options,
                                       weights, epoch, step, dtype, gradients)
        validation, _ = evaluate_split(model, samples, 'val', False, dtype)
        history.append({'epoch': epoch, 'training': training, 'validation_rgb_only': validation})
        previous = best_epoch
        if validation['selection_score'] < best_score:
            best_epoch, best_score = epoch, validation['selection_score']
            atomic_checkpoint(path / f'best-epoch-{epoch}.pt', {'model': model.state_dict(), 'config_fingerprint': stamp,
                              'dataset_fingerprint': samples.data['fingerprint'], 'epoch': epoch, 'labels': samples.data['labels']})
        atomic_checkpoint(last, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                          'random_state': random_state(), 'micro_step': step, 'history': history, 'best_epoch': best_epoch,
                          'best_score': best_score, 'gradient_checks': gradients, 'config_fingerprint': stamp})
        atomic_json(path / 'history.json', history)
        if previous and previous != best_epoch:
            (path / f'best-epoch-{previous}.pt').unlink(missing_ok=True)
        log(f'{path.name} {epoch}/{epochs}. Validation MAE {validation["volume_mae_ml"]:.2f} mL / '
            f'{validation["energy_mae_kcal"]:.2f} kcal. Best score {best_score:.5f} at epoch {best_epoch}.')

    if scheduler.last_epoch != updates * epochs or step != sum(map(len, orders)):
        raise ValueError(f'Training budget mismatch: {path}')
    best_path = path / f'best-epoch-{best_epoch}.pt'
    best = torch.load(best_path, map_location='cpu', weights_only=True)
    if best['config_fingerprint'] != stamp or best['epoch'] != best_epoch:
        raise ValueError(f'Best checkpoint mismatch: {path}')
    model.load_state_dict(best['model'])
    validation, rows = evaluate_split(model, samples, 'val', False, dtype, predictions=True)
    if not math.isclose(validation['selection_score'], best_score, abs_tol=1e-7):
        raise ValueError(f'Selected checkpoint did not replay: {path}')
    save_csv(path / 'validation-rgb-predictions.csv', rows)
    result = {'arm': arm, 'seed': seed, 'source': 'new training', 'directory': path.as_posix(),
              'config_fingerprint': stamp, 'dataset_fingerprint': samples.data['fingerprint'],
              'initial_model_sha256': initial, 'batch_orders_sha256': config['batch_orders_sha256'],
              'best_epoch': best_epoch, 'epochs': epochs, 'optimizer_updates': scheduler.last_epoch,
              'best_checkpoint': best_path.name, 'checkpoint_sha256': sha256(best_path), 'gradient_checks': gradients,
              'validation_predictions': (path / 'validation-rgb-predictions.csv').as_posix(), 'validation_rgb_only': validation}
    atomic_json(completed, result)
    return result


def existing_result(parent, initial, orders_sha):
    seed = parent['seed']
    summary = parent['summary']
    return {'arm': DISTILLATION, 'seed': seed, 'source': 'previous reproduction with replayed configuration',
            'directory': parent['directory'], 'config_fingerprint': summary['config_fingerprint'],
            'dataset_fingerprint': summary['dataset_fingerprint'], 'initial_model_sha256': initial,
            'batch_orders_sha256': orders_sha, 'best_epoch': summary['best_epoch'], 'epochs': summary['epochs'],
            'optimizer_updates': summary['optimizer_updates'], 'best_checkpoint': summary['best_checkpoint'],
            'checkpoint_sha256': summary['checkpoint_sha256'], 'gradient_checks': summary['gradient_checks'],
            'validation_predictions': (PREVIOUS / 'verification' / f'seed{seed}' / 'validation-rgb-parent-replay.csv').as_posix(),
            'validation_rgb_only': summary['validation_rgb_only_best']}


def resplit(data, seed):
    grouped = defaultdict(list)
    rows = [dict(row) for row in data['objects']]
    old_val = {row['object_id'] for row in rows if row['split'] == 'val'}
    held_out = {row['object_id'] for row in rows if row['split'] == 'test'}
    for row in rows:
        if row['split'] != 'test':
            grouped[row['class_name']].append(row)
    rng = random.Random(seed)
    for category in sorted(grouped):
        rng.shuffle(grouped[category])
    validation = holdout(grouped, .10, rng)
    for row in rows:
        if row['object_id'] not in held_out:
            row['split'] = 'val' if row['object_id'] in validation else 'train'
    totals = dict(Counter(row['split'] for row in rows))
    if totals != data['objects_per_split'] or validation == old_val or validation & held_out:
        raise ValueError('Invalid second development split.')
    manifest = {**{key: val for key, val in data.items() if key != 'fingerprint'}, 'objects': rows,
                'split_seed': seed, 'split_policy': 'Allocated 51 within the original 507 development objects.',
                'source_manifest_fingerprint': data['fingerprint'], 'validation_overlap': len(validation & old_val)}
    manifest['fingerprint'] = fingerprint(manifest)
    return manifest


def run(prepared, study):
    protocol_path = study / 'protocol.json'
    protocol = read_json(protocol_path)
    protocol_sha = sha256(protocol_path)
    data = load_index(prepared)
    if data['fingerprint'] != protocol['dataset_fingerprint']:
        raise ValueError('Data fingerprints differ from the registered study.')
    audit = read_json(study / 'upper-quartile-audit.json')
    with (study / 'visual-review.csv').open(encoding='utf-8', newline='') as file:
        inspected = {row['object_id'] for row in csv.DictReader(file)}
    if inspected != {row['object_id'] for row in audit['objects']}:
        raise ValueError('The preregistered source review is incomplete.')
    screen_seed = protocol['screen_seed']
    seeds = [screen_seed, *protocol['confirmation_seeds']]
    baseline = lambda seed: Path(protocol['baseline_runs'].format(seed=seed))
    reference = read_json(baseline(screen_seed) / 'config.json')
    parents = {seed: read_parent(seed, reference, data['fingerprint']) for seed in seeds}
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
    if str(device) != reference['device'] or str(dtype) != reference['amp']:
        raise ValueError('The recorded reproduction precision or device is unavailable.')
    pretrained = {name: weights.get_state_dict(progress=False, check_hash=True) for name, weights in BACKBONES.items()}
    epochs = protocol['training']['epochs']
    controls = protocol['arms']
    originals = PairedViews(prepared, data, device)
    updates = math.ceil(len(MergedBatchSampler(len(originals.splits['train']), BATCH_SIZE, screen_seed)) / ACCUMULATION)
    if updates * epochs != protocol['training']['optimizer_updates']:
        raise ValueError('Training budget differs from the registered budget.')
    replay = replay_original_epoch(study, originals, parents[screen_seed], pretrained, epochs, updates, dtype)

    def case(split, samples, seed, arm, options):
        orders = [list(MergedBatchSampler(len(samples.splits['train']), BATCH_SIZE, seed + epoch)) for epoch in range(epochs)]
        if split == 'original' and arm == DISTILLATION and replay['matched']:
            if seed == screen_seed:
                initial = replay['initial_model_sha256']
            else:
                _, _, _, initial = make_model(len(data['labels']), seed, device, pretrained, epochs, updates)
            return existing_result(parents[seed], initial, fingerprint(orders))
        path = study / 'runs' / split / f'{arm}-seed{seed}'
        return fit(path, samples, seed, arm, options, orders, epochs, updates, pretrained, dtype, protocol_sha)

    screening = {}
    for arm in (RGB, NO_DISTILLATION, DISTILLATION):
        screening[arm] = case('original', originals, screen_seed, arm, controls[arm])
    score = lambda record: record['validation_rgb_only']['selection_score']
    parent_arm = min(screening, key=lambda arm: score(screening[arm]))
    q4_options = {**controls[parent_arm], 'upper_quartile_weight': 2.0}
    publish_fixed(study / 'weighting-parent.json', {'arm': parent_arm, 'options': q4_options,
                                                   'validation_scores': {arm: score(row) for arm, row in screening.items()}})
    log(f'Q4 weighting parent from seed {screen_seed} validation: {parent_arm}.')
    screening[Q4] = case('original', originals, screen_seed, Q4, q4_options)
    choices = {'dual_mode_training': (RGB, NO_DISTILLATION), 'distillation_loss': (NO_DISTILLATION, DISTILLATION),
               'q4_weighting': (parent_arm, Q4)}
    deltas = {name: score(screening[after]) - score(screening[before]) for name, (before, after) in choices.items()}
    priority = max(deltas, key=lambda name: abs(deltas[name]))
    chosen = choices[priority]
    all_options = {**controls, Q4: q4_options}
    lock = {'screening': screening, 'contrasts': {key: list(value) for key, value in choices.items()},
            'score_differences_after_minus_before': deltas, 'confirmed_contrast': priority, 'confirmed_arms': list(chosen),
            'weighting_parent': parent_arm}
    publish_fixed(study / 'screening-selection.json', lock)
    log(f'Seed {screen_seed} ranking committed. Largest difference: {priority} ({deltas[priority]:+.5f}).')
    for seed in protocol['confirmation_seeds']:
        records = {arm: case('original', originals, seed, arm, all_options[arm]) for arm in chosen}
        publish_fixed(study / f'confirmation-seed{seed}.json', records)
    del originals
    second = resplit(data, protocol['resplit']['seed'])
    publish_fixed(study / 'second-development-split.json', second)
    alternative = PairedViews(prepared, second, device)
    split_seed = protocol['resplit']['model_seed']
    records = {arm: case('resplit', alternative, split_seed, arm, all_options[arm]) for arm in chosen}
    publish_fixed(study / 'confirmation-resplit.json', records)
    atomic_json(study / 'execution-summary.json', {'status': 'completed', 'confirmed_contrast': priority,
                'original_dataset_fingerprint': data['fingerprint'], 'resplit_fingerprint': second['fingerprint'],
                'screening_selection_sha256': sha256(study / 'screening-selection.json'), 'historical_test_inference_runs': 0})
    log('Screening, Q4 weighting, seed confirmations and development re-split finished.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=PREPARED)
    parser.add_argument('--study', type=Path, default=STUDY)
    args = parser.parse_args()
    os.environ.setdefault('TORCH_HOME', str(Path('.cache/portionnet-weights').resolve()))
    run(args.data, args.study)
