"""Run matched MetaFood3D v2 fine-tuning, then verify locked checkpoints."""

import argparse
import csv
import hashlib
import math
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from .common import atomic_checkpoint, atomic_json, fingerprint, random_state, read_json
from .common import restore_random_state, seed_everything, sha256
from .compare_subset import save_csv
from .dataset import MergedBatchSampler
from .metafood3d_v2_data import PREPARED, load_index
from .metafood3d_v2_train import ACCUMULATION, BATCH_SIZE, PairedViews, ReproductionNet
from .metafood3d_v2_train import evaluate_split, train_loss, verify_cpu

STUDY = Path('research/portionnet/metafood3d-v2-followup-v1')
RUNS = Path('models/portionnet/runs')
BACKBONE_PREFIX = ('vit.', 'resnet.')
METRICS = ('top1_known_classes', 'volume_mae_ml', 'energy_mae_kcal', 'volume_mape_pct',
           'energy_mape_pct', 'volume_r2', 'energy_r2')


def log(message):
    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    print(f'[{now}] {message}', flush=True)


def publish_fixed(path, result):
    if path.exists():
        if read_json(path) != result:
            raise ValueError(f'Recorded experiment state differs: {path}')
    else:
        atomic_json(path, result)


def read_parent(seed, reference, dataset_fingerprint):
    path = RUNS / f'metafood3d-v2-repro-seed{seed}-v1'
    config = read_json(path / 'config.json')
    summary = read_json(path / 'summary.json')
    history = read_json(path / 'history.json')
    expected = {**reference, 'seed': seed}
    for name, digest in config['source_sha256'].items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError(f'Replication source changed: {name}')
    if config != expected or config['dataset_fingerprint'] != dataset_fingerprint:
        raise ValueError(f'Replication protocol differs for seed {seed}.')
    if summary['status'] != 'completed' or summary['config_fingerprint'] != fingerprint(config):
        raise ValueError(f'Invalid replication summary for seed {seed}.')
    lowest = min(history, key=lambda row: row['validation_rgb_only']['selection_score'])
    if (len(history) != config['epochs'] or lowest['epoch'] != summary['best_epoch'] or
            lowest['validation_rgb_only'] != summary['validation_rgb_only_best']):
        raise ValueError(f'Invalid replication checkpoint selection for seed {seed}.')
    best = path / summary['best_checkpoint']
    if sha256(best) != summary['checkpoint_sha256']:
        raise ValueError(f'Replication checkpoint hash mismatch for seed {seed}.')
    return {'seed': seed, 'directory': path.as_posix(), 'summary': summary, 'configuration': config}


def load_parent(parent, samples):
    summary = parent['summary']
    checkpoint = torch.load(Path(parent['directory']) / summary['best_checkpoint'], map_location='cpu', weights_only=True)
    if (checkpoint['config_fingerprint'] != summary['config_fingerprint'] or
            checkpoint['epoch'] != summary['best_epoch'] or checkpoint['labels'] != samples.data['labels']):
        raise ValueError(f"Parent checkpoint metadata mismatch for seed {parent['seed']}.")
    torch.testing.assert_close(checkpoint['bound_log_mean'], samples.bound_mean.cpu())
    torch.testing.assert_close(checkpoint['bound_log_std'], samples.bound_std.cpu())
    model = ReproductionNet(len(samples.data['labels']))
    model.resnet.to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint['model'])
    model.to(samples.device).eval()
    model.vit.requires_grad_(False)
    model.resnet.requires_grad_(False)
    return model, checkpoint['model']


def tensor_hash(tensor):
    value = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(value).hexdigest()


def backbone_hash(model):
    return fingerprint({name: tensor_hash(value.reshape(-1)) for name, value in model.state_dict().items()
                        if name.startswith(BACKBONE_PREFIX)})


def trainable_state(model):
    return {key: value for key, value in model.state_dict().items() if not key.startswith(BACKBONE_PREFIX)}


def load_trainable(model, state):
    expected = trainable_state(model)
    if set(state) != set(expected):
        raise ValueError('Fine-tuning checkpoint keys differ from the model.')
    frozen = {key: value for key, value in model.state_dict().items() if key.startswith(BACKBONE_PREFIX)}
    model.load_state_dict({**frozen, **state}, strict=True)


@torch.no_grad()
def cache_train_features(model, samples, dtype):
    model.eval()
    ids = samples.splits['train']
    encoded = []
    for start in range(0, len(ids), BATCH_SIZE):
        images, _, _, _ = samples.batch(ids[start:start + BATCH_SIZE], False)
        with torch.autocast(device_type=samples.device.type, dtype=dtype, enabled=dtype is not None):
            encoded.append(model.encode(images))
    features = torch.cat(encoded)
    if not torch.isfinite(features).all():
        raise ValueError('Nonfinite frozen backbone features.')
    return features


def tune_epoch(model, samples, features, batches, optimizer, scheduler, weight, dtype, step):
    model.train()
    model.vit.eval()
    model.resnet.eval()
    start_time = time.perf_counter()
    objects_by_view = samples.image_objects[samples.splits['train']]
    losses, modes, norms = [], Counter(), []
    for start in range(0, len(batches), ACCUMULATION):
        group = batches[start:start + ACCUMULATION]
        group_size = sum(map(len, group))
        optimizer.zero_grad(set_to_none=True)
        for indices in group:
            multimodal = step % 10 < 7
            step += 1
            modes['rgb_and_point_cloud' if multimodal else 'rgb_only'] += 1
            objects = objects_by_view[indices]
            points, bounds = (samples.points[objects], samples.bounds[objects]) if multimodal else (None, None)
            with torch.autocast(device_type=samples.device.type, dtype=dtype, enabled=dtype is not None):
                outputs = model.predict_features(features[indices], points, multimodal, bounds)
            original, components = train_loss(outputs, samples.labels[objects], samples.log_targets[objects])
            loss = original + (weight - 1.0) * components[0]
            (loss * (len(indices) / group_size)).backward()
            losses.append(torch.cat([loss.detach().view(1), components.detach()]) * len(indices))
        norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
        optimizer.step()
        scheduler.step()
    keys = ('loss', 'classification_ce', 'volume_log_loss', 'energy_log_loss', 'distillation_loss')
    means = (torch.stack(losses).sum(0) / len(objects_by_view)).tolist()
    norm_values = torch.stack(norms)
    return {**dict(zip(keys, means, strict=True)), 'batches': dict(modes), 'optimizer_updates': len(norms),
            'mean_gradient_norm': norm_values.mean().item(), 'clip_fraction': (norm_values > 1.0).float().mean().item(),
            'last_lr': scheduler.get_last_lr()[0], 'seconds': time.perf_counter() - start_time}, step


def fit_arm(path, model, samples, features, orders, config, dtype):
    path.mkdir(parents=True, exist_ok=True)
    publish_fixed(path / 'config.json', config)
    stamp = fingerprint(config)
    completed = path / 'development.json'
    if completed.exists():
        result = read_json(completed)
        if result['config_fingerprint'] != stamp or sha256(path / result['best_checkpoint']) != result['checkpoint_sha256']:
            raise ValueError(f'Completed fine-tuning checkpoint changed: {path}')
        return result

    seed = config['seed']
    seed_everything(seed)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config['max_learning_rate'],
                                  weight_decay=config['weight_decay'], fused=samples.device.type == 'cuda')
    total_updates = sum(math.ceil(len(batches) / ACCUMULATION) for batches in orders)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=config['min_learning_rate'])
    history, step, best_epoch, best_score = [], 0, 0, math.inf
    last_path = path / 'last.pt'
    if last_path.exists():
        last = torch.load(last_path, map_location='cpu', weights_only=True)
        if last['config_fingerprint'] != stamp:
            raise ValueError(f'Resume configuration mismatch: {path}')
        load_trainable(model, last['trainable_state'])
        optimizer.load_state_dict(last['optimizer'])
        scheduler.load_state_dict(last['scheduler'])
        restore_random_state(last['random_state'])
        history, step, best_epoch, best_score = (last[key] for key in ('history', 'micro_step', 'best_epoch', 'best_score'))
        del last
        atomic_json(path / 'history.json', history)
        log(f"Resume seed {seed} {config['arm']} after epoch {len(history)}.")
    else:
        log(f"Start seed {seed} {config['arm']}, classifier weight {config['classification_weight']}.")

    for epoch in range(len(history) + 1, config['epochs'] + 1):
        training, step = tune_epoch(model, samples, features, orders[epoch - 1], optimizer, scheduler,
                                    config['classification_weight'], dtype, step)
        validation, _ = evaluate_split(model, samples, 'val', False, dtype)
        history.append({'epoch': epoch, 'training': training, 'validation_rgb_only': validation})
        previous = best_epoch
        if validation['selection_score'] < best_score:
            best_epoch, best_score = epoch, validation['selection_score']
            atomic_checkpoint(path / f'best-epoch-{epoch}.pt', {'trainable_state': trainable_state(model),
                              'config_fingerprint': stamp, 'parent_checkpoint_sha256': config['parent_checkpoint_sha256'],
                              'epoch': epoch, 'dataset_fingerprint': config['dataset_fingerprint']})
        atomic_checkpoint(last_path, {'trainable_state': trainable_state(model), 'config_fingerprint': stamp,
                          'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                          'random_state': random_state(), 'history': history, 'micro_step': step,
                          'best_epoch': best_epoch, 'best_score': best_score})
        atomic_json(path / 'history.json', history)
        if previous and previous != best_epoch:
            (path / f'best-epoch-{previous}.pt').unlink(missing_ok=True)
        log(f"Seed {seed} {config['arm']} {epoch}/{config['epochs']}: validation {best_score:.5f} best, "
            f"MAE {validation['volume_mae_ml']:.2f} mL / {validation['energy_mae_kcal']:.2f} kcal.")

    if scheduler.last_epoch != total_updates or backbone_hash(model) != config['frozen_backbone_sha256']:
        raise ValueError(f'Fine-tuning update count or frozen backbone mismatch: {path}')
    best_path = path / f'best-epoch-{best_epoch}.pt'
    best = torch.load(best_path, map_location='cpu', weights_only=True)
    load_trainable(model, best['trainable_state'])
    validation, predictions = evaluate_split(model, samples, 'val', False, dtype, predictions=True)
    if validation != history[best_epoch - 1]['validation_rgb_only']:
        raise ValueError(f'Validation checkpoint replay mismatch: {path}')
    save_csv(path / 'validation-rgb-predictions.csv', predictions)
    result = {'arm': config['arm'], 'seed': seed, 'config_fingerprint': stamp, 'best_epoch': best_epoch,
              'epochs': config['epochs'], 'optimizer_updates': total_updates, 'best_checkpoint': best_path.name,
              'checkpoint_sha256': sha256(best_path), 'parent_checkpoint_sha256': config['parent_checkpoint_sha256'],
              'validation_rgb_only': validation, 'frozen_backbones_verified': True}
    atomic_json(completed, result)
    return result


def verify_replay(original, current, before, after):
    with Path(original).open(newline='', encoding='utf-8') as file:
        recorded = list(csv.DictReader(file))
    differences = {'volume_ml': 0.0, 'energy_kcal': 0.0, 'class_disagreements': 0}
    for prior, prediction in zip(recorded, current, strict=True):
        for key in ('object_id', 'rgb_member', 'class_name'):
            if prior[key] != prediction[key]:
                raise ValueError(f'Test replay has different row keys: {original}')
        differences['class_disagreements'] += prior['predicted_class'] != prediction['predicted_class']
        for key in ('volume_ml', 'energy_kcal'):
            differences[key] = max(differences[key], abs(float(prior[key]) - prediction[key]))
    deltas = {metric: after[metric] - before[metric] for metric in METRICS}
    return {'replayed_views': len(recorded), 'max_per_view_difference': differences,
            'metric_differences': deltas, 'exact_prediction_match': all(value == 0 for value in differences.values())}


def geometry_derangement(samples, shuffle_seed):
    rows = samples.data['objects']
    test = [index for index, row in enumerate(rows) if row['split'] == 'test']
    order = np.random.default_rng(shuffle_seed).permutation(test)
    donors = np.arange(len(rows))
    donors[order] = np.roll(order, 1)
    if set(donors[test]) != set(test) or np.any(donors[test] == test):
        raise ValueError('Invalid test geometry permutation.')
    mapping = [{'object_id': rows[index]['object_id'], 'geometry_donor_id': rows[donors[index]]['object_id']} for index in test]
    return torch.from_numpy(donors).to(samples.device), mapping


def evaluate_selected(root, parents, trials, samples, dtype, donors):
    for parent in parents:
        seed = parent['seed']
        model, _ = load_parent(parent, samples)
        path = root / 'verification' / f'seed{seed}'
        path.mkdir(parents=True, exist_ok=True)
        replay = {}
        for mode, multimodal in (('rgb', False), ('multimodal', True)):
            result, rows = evaluate_split(model, samples, 'test', multimodal, dtype, predictions=True)
            original = Path(parent['directory']) / f'test-{mode}-predictions.csv'
            summary_key = 'test_multimodal' if multimodal else 'test_rgb_only'
            replay[mode] = verify_replay(original, rows, parent['summary'][summary_key], result)
            save_csv(path / f'test-{mode}-replay.csv', rows)
        points, bounds = samples.points, samples.bounds
        try:
            samples.points, samples.bounds = points[donors], bounds[donors]
            shuffled, rows = evaluate_split(model, samples, 'test', True, dtype, predictions=True)
        finally:
            samples.points, samples.bounds = points, bounds
        save_csv(path / 'test-shuffled-geometry-predictions.csv', rows)
        atomic_json(path / 'summary.json', {'seed': seed, 'checkpoint_sha256': parent['summary']['checkpoint_sha256'],
                                             'point_cloud_and_bounds_reassigned': shuffled, 'replay': replay})
        log(f'Seed {seed} replication checkpoint replay and geometry reassignment complete.')
        for trial in (trial for trial in trials if trial['seed'] == seed):
            target = root / 'fine-tuning' / f'seed{seed}' / trial['arm']
            best_path = target / trial['best_checkpoint']
            if sha256(best_path) != trial['checkpoint_sha256']:
                raise ValueError(f'Fine-tuning weights changed after validation: {best_path}')
            best = torch.load(best_path, map_location='cpu', weights_only=True)
            if (best['parent_checkpoint_sha256'] != parent['summary']['checkpoint_sha256'] or
                    best['config_fingerprint'] != trial['config_fingerprint'] or best['epoch'] != trial['best_epoch']):
                raise ValueError(f'Fine-tuning checkpoint metadata does not match the validation lock: {best_path}')
            load_trainable(model, best['trainable_state'])
            metrics = {}
            for mode, multimodal in (('rgb', False), ('multimodal', True)):
                result, rows = evaluate_split(model, samples, 'test', multimodal, dtype, predictions=True)
                save_csv(target / f'test-{mode}-predictions.csv', rows)
                metrics['test_multimodal' if multimodal else 'test_rgb_only'] = result
            cpu = verify_cpu(model, samples)
            model.to(samples.device)
            atomic_json(target / 'summary.json', {**trial, **metrics, 'cpu_rgb_only_inference': cpu})
            log(f"Seed {seed} {trial['arm']} held-out evaluation complete.")


def run(protocol_path, prepared, output):
    protocol = read_json(protocol_path)
    output.mkdir(parents=True, exist_ok=True)
    data = load_index(prepared)
    if data['fingerprint'] != protocol['dataset_fingerprint']:
        raise ValueError('Prepared dataset does not match registered protocol.')
    reference = read_json(Path(protocol['replication']['reference']) / 'config.json')
    parents = [read_parent(seed, reference, data['fingerprint']) for seed in protocol['replication']['seeds']]
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision('high')
    seed_everything(7)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else None
    if str(device) != reference['device'] or str(dtype) != reference['amp']:
        raise ValueError('The follow-up evaluation device and autocast dtype must match the parent runs.')
    samples = PairedViews(prepared, data, device)
    options = protocol['fine_tuning']
    trials = []
    for parent in parents:
        seed = parent['seed']
        model, original = load_parent(parent, samples)
        parent_validation, rows = evaluate_split(model, samples, 'val', False, dtype, predictions=True)
        reference_validation = parent['summary']['validation_rgb_only_best']
        if any(not math.isclose(parent_validation[key], reference_validation[key], rel_tol=1e-6, abs_tol=1e-6)
               for key in (*METRICS, 'count', 'objects', 'selection_score')):
            raise ValueError(f'Parent validation replay differs for seed {seed}.')
        verification = output / 'verification' / f'seed{seed}'
        verification.mkdir(parents=True, exist_ok=True)
        save_csv(verification / 'validation-rgb-parent-replay.csv', rows)
        publish_fixed(verification / 'validation-parent-summary.json', parent_validation)
        frozen = backbone_hash(model)
        features = cache_train_features(model, samples, dtype)
        order_seed = seed + protocol['replication']['epochs']
        orders = [list(MergedBatchSampler(len(features), BATCH_SIZE, order_seed + epoch))
                  for epoch in range(options['epochs'])]
        if any(sorted(index for batch in batches for index in batch) != list(range(len(features))) for batches in orders):
            raise ValueError('Fine-tuning batches omit or repeat views.')
        order_path = output / 'fine-tuning' / f'seed{seed}' / 'batch-orders.json'
        publish_fixed(order_path, orders)
        feature_digest = tensor_hash(features)
        log(f'Seed {seed}: cached {len(features)} frozen training views and committed batch orders.')
        for arm, weight in options['classifier_weights'].items():
            model.load_state_dict(original)
            config = {'seed': seed, 'arm': arm, 'epochs': options['epochs'], 'classification_weight': weight,
                      'dataset_fingerprint': data['fingerprint'], 'protocol_sha256': sha256(protocol_path),
                      'parent_checkpoint_sha256': parent['summary']['checkpoint_sha256'],
                      'parent_epoch': parent['summary']['best_epoch'], 'frozen_backbone_sha256': frozen,
                      'train_features_sha256': feature_digest, 'batch_orders_sha256': sha256(order_path),
                      'batch_seed_start': order_seed, 'micro_batch': BATCH_SIZE, 'accumulation': ACCUMULATION,
                      'amp': str(dtype), 'device': str(device), 'max_learning_rate': options['max_learning_rate'],
                      'min_learning_rate': options['max_learning_rate'] / 10, 'weight_decay': options['weight_decay'],
                      'runner_sha256': sha256(Path(__file__))}
            trial = fit_arm(order_path.parent / arm, model, samples, features, orders, config, dtype)
            trials.append(trial)
        del model, original, features

    scores = {'parent': [parent['summary']['validation_rgb_only_best']['selection_score'] for parent in parents]}
    for arm in options['classifier_weights']:
        scores[arm] = [trial['validation_rgb_only']['selection_score'] for trial in trials if trial['arm'] == arm]
    averages = {arm: sum(values) / len(values) for arm, values in scores.items()}
    lock = {'dataset_fingerprint': data['fingerprint'], 'seeds': [parent['seed'] for parent in parents],
            'parent_checkpoint_hashes': {str(parent['seed']): parent['summary']['checkpoint_sha256'] for parent in parents},
            'per_seed_validation_scores': scores, 'mean_validation_scores': averages,
            'preferred_by_mean_validation_score': min(averages, key=averages.get), 'fine_tuned_checkpoints': trials}
    publish_fixed(output / 'validation-selection.json', lock)
    log(f"Committed validation selections for {len(trials)} fine-tunes. Preferred: {lock['preferred_by_mean_validation_score']}.")
    donors, mapping = geometry_derangement(samples, protocol['verification']['shuffle_seed'])
    publish_fixed(output / 'geometry-derangement.json', mapping)
    evaluate_selected(output, parents, trials, samples, dtype, donors)
    atomic_json(output / 'execution-summary.json', {'status': 'completed', 'replication_seeds': lock['seeds'],
                                                   'fine_tunes': len(trials), 'fine_tune_epochs': options['epochs'],
                                                   'validation_selection_sha256': sha256(output / 'validation-selection.json'),
                                                   'test_views': len(samples.splits['test'])})
    log('Fine-tuning and held-out verification complete.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=STUDY / 'protocol.json')
    parser.add_argument('--data', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=STUDY)
    args = parser.parse_args()
    run(args.protocol, args.data, args.output)
