"""Replay the item-weight experiment with per-epoch loss and signed error."""

import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, seed_everything, sha256
from .compare_subset import save_csv
from .generalization_controls import budget_batches
from .nutrition5k_item_weight import (
    CLASSES, ITEM_MIN_G, RGB_RUN, RUN as BASELINE, SEEDS, head, load_targets, read_json,
)
from .nutrition5k_pilot_data import OUT, ROOT as RAW


RUN = Path('models/portionnet/runs/nutrition5k-item-weight-bias-v1')
EPOCHS = 100
CHECKPOINTS = (1, 10, 25, 50, 75, 100)
ARMS = {'log': 0., 'log_plus_grams': .5}
BETA = .2


def individual_losses(log_prediction, truth, medians):
    prediction = torch.expm1(log_prediction).clamp_min(0)
    log_loss = F.smooth_l1_loss(log_prediction, torch.log1p(truth), beta=BETA, reduction='none')
    gram_loss = F.smooth_l1_loss(prediction / medians, truth / medians, beta=BETA, reduction='none')
    return prediction, log_loss, gram_loss


def statistics(mask, truth, prediction, medians, log_loss, gram_loss, coefficient):
    count = int(mask.sum())
    result = {'n': count}
    if not count:
        return {**result, **{key: None for key in (
            'log_loss', 'gram_normalized_loss', 'weight_objective_loss', 'mae_g', 'bias_g',
            'rmse_g', 'under_fraction', 'median_mae_g', 'median_bias_g',
        )}}
    residual = (prediction - truth)[mask]
    median_residual = (medians - truth)[mask]
    result.update(
        log_loss=float(log_loss[mask].mean()),
        gram_normalized_loss=float(gram_loss[mask].mean()),
        weight_objective_loss=float((log_loss + coefficient * gram_loss)[mask].mean()),
        mae_g=float(np.abs(residual).mean()), bias_g=float(residual.mean()),
        rmse_g=float(np.sqrt(np.square(residual).mean())), under_fraction=float((residual < 0).mean()),
        median_mae_g=float(np.abs(median_residual).mean()), median_bias_g=float(median_residual.mean()),
    )
    return result


def score_split(weight, features, truth, medians, q3, coefficient):
    # Each split uses its own, consistent batch shape, including the original 30-row validation pass.
    with torch.inference_mode():
        log_prediction = weight(features) + torch.log1p(medians)
        prediction, log_loss, gram_loss = individual_losses(log_prediction, truth, medians)
    prediction, log_loss, gram_loss, truth, medians, q3 = (
        value.cpu().numpy().astype(np.float64) for value in (prediction, log_loss, gram_loss, truth, medians, q3)
    )
    assert np.isfinite(prediction).all() and np.isfinite(log_loss).all() and np.isfinite(gram_loss).all()
    present = truth >= ITEM_MIN_G
    above = present & (truth > q3)
    groups = {'above_train_class_q3': above, 'at_or_below_train_class_q3': present & ~above}

    def measure(mask):
        return statistics(mask, truth, prediction, medians, log_loss, gram_loss, coefficient)

    scores = measure(present)
    scores['tail'] = {name: measure(mask) for name, mask in groups.items()}
    by_class = {}
    for index, (key, _, _) in enumerate(CLASSES):
        columns = np.arange(len(CLASSES)) == index
        by_class[key] = measure(present & columns)
        by_class[key]['tail'] = {name: measure(mask & columns) for name, mask in groups.items()}
    scores['by_class'] = by_class
    return scores, prediction


def verify_replay(seed, history, snapshot, recognition, weight, mean, scale, log_medians, val, data):
    folder = BASELINE / f'seed{seed}'
    original = read_json(folder / 'history.json')
    replay = [{key: row[key] for key in ('epoch', 'class_training_loss', 'weight_training_loss')}
              for row in history[:50]]
    replay_diff = max(abs(a[key] - b[key]) for a, b in zip(replay, original)
                      for key in ('class_training_loss', 'weight_training_loss'))
    checkpoint = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    assert checkpoint['epoch'] == 50 and len(original) == len(replay) == 50
    tensors = {'mean': mean, 'scale': scale, 'log_medians': log_medians}
    max_parameter_difference = max(float((current.detach().cpu() - checkpoint[key]).abs().max())
                                   for key, current in tensors.items())
    for key, state in (('recognition', recognition.state_dict()), ('weight', weight.state_dict())):
        difference = max(float((value.detach().cpu() - checkpoint[key][name]).abs().max())
                         for name, value in state.items())
        max_parameter_difference = max(max_parameter_difference, difference)
    dish_index = {data['rows'][idx]['dish_id']: j for j, idx in enumerate(val)}
    class_index = {key: j for j, (key, _, _) in enumerate(CLASSES)}
    with (folder / 'validation-predictions.csv').open(newline='', encoding='utf-8') as stream:
        originals = list(csv.DictReader(stream))
    assert len(originals) == len(dish_index) * len(class_index)
    max_prediction_difference = max(abs(float(row['predicted_grams_if_selected']) -
                                         snapshot[dish_index[row['dish_id']], class_index[row['class']]])
                                    for row in originals)
    exact = replay == original and max_parameter_difference == 0 and max_prediction_difference == 0
    assert exact, (seed, replay_diff, max_parameter_difference, max_prediction_difference)
    return {'status': 'exact', 'epochs': 50, 'historical_train_loss_max_abs_diff': replay_diff,
            'checkpoint_tensor_max_abs_diff': max_parameter_difference,
            'prediction_max_abs_diff_g': float(max_prediction_difference), 'validation_class_predictions': len(originals)}


def fit(data, original_features, weights, seed, arm, coefficient, stamp):
    seed_everything(seed)
    folder = RUN / f'{arm}-seed{seed}'
    folder.mkdir(exist_ok=True)
    device = original_features.device
    indices = {split: [i for i, row in enumerate(data['rows']) if row['split'] == split] for split in ('train', 'val')}
    train = indices['train']
    mean = original_features[train].mean(0)
    scale = original_features[train].std(0, unbiased=False).clamp_min(.1)
    features = (original_features - mean) / scale
    grams = torch.tensor(weights, device=device, dtype=torch.float32)
    positive = grams >= ITEM_MIN_G
    known = positive | (grams == 0)
    portions = [grams[train, i][positive[train, i]] for i in range(len(CLASSES))]
    medians = torch.stack([values.quantile(.5) for values in portions])
    q3 = torch.stack([values.quantile(.75) for values in portions])
    log_medians = torch.log1p(medians)
    balance = ((known[train].sum(0) - positive[train].sum(0)) / positive[train].sum(0)).sqrt()
    recognition = head(features.shape[1]).to(device)
    weight = head(features.shape[1]).to(device)
    nn.init.zeros_(weight[-1].weight)
    nn.init.zeros_(weight[-1].bias)
    recognition_optim = torch.optim.AdamW(recognition.parameters(), lr=.001, weight_decay=.01)
    weight_optim = torch.optim.AdamW(weight.parameters(), lr=.001, weight_decay=.01)
    history, predictions = [], []
    replay = None
    for epoch in range(1, EPOCHS + 1):
        recognition.train()
        weight.train()
        recognition_losses, mass_losses, running_log, running_gram = [], [], [], []
        for batch in budget_batches(train, len(train), seed + epoch - 1):
            recognition_optim.zero_grad(set_to_none=True)
            logits = recognition(features[batch])
            cls_loss = F.binary_cross_entropy_with_logits(
                logits, positive[batch].float(), pos_weight=balance, reduction='none')[known[batch]].mean()
            cls_loss.backward()
            recognition_optim.step()
            observed = positive[batch]
            if observed.any():
                weight_optim.zero_grad(set_to_none=True)
                predicted_log = weight(features[batch]) + log_medians
                truth_batch = grams[batch]
                # Keep the precise operation sequence of the historical log-only reduction.
                log_loss = F.smooth_l1_loss(predicted_log[observed], torch.log1p(truth_batch[observed]), beta=BETA)
                predicted_g = torch.expm1(predicted_log).clamp_min(0)
                gram_loss = F.smooth_l1_loss((predicted_g / medians)[observed],
                                             (truth_batch / medians)[observed], beta=BETA)
                objective = log_loss + coefficient * gram_loss if coefficient else log_loss
                assert torch.isfinite(objective)
                objective.backward()
                weight_optim.step()
                running_log.append(float(log_loss.detach()))
                running_gram.append(float(gram_loss.detach()))
                mass_losses.append(float(objective.detach()))
            recognition_losses.append(float(cls_loss.detach()))
        record = {'epoch': epoch, 'class_training_loss': float(np.mean(recognition_losses)),
                  'weight_training_loss': float(np.mean(mass_losses)),
                  'running_log_loss': float(np.mean(running_log)), 'running_gram_loss': float(np.mean(running_gram))}
        weight.eval()
        prediction_by_split = {}
        for split, ids in indices.items():
            record[split], prediction_by_split[split] = score_split(
                weight, features[ids], grams[ids], medians, q3, coefficient)
        history.append(record)
        if epoch in CHECKPOINTS:
            for split, ids in indices.items():
                for local, index in enumerate(ids):
                    row = data['rows'][index]
                    for col, (key, _, _) in enumerate(CLASSES):
                        truth = float(weights[index, col])
                        if truth < ITEM_MIN_G:
                            continue
                        prediction = float(prediction_by_split[split][local, col])
                        threshold = float(q3[col])
                        predictions.append({'epoch': epoch, 'split': split, 'dish_id': row['dish_id'],
                                            'date_group': row['date_group'], 'class': key, 'true_grams': truth,
                                            'predicted_grams': prediction, 'error_g': prediction - truth,
                                            'train_class_q3_g': threshold, 'above_train_class_q3': truth > threshold})
            atomic_checkpoint(folder / f'epoch{epoch}.pt', {
                'epoch': epoch, 'seed': seed, 'arm': arm, 'stamp': stamp, 'weight': weight.state_dict(),
                'recognition': recognition.state_dict(), 'mean': mean, 'scale': scale, 'log_medians': log_medians,
                'label_ids': [key for key, _, _ in CLASSES],
            })
        if epoch == 50 and arm == 'log':
            replay = verify_replay(seed, history, prediction_by_split['val'], recognition,
                                   weight, mean, scale, log_medians, indices['val'], data)
        if epoch in (50, 75, 100):
            print(f'{arm} seed={seed} epoch={epoch} val MAE={record["val"]["mae_g"]:.3f} g', flush=True)
    atomic_json(folder / 'history.json', history)
    save_csv(folder / 'checkpoint-predictions.csv', predictions)
    return {'history': history, 'replay': replay,
            'train_class_q3_g': {key: float(q3[i]) for i, (key, _, _) in enumerate(CLASSES)}}


def flatten(results):
    all_epochs, class_epochs, tail_epochs = [], [], []
    for arm, runs in results.items():
        for seed, run in runs.items():
            for row in run['history']:
                for split in ('train', 'val'):
                    identifying = {'arm': arm, 'seed': seed, 'epoch': row['epoch'], 'split': split}
                    score = row[split]
                    all_epochs.append({**identifying, **{k: v for k, v in score.items() if k not in ('tail', 'by_class')},
                                       'running_objective_batch_mean': row['weight_training_loss'],
                                       'running_log_batch_mean': row['running_log_loss'],
                                       'running_gram_batch_mean': row['running_gram_loss']})
                    for key, group in score['by_class'].items():
                        class_epochs.append({**identifying, 'class': key, **{k: v for k, v in group.items() if k != 'tail'}})
                        for tail, stats in group['tail'].items():
                            tail_epochs.append({**identifying, 'class': key, 'tail': tail, **stats})
                    for key, stats in score['tail'].items():
                        tail_epochs.append({**identifying, 'class': 'all', 'tail': key, **stats})
    save_csv(RUN / 'epoch-metrics.csv', all_epochs)
    save_csv(RUN / 'class-epoch-metrics.csv', class_epochs)
    save_csv(RUN / 'tail-epoch-metrics.csv', tail_epochs)


def run():
    RUN.mkdir(parents=True, exist_ok=True)
    data = read_json(OUT / 'dataset.json')
    original = read_json(BASELINE / 'config.json')
    rgb_cache = RGB_RUN / 'rgb-features.npy'
    assert data['fingerprint'] == original['dataset_fingerprint'] == fingerprint({k: v for k, v in data.items() if k != 'fingerprint'})
    assert sha256(rgb_cache) == original['rgb_cache_sha256']
    splits = {split: [r for r in data['rows'] if r['split'] == split] for split in ('train', 'val')}
    assert len(splits['train']) == 90 and len(splits['val']) == 30
    assert not set((RAW / 'depth_test_ids.txt').read_text().split()).intersection(r['dish_id'] for r in data['rows'])
    assert not {r['date_group'] for r in splits['train']} & {r['date_group'] for r in splits['val']}
    weights = load_targets(data)
    np.testing.assert_array_equal(weights, np.array([r['class_grams'] for r in read_json(BASELINE / 'targets.json')]))
    config = {
        'dataset_fingerprint': data['fingerprint'], 'rgb_cache_sha256': sha256(rgb_cache),
        'baseline_config_sha256': sha256(BASELINE / 'config.json'), 'source_sha256': sha256(Path(__file__)),
        'seeds': list(SEEDS), 'epochs': EPOCHS, 'fixed_epoch_comparison': [50, 75, 100],
        'checkpoint_epochs': list(CHECKPOINTS), 'official_test_evaluations': 0,
        'eligibility': 'known food class and measured grams >= 30, at both training and evaluation',
        'tail': 'measured grams strictly above the training-only 75th percentile within each class',
        'base_loss': 'SmoothL1(log1p(prediction), log1p(truth), beta=.2)',
        'extra_loss': 'SmoothL1(clamp(expm1(predicted_log), min=0)/train_class_median, truth/train_class_median, beta=.2)',
        'extra_loss_coefficients': ARMS, 'epoch_loss': 'post-update arithmetic mean across eligible items in each split',
        'running_loss': 'arithmetic mean of optimization batch losses, corresponding to historical training loss',
        'optimizer': {'name': 'AdamW', 'lr': .001, 'weight_decay': .01},
        'held_fixed': 'features, preprocessing, classes, split, architecture, initialization, batches; no validation selection',
    }
    if (RUN / 'config.json').exists():
        assert read_json(RUN / 'config.json') == config, 'Use a new experiment directory for changed protocol'
    else:
        atomic_json(RUN / 'config.json', config)
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    features = torch.from_numpy(np.load(rgb_cache, allow_pickle=False)).to(device)
    assert features.shape == (120, 1280) and torch.isfinite(features).all()
    results = {}
    for arm, coefficient in ARMS.items():
        results[arm] = {str(seed): fit(data, features, weights, seed, arm, coefficient, fingerprint(config)) for seed in SEEDS}
    flatten(results)
    summary = {'arms': {arm: {seed: {'replay': result['replay'], 'train_class_q3_g': result['train_class_q3_g'],
                                    'selected_epochs': {str(e): result['history'][e - 1] for e in (50, 75, 100)}}
                              for seed, result in group.items()} for arm, group in results.items()},
               'validation_is_diagnostic_only': True, 'official_test_evaluations': 0}
    atomic_json(RUN / 'summary.json', summary)


if __name__ == '__main__':
    run()
