"""Two-stage, multi-label RGB recognition and independent weights per visible food class."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, fingerprint, seed_everything, sha256
from .compare_subset import save_csv
from .generalization_controls import budget_batches
from .nutrition5k_pilot_data import OUT, ROOT as RAW, parse_row
from .stability_study import log


RUN = Path('models/portionnet/runs/nutrition5k-item-weight-v1')
RGB_RUN = Path('models/portionnet/runs/nutrition5k-pilot-v1')
CLASSES = (
    ('pizza', '披萨', (11, 392)), ('broccoli', '西兰花', (27,)),
    ('sweet_potato_or_yam', '红薯类', (192, 437)), ('caesar_salad', '凯撒沙拉', (6,)),
    ('egg_whites', '蛋白', (128,)), ('salmon', '三文鱼', (332,)),
    ('mixed_berries', '混合莓果', (13,)), ('cauliflower', '花椰菜', (7,)),
)
ITEM_MIN_G = 30.
THRESHOLD = .5
EPOCHS = 50
SEEDS = (7, 13, 2023)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_targets(data):
    source = RAW / 'dish_metadata_cafe1.csv'
    assert sha256(source) == data['sources'][source.name]
    selected = {row['dish_id']: row for row in data['rows']}
    targets = {}
    id_to_class = {ingredient: i for i, (_, _, ids) in enumerate(CLASSES) for ingredient in ids}
    with source.open(encoding='utf-8', newline='') as f:
        for row in csv.reader(f):
            dish_id = row[0]
            if dish_id not in selected:
                continue
            parsed = parse_row(row)
            assert not parsed['flags'] and parsed['targets'] == selected[dish_id]['targets']
            grams = np.zeros(len(CLASSES), dtype=np.float64)
            for start in range(6, len(row), 7):
                ingredient = int(row[start].split('_')[-1])
                if ingredient in id_to_class:
                    grams[id_to_class[ingredient]] += float(row[start + 2])
            assert dish_id not in targets and np.isfinite(grams).all() and np.all(grams >= 0)
            assert grams.sum() <= parsed['targets'][1] + max(1., .02 * parsed['targets'][1])
            targets[dish_id] = grams
    assert targets.keys() == selected.keys()
    return np.stack([targets[row['dish_id']] for row in data['rows']])


def decode(probability, grams):
    return [
        {'food_id': key, 'food': name, 'confidence': round(float(probability[index]), 4), 'estimated_grams': round(float(grams[index]), 1)}
        for index, (key, name, _) in enumerate(CLASSES) if probability[index] >= THRESHOLD
    ]


def head(width):
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, len(CLASSES)))


def aggregate(probabilities, prediction, truth, medians):
    present = truth >= ITEM_MIN_G
    known = present | (truth == 0)
    detected = probabilities >= THRESHOLD
    matched = present & detected
    tp = int(matched.sum())
    fp = int((known & ~present & detected).sum())
    fn = int((present & ~detected).sum())
    error = np.where(known, np.abs(np.where(detected, prediction, 0) - truth), 0)
    constant_error = np.where(known, np.abs(np.where(detected, medians, 0) - truth), 0)
    multimenu = present.sum(axis=1) >= 2
    exact = np.all((present == detected) | ~known, axis=1)
    return {
        'dishes': len(truth), 'positive_items': int(present.sum()), 'ignored_small_items': int((~known).sum()),
        'true_positive': tp, 'false_positive': fp, 'false_negative': fn,
        'precision': tp / max(tp + fp, 1), 'recall': tp / max(tp + fn, 1), 'micro_f1': 2 * tp / max(2 * tp + fp + fn, 1),
        'exact_supported_class_sets': int(exact.sum()), 'multi_item_dishes': int(multimenu.sum()),
        'multi_item_exact_sets': int((exact & multimenu).sum()),
        'oracle_class_weight_mae_g': float(np.abs(prediction - truth)[present].mean()),
        'oracle_class_median_mae_g': float(np.abs(medians - truth)[present].mean()),
        'matched_only_weight_mae_g': float(error[matched].mean()) if tp else None,
        'end_to_end_item_l1_sum_mean_per_dish_g': float(error.sum(axis=1).mean()),
        'end_to_end_same_detection_median_l1_sum_mean_per_dish_g': float(constant_error.sum(axis=1).mean()),
        'missed_weight_error_mean_per_dish_g': float(error[present & ~detected].sum() / len(truth)),
        'false_positive_weight_error_mean_per_dish_g': float(error[known & ~present & detected].sum() / len(truth)),
    }


def fit(data, features, weights, seed, stamp):
    seed_everything(seed)
    run = RUN / f'seed{seed}'
    run.mkdir(exist_ok=True)
    device = features.device
    train = [i for i, row in enumerate(data['rows']) if row['split'] == 'train']
    val = [i for i, row in enumerate(data['rows']) if row['split'] == 'val']
    assert len(train) == 90 and len(val) == 30
    mean = features[train].mean(0)
    scale = features[train].std(0, unbiased=False).clamp_min(.1)
    features = (features - mean) / scale
    grams = torch.tensor(weights, device=device, dtype=torch.float32)
    positive = grams >= ITEM_MIN_G
    known = positive | (grams == 0)
    medians = torch.stack([grams[train, i][positive[train, i]].quantile(.5) for i in range(len(CLASSES))])
    log_medians = torch.log1p(medians)
    balance = ((known[train].sum(0) - positive[train].sum(0)) / positive[train].sum(0)).sqrt()
    recognition = head(features.shape[1]).to(device)
    weight = head(features.shape[1]).to(device)
    nn.init.zeros_(weight[-1].weight)
    nn.init.zeros_(weight[-1].bias)
    recognition_optim = torch.optim.AdamW(recognition.parameters(), lr=.001, weight_decay=.01)
    weight_optim = torch.optim.AdamW(weight.parameters(), lr=.001, weight_decay=.01)
    history = []
    for epoch in range(EPOCHS):
        recognition_losses, weight_losses = [], []
        for batch in budget_batches(train, len(train), seed + epoch):
            recognition_optim.zero_grad(set_to_none=True)
            logits = recognition(features[batch])
            observed = known[batch]
            cls_loss = F.binary_cross_entropy_with_logits(logits, positive[batch].float(), pos_weight=balance, reduction='none')[observed].mean()
            cls_loss.backward()
            recognition_optim.step()
            observed_weight = positive[batch]
            if observed_weight.any():
                weight_optim.zero_grad(set_to_none=True)
                predicted_log = weight(features[batch]) + log_medians
                mass_loss = F.smooth_l1_loss(predicted_log[observed_weight], torch.log1p(grams[batch][observed_weight]), beta=.2)
                mass_loss.backward()
                weight_optim.step()
                weight_losses.append(float(mass_loss.detach()))
            recognition_losses.append(float(cls_loss.detach()))
        history.append({'epoch': epoch + 1, 'class_training_loss': float(np.mean(recognition_losses)),
                        'weight_training_loss': float(np.mean(weight_losses))})
    # Fixed epoch and fixed threshold. Validation measurements do not select the checkpoint.
    recognition.eval()
    weight.eval()
    with torch.inference_mode():
        probability = recognition(features[val]).sigmoid().cpu().numpy()
        prediction = torch.expm1(weight(features[val]) + log_medians).clamp_min(0).cpu().numpy()
    assert np.isfinite(prediction).all()
    summary = aggregate(probability, prediction, weights[val], medians.cpu().numpy())
    outputs, rows = [], []
    for j, i in enumerate(val):
        dish_id = data['rows'][i]['dish_id']
        outputs.append({'dish_id': dish_id, 'items': decode(probability[j], prediction[j])})
        for k, (key, _, _) in enumerate(CLASSES):
            rows.append({'dish_id': dish_id, 'class': key, 'true_grams': weights[i, k], 'ignored': 0 < weights[i, k] < ITEM_MIN_G,
                         'confidence': float(probability[j, k]), 'predicted_grams_if_selected': float(prediction[j, k]),
                         'selected': bool(probability[j, k] >= THRESHOLD)})
    cfg = {'seed': seed, 'stamp': stamp, 'epoch': EPOCHS, 'label_ids': [row[0] for row in CLASSES]}
    atomic_checkpoint(run / 'model.pt', {**cfg, 'mean': mean, 'scale': scale, 'log_medians': log_medians,
        'recognition': recognition.state_dict(), 'weight': weight.state_dict()})
    atomic_json(run / 'history.json', history)
    atomic_json(run / 'validation-items.json', outputs)
    save_csv(run / 'validation-predictions.csv', rows)
    atomic_json(run / 'metrics.json', summary)
    return summary


def train():
    RUN.mkdir(parents=True, exist_ok=True)
    data = read_json(OUT / 'dataset.json')
    reference = read_json(RGB_RUN / 'config.json')
    assert data['fingerprint'] == reference['data_fingerprint'] == fingerprint({k: v for k, v in data.items() if k != 'fingerprint'})
    test_ids = set((RAW / 'depth_test_ids.txt').read_text().split())
    assert not test_ids.intersection(row['dish_id'] for row in data['rows'])
    assert not {r['date_group'] for r in data['rows'] if r['split'] == 'train'} & {r['date_group'] for r in data['rows'] if r['split'] == 'val'}
    cache = RGB_RUN / 'rgb-features.npy'
    assert sha256(cache) == reference['rgb_sha256']
    features = np.load(cache, allow_pickle=False)
    assert features.shape == (120, 1280) and np.isfinite(features).all()
    weights = load_targets(data)
    config = {'dataset_fingerprint': data['fingerprint'], 'rgb_cache_sha256': sha256(cache), 'source_sha256': sha256(Path(__file__)),
        'classes': [{'key': key, 'name': name, 'ingredient_ids': list(ids)} for key, name, ids in CLASSES],
        'epochs': EPOCHS, 'seeds': list(SEEDS), 'threshold': THRESHOLD, 'minimum_supervised_grams': ITEM_MIN_G,
        'selection': 'fixed epoch and threshold; no validation-based selection', 'official_test_evaluations': 0}
    if (RUN / 'config.json').exists():
        assert read_json(RUN / 'config.json') == config, 'Use a new output directory for a revised protocol'
    else:
        atomic_json(RUN / 'config.json', config)
    truth = [{'dish_id': row['dish_id'], 'split': row['split'], 'date_group': row['date_group'], 'class_grams': weights[i].tolist()}
             for i, row in enumerate(data['rows'])]
    atomic_json(RUN / 'targets.json', truth)
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    features = torch.from_numpy(features).to(device)
    records = {}
    for seed in SEEDS:
        log(f'Nutrition5k 逐食物试点开始种子 {seed}，双阶段 50 轮。')
        result = fit(data, features, weights, seed, fingerprint(config))
        records[str(seed)] = result
        log(f'Nutrition5k 逐食物试点完成种子 {seed}，类别 F1 {result["micro_f1"]:.3f}，给定正确类别的 MAE {result["oracle_class_weight_mae_g"]:.2f} g。')
    atomic_json(RUN / 'summary.json', {'records': records, 'test_evaluations': 0})


def infer(image_path, seed):
    from torchvision.models import ResNet18_Weights, ViT_B_16_Weights
    from .compare_frozen_students import load_backbones
    from .dataset import image_tensor
    from .generalization_controls import SmallHeadNet

    os.environ.setdefault('TORCH_HOME', str(Path('.cache/portionnet-weights').resolve()))
    torch.set_num_threads(8)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(RUN / f'seed{seed}' / 'model.pt', map_location=device, weights_only=True)
    assert checkpoint['stamp'] == fingerprint(read_json(RUN / 'config.json'))
    encoder = SmallHeadNet(92)
    known_backbones = {'vit': ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True),
                      'resnet': ResNet18_Weights.IMAGENET1K_V1.get_state_dict(check_hash=True)}
    load_backbones(encoder, known_backbones)
    encoder.to(device).eval()
    recognition, weight = head(1280).to(device).eval(), head(1280).to(device).eval()
    recognition.load_state_dict(checkpoint['recognition'])
    weight.load_state_dict(checkpoint['weight'])
    with Image.open(image_path) as image, torch.inference_mode():
        features = (encoder.encode(image_tensor(image).unsqueeze(0).to(device)) - checkpoint['mean']) / checkpoint['scale']
        probabilities = recognition(features).sigmoid()[0].cpu().numpy()
        grams = torch.expm1(weight(features) + checkpoint['log_medians']).clamp_min(0)[0].cpu().numpy()
    return {'items': decode(probabilities, grams), 'seed': seed, 'scope': 'eight-class development prototype'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--seed', type=int, default=7, choices=SEEDS)
    args = parser.parse_args()
    if args.image:
        print(json.dumps(infer(args.image, args.seed), ensure_ascii=False))
    else:
        train()
