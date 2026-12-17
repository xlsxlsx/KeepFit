"""Estimate physical portions by matching training objects and correcting projected scale."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS
from .metafood3d_v2_under30 import foreground_cache, mean_and_std, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS

FEATURES = {'crop': (0., 0.), 'crop_with_shape': (0., .12), 'crop_and_full': (.30, 0.),
            'crop_full_and_shape': (.30, .12)}
RECIPES = list(product((1.25, 1.5, 1.75), (1, 5, 15), (.04, .12)))


def build_references(features, train):
    centered = features - features[train].mean((0, 1))
    vit, resnet = centered[..., :768], centered[..., 768:]
    return torch.cat([F.normalize(vit, dim=-1) * .8, F.normalize(resnet, dim=-1) * .6], -1)


def invariant_shape(shape):
    # Use geometry and colour cues after removing the absolute apparent size.
    summary = shape.clone()
    summary[..., [1, 2, 4]] -= .5 * summary[..., :1]
    summary[..., 6:8] -= summary[..., :1]
    dimensions = [1, 2, 3, 5, 6, 7, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27]
    return summary[..., dimensions]


def conditional_median(values, score, temperature):
    order = values.argsort(dim=1)
    probability = (score / temperature).softmax(1).unsqueeze(-1).expand_as(values)
    cdf = probability.gather(1, order).cumsum(1)
    index = (cdf < .5).sum(1, keepdim=True).clamp_max(values.shape[1] - 1)
    return values.gather(1, order.gather(1, index)).squeeze(1)


def predict_all(target, crop, full, shape, train, query):
    geometry = invariant_shape(shape)
    center, spread = mean_and_std(geometry[train])
    geometry = (geometry - center) / spread
    geom = geometry.flatten(0, 1)
    crop = build_references(crop, train)
    full = build_references(full, train)
    crop_refs, full_refs, geom_refs = (source[train].flatten(0, 1).T.contiguous() for source in (crop, full, geometry))
    area = shape[:, :, 0]
    ids = (torch.as_tensor(query, device=shape.device)[:, None] * VIEWS +
           torch.arange(VIEWS, device=shape.device)).flatten()
    values = torch.empty((len(FEATURES), len(RECIPES), len(ids), 2), device=shape.device)
    for offset in range(0, len(ids), 160):
        idx = ids[offset:offset + 160]
        by_crop = crop.flatten(0, 1)[idx] @ crop_refs
        by_full = full.flatten(0, 1)[idx] @ full_refs
        difference = (geom[idx].square().mean(1, keepdim=True) + geom_refs.square().mean(0) -
                      2 * (geom[idx] @ geom_refs) / geom.shape[1]).clamp(0, 12)
        for i, (use_full, use_shape) in enumerate(FEATURES.values()):
            similarity = (1 - use_full) * by_crop + use_full * by_full - use_shape * difference
            score, angle = similarity.reshape(len(idx), len(train), VIEWS).max(2)
            strengths, object_ids = score.topk(15, dim=1)
            match = torch.as_tensor(train, device=shape.device)[object_ids]
            scale = (area.flatten()[idx, None] - area[match, angle.gather(1, object_ids)]).clamp(-4, 4)
            for k, (exponent, count, temperature) in enumerate(RECIPES):
                examples = (target[match[:, :count]] + exponent * scale[:, :count, None]).clamp(-6, 9)
                prediction = conditional_median(examples, strengths[:, :count], temperature)
                values[i, k, offset:offset + len(idx)] = prediction.exp()
    return values.reshape(len(FEATURES), len(RECIPES), len(query), VIEWS, 2)


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    shape = torch.as_tensor(foreground_cache(data, args.output), device=device)
    input_paths = [args.assets / f'imagenet-{name}.npy' for name in ('crop', 'full')]
    crop, full = [torch.as_tensor(np.load(path, allow_pickle=False), device=device) for path in input_paths]
    target = torch.as_tensor(data.targets, device=device).clamp_min(1e-6).log()
    totals = torch.zeros((len(FEATURES), len(RECIPES), 2), device=device)
    for number, (train, query) in enumerate(data.folds(SCREEN_SEED), 1):
        pred = predict_all(target, crop, full, shape, train, query)
        totals += (pred - target[None, None, query, None].exp()).abs().sum((2, 3))
        print(f'Object-disjoint fold {number}/5 finished.', flush=True)
    average = totals / (len(data.train) * VIEWS)
    # Each method picks its regression settings entirely from the training objects.
    chosen = average.argmin(1)
    all_validation = predict_all(target, crop, full, shape, data.train, data.val)
    records = []
    for i, name in enumerate(FEATURES):
        indices = chosen[i].tolist()
        combined = torch.stack([all_validation[i, index, :, :, k] for k, index in enumerate(indices)], -1)
        prediction = combined.cpu().numpy()
        report = metrics(data, prediction, data.val)
        save_predictions(args.output / f'neighbor-{name}-validation.csv', data, prediction, data.val)
        records.append({'candidate': name, 'parameters': [RECIPES[j] for j in indices], 'cv_mae': average[i].tolist(),
                        'validation': report})
        print(f"Neighbors {name} score {report['selection_score']:.6f} volume {report['volume_mae_ml']:.2f} "
              f"energy {report['energy_mae_kcal']:.2f}.", flush=True)
    atomic_json(args.output / 'neighbor-results.json', {'seed': SCREEN_SEED, 'threshold': GATE,
                'dataset_fingerprint': data.fingerprint, 'source_sha256': sha256(Path(__file__)),
                'inputs_sha256': {p.name: sha256(p) for p in input_paths}, 'candidates': records,
                'recipes': RECIPES, 'feature_weights': FEATURES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
