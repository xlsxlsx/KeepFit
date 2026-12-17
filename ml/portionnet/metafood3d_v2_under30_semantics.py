"""Compare single-view geometry and food-appearance regression on seed 7."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_checkpoint, atomic_json, seed_everything, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development, GATE, OUTPUT, SCREEN_SEED, VIEWS
from .metafood3d_v2_under30 import foreground_cache, kernel_features, mean_and_std, metrics, save_predictions
from .metafood3d_v2_under30_rgb import ASSETS

REGULARIZATION = (.02, .1, .5, 2., 10.)
AREA_EXPONENT = 1.5
METHODS = ('crop_ridge', 'crop_and_full_ridge', 'crop_category', 'crop_and_full_category')


def representation(embedding, train):
    center = embedding[train].mean((0, 1))
    e = F.normalize(embedding - center, dim=-1)
    return e, F.normalize(e[train].mean(1), dim=-1), center


def appearance_kernel(embeddings, train, query):
    train_similarity, query_similarity, states = [], [], []
    for embedding in embeddings:
        e, reference, center = representation(embedding, train)
        train_similarity.append(reference @ reference.T)
        query_similarity.append(e[query] @ reference.T)
        states.append((center, reference))
    train_similarity = torch.stack(train_similarity).mean(0)
    query_similarity = torch.stack(query_similarity).mean(0)
    # The linear term shares signal beyond the nearest objects.
    def kernel(similarity):
        return .5 * similarity + torch.exp(3 * (similarity - 1)) + torch.exp(9 * (similarity - 1))

    return kernel(train_similarity), kernel(query_similarity), states


def ridge(gram, cross, labels, penalties):
    eye = torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
    center = labels.mean(0)
    weights = torch.linalg.solve(gram[None] + penalties[:, None, None] * eye,
                                 (labels - center).expand(len(penalties), -1, -1))
    return torch.einsum('qvn,pnt->pqvt', cross, weights) + center, weights, center


def category_prediction(gram, cross, data, train, query_area, object_area, targets, penalties):
    classes = torch.as_tensor(data.classes[train], device=gram.device)
    known = F.one_hot(classes, len(data.labels)).float()
    logits, weights, center = ridge(gram, cross, known, penalties)
    residual = targets[train] - object_area
    # Each class estimates an offset to the shared projected-area scale law.
    offsets = (known.T @ residual + .4 * residual.median(0).values) / (known.sum(0)[:, None] + .4)
    present = known.sum(0) > 0
    logits[..., ~present] = -torch.inf
    predictions = []
    for temperature in (.04, .10, .20):
        probability = (logits / temperature).softmax(-1)
        medians = []
        for target in range(2):
            order = offsets[:, target].argsort()
            cdf = probability[..., order].cumsum(-1)
            index = (cdf < .5).sum(-1).clamp_max(len(order) - 1)
            medians.append(offsets[order[index], target])
        predictions.append(torch.stack(medians, -1) + query_area)
    return torch.cat(predictions), {'weights': weights.cpu(), 'center': center.cpu(),
                                    'offsets': offsets.cpu(), 'present': present.cpu()}, logits


def candidates(data, shape, appearance, train, query, kind, penalties, target):
    area = shape[:, :, :1] * AREA_EXPONENT
    gram, cross, states = appearance_kernel(appearance, train, query)
    if kind.endswith('category'):
        logs, model, logits = category_prediction(gram, cross, data, train, area[query], area[train].mean(1),
                                                  target, penalties)
        accuracy = (logits.argmax(-1).cpu().numpy() == data.classes[query, None][None]).mean(axis=(1, 2))
    else:
        center, spread = mean_and_std(shape[train])
        normalized = (shape - center) / spread
        reference = normalized[train].mean(1)
        gram = gram + .35 * kernel_features(reference, reference, True)
        cross = cross + .35 * kernel_features(normalized[query], reference, True)
        logs, weights, offset = ridge(gram, cross, target[train] - area[train].mean(1), penalties)
        logs = logs + area[query]
        accuracy = None
        model = {'center': center.cpu(), 'spread': spread.cpu(), 'reference': reference.cpu(),
                 'weights': weights.cpu(), 'offset': offset.cpu()}
    model['appearance'] = [(center.cpu(), reference.cpu()) for center, reference in states]
    return logs.clamp(-6, 9).exp(), model, accuracy


def screen(data, features, args, device):
    crop, full = [torch.as_tensor(np.load(args.assets / f'imagenet-{view}.npy', allow_pickle=False), device=device)
                  for view in ('crop', 'full')]
    shape = torch.as_tensor(features, device=device)
    target = torch.as_tensor(data.targets, device=device).clamp_min(1e-6).log()
    penalties = torch.tensor(REGULARIZATION, device=device)
    coverage = {name: sha256(args.assets / f'imagenet-{name}.json') for name in ('crop', 'full')}
    folds = data.folds(SCREEN_SEED)
    records = []
    for method in METHODS:
        appearance = [crop[..., :768], crop[..., 768:]]
        if 'and_full' in method:
            appearance.extend([full[..., :768], full[..., 768:]])
        rows = len(penalties) * (3 if method.endswith('category') else 1)
        oof = torch.empty((rows, len(data.objects), VIEWS, 2), device=device)
        for train, query in folds:
            oof[:, query], _, _ = candidates(data, shape, appearance, train, query, method, penalties, target)
        cv_mae = (oof[:, data.train] - target[None, data.train, None].exp()).abs().mean((1, 2))
        chosen = cv_mae.argmin(0)
        all_predictions, model, accuracy = candidates(data, shape, appearance, data.train, data.val,
                                                      method, penalties, target)
        prediction = torch.stack([all_predictions[chosen[i], :, :, i] for i in range(2)], dim=-1).cpu().numpy()
        index = chosen.tolist()
        validation = metrics(data, prediction, data.val)
        record = {'candidate': method, 'options': rows, 'cv_mae': cv_mae.tolist(), 'chosen_indices': index,
                  'cv_score': float((cv_mae[chosen, [0, 1]].cpu().numpy() / data.targets[data.train].mean(0)).mean()),
                  'validation': validation}
        if accuracy is not None:
            record['validation_top1'] = float(accuracy[index[1] % len(penalties)])
        save_predictions(args.output / f'{method}-validation.csv', data, prediction, data.val)
        atomic_checkpoint(args.output / f'{method}.pt', {'state': model, 'config': record})
        records.append(record)
        print(f"{method} RGB score {validation['selection_score']:.6f}, "
              f"volume {validation['volume_mae_ml']:.2f}, energy {validation['energy_mae_kcal']:.2f}", flush=True)
    atomic_json(args.output / 'semantics-results.json', {'seed': SCREEN_SEED, 'dataset_fingerprint': data.fingerprint,
                'threshold': GATE, 'embedding_provenance_sha256': coverage, 'regularization': REGULARIZATION,
                'shared_area_exponent': AREA_EXPONENT, 'candidates': records})


def run(args):
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    screen(data, foreground_cache(data, args.output), args, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--assets', type=Path, default=ASSETS)
    run(parser.parse_args())
