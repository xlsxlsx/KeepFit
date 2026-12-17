"""Single-view RGB development experiments on the original MetaFood3D v2 split."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, seed_everything, sha256
from .compare_subset import save_csv
from .metafood3d_v2_data import PREPARED, load_index

OUTPUT = Path('research/portionnet/metafood3d-v2-under30-v1')
PRIOR = Path('research/portionnet/metafood3d-v2-directions-v1')
GATE = .30
SCREEN_SEED = 7
VIEWS = 20
GEOMETRY_DIM = 16


@dataclass
class Development:
    root: Path
    fingerprint: str
    objects: list
    targets: np.ndarray
    classes: np.ndarray
    labels: list
    view_indices: np.ndarray
    train: np.ndarray
    val: np.ndarray

    @classmethod
    def load(cls, root):
        data = load_index(root)
        reference = read_json(PRIOR / 'protocol.json')
        if data['fingerprint'] != reference['dataset_fingerprint']:
            raise ValueError('This experiment uses the original MetaFood3D v2 development split.')
        rows = [row for row in data['objects'] if row['split'] in ('train', 'val')]
        if any(len(row['views']) != VIEWS for row in rows):
            raise ValueError('Expected twenty separate RGB views per object.')
        labels = {name: i for i, name in enumerate(data['labels'])}
        training = np.array([row['split'] == 'train' for row in rows])
        return cls(root, data['fingerprint'], rows, np.array([row['targets'] for row in rows], np.float32),
                   np.array([labels[row['class_name']] for row in rows]), data['labels'],
                   np.array([row['first_view'] for row in rows])[:, None] + np.arange(VIEWS),
                   np.flatnonzero(training), np.flatnonzero(~training))

    def rgb_cache(self):
        return np.load(self.root / 'rgb.npy', mmap_mode='r', allow_pickle=False)

    def folds(self, seed):
        rng = np.random.default_rng(seed)
        folds = [[] for _ in range(5)]
        offset = 0
        for label in np.unique(self.classes[self.train]):
            members = rng.permutation(self.train[self.classes[self.train] == label])
            for i, member in enumerate(members):
                folds[(i + offset) % len(folds)].append(int(member))
            offset = (offset + len(members)) % len(folds)
        return [(np.setdiff1d(self.train, fold), np.asarray(fold)) for fold in folds]


def foreground_features(image):
    """Measure the object in image coordinates before any crop or resizing."""
    mask = image.max(axis=-1) > 2
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError('No foreground RGB pixels in a development view.')
    height, width = image.shape[:2]
    h, w = np.ptp(y) + 1, np.ptp(x) + 1
    yy, xx = (y - y.mean()) / height, (x - x.mean()) / width
    second = np.array([(yy * yy).mean(), (xx * xx).mean(), (yy * xx).mean()])
    eigenvalues = np.linalg.eigvalsh([[second[0], second[2]], [second[2], second[1]]])
    perimeter = (np.count_nonzero(mask[1:, :] != mask[:-1, :]) +
                 np.count_nonzero(mask[:, 1:] != mask[:, :-1]) +
                 mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum())
    geometry = [np.log(len(x) / (height * width)), np.log(h / height), np.log(w / width),
                np.log(len(x) / (h * w)), np.log(perimeter / (height + width)),
                np.log(perimeter / np.sqrt(len(x))), *np.log(np.maximum(eigenvalues, 1e-7)),
                abs(x.mean() / width - .5), y.mean() / height,
                (np.sqrt(second[0]) / (h / height)), (np.sqrt(second[1]) / (w / width)),
                abs(second[2]) / max(np.sqrt(second[0] * second[1]), 1e-7),
                (y.mean() - y.min()) / h, (x.mean() - x.min()) / w]
    pixels = image[mask].astype(np.float32) / 255
    # The subsample keeps the percentile and colour calculations cheap on large masks.
    pixels = pixels[::max(len(pixels) // 800, 1)]
    brightness = pixels.mean(1)
    saturation = (pixels.max(1) - pixels.min(1)) / np.maximum(pixels.max(1), .02)
    color = [*pixels.mean(0), *pixels.std(0), *(pixels[:, :2] - pixels[:, 2:]).mean(0),
             *np.quantile(brightness, [.1, .5, .9]), saturation.mean(), saturation.std()]
    return np.asarray(geometry + color, dtype=np.float32)


def foreground_cache(data, output):
    path = output / 'foreground.npz'
    source = sha256(Path(__file__))
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            if cached['fingerprint'].item() == data.fingerprint and cached['source'].item() == source:
                return cached['features']
    rgb = data.rgb_cache()
    features = []
    for offset, views in enumerate(data.view_indices, 1):
        features.append(np.stack([foreground_features(rgb[view]) for view in views]))
        if offset % 128 == 0:
            print(f'Foreground features {offset}/{len(data.objects)} objects.', flush=True)
    features = np.stack(features)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, fingerprint=data.fingerprint, source=source, features=features)
    temporary.replace(path)
    return features


def mean_and_std(x):
    return x.mean((0, 1)), x.flatten(0, 1).std(0, unbiased=False).clamp_min(1e-5)


def kernel_features(x, anchor, nonlinear):
    dot = (x @ anchor.T) / x.shape[-1]
    if nonlinear:
        d2 = (x.square().mean(-1, keepdim=True) + anchor.square().mean(-1) - 2 * dot).clamp_min(0)
        dot = .45 * dot + 2 * torch.exp(-.5 * d2) + torch.exp(-2 * d2)
    return 1 + dot


def kernel_fit(features, targets, train, query, nonlinear, penalties):
    center, spread = mean_and_std(features[train])
    normalized = (features - center) / spread
    anchor = normalized[train].mean(1)
    gram = kernel_features(anchor, anchor, nonlinear)
    cross = kernel_features(normalized[query], anchor, nonlinear)
    eye = torch.eye(len(train), dtype=gram.dtype, device=gram.device)
    expected = targets[train]
    average = expected.mean(0)
    log_weights = torch.linalg.solve(gram[None] + penalties[:, None, None] * eye,
                                     (expected - average).expand(len(penalties), -1, -1))
    prediction = torch.einsum('qvn,pnt->pqvt', cross, log_weights) + average
    return prediction, (center, spread, anchor, log_weights, average)


def metrics(data, prediction, query):
    expected = data.targets[query, None, :]
    error = np.asarray(prediction, dtype=np.float64) - expected
    if not np.isfinite(error).all() or np.min(prediction) < 0:
        raise ValueError('Invalid physical predictions.')
    mae = np.abs(error).mean((0, 1))
    positive = expected > 0
    pct = np.divide(np.abs(error), expected, out=np.zeros_like(error), where=positive)
    return {'selection_score': float((mae / data.targets[data.train].astype(np.float64).mean(0)).mean()),
            'volume_mae_ml': float(mae[0]), 'energy_mae_kcal': float(mae[1]),
            'volume_mape_pct': float(100 * pct[:, :, 0][positive[:, 0, 0]].mean()),
            'energy_mape_pct': float(100 * pct[:, :, 1][positive[:, 0, 1]].mean()),
            'objects': len(query), 'views': len(query) * VIEWS}


def save_predictions(path, data, prediction, query):
    rows = []
    for i, values in zip(query, prediction, strict=True):
        row = data.objects[i]
        v, e = data.targets[i]
        for view, (pv, pe) in zip(row['views'], values, strict=True):
            rows.append({'object_id': row['object_id'], 'rgb_member': view, 'class_name': row['class_name'],
                         'true_volume_ml': float(v), 'volume_ml': float(pv),
                         'true_energy_kcal': float(e), 'energy_kcal': float(pe)})
    save_csv(path, rows)


def select_kernel(data, variants, seed, device):
    """Select penalties and feature groups on object-disjoint training folds."""
    target = torch.as_tensor(data.targets, device=device).log()
    penalties = torch.tensor([.02, .1, .5, 2., 10.], device=device)
    folds = data.folds(seed)
    records, predictions = [], []
    for name, feature, nonlinear in variants:
        features = torch.as_tensor(feature, dtype=torch.float32, device=device)
        oof = torch.empty((len(penalties), len(data.objects), VIEWS, 2), device=device)
        for train, query in folds:
            logs, _ = kernel_fit(features, target, train, query, nonlinear, penalties)
            oof[:, query] = logs.clamp(-5, 9).exp()
        errors = (oof[:, data.train] - target[data.train][None, :, None].exp()).abs().mean((1, 2))
        chosen = errors.argmin(0)
        record = {'name': name, 'nonlinear': nonlinear, 'penalties': penalties.tolist(),
                  'training_cv_mae': errors.tolist(), 'chosen_indices': chosen.tolist()}
        logs, state = kernel_fit(features, target, data.train, data.val, nonlinear, penalties)
        selected = torch.stack([logs[chosen[t], :, :, t] for t in range(2)], dim=-1)
        values = selected.clamp(-5, 9).exp().cpu().numpy()
        record['validation'] = metrics(data, values, data.val)
        predictions.append((values, state))
        records.append(record)
    return records, predictions


def scale_experiment(data, features, output, seed, device):
    variants = [('area', features[:, :, :1], False), ('outline_linear', features[:, :, :GEOMETRY_DIM], False),
                ('outline_kernel', features[:, :, :GEOMETRY_DIM], True), ('outline_and_color', features, True)]
    records, predictions = select_kernel(data, variants, seed, device)
    for record, (prediction, state) in zip(records, predictions, strict=True):
        name = record['name']
        save_predictions(output / f'{name}-validation.csv', data, prediction, data.val)
        center, spread, anchor, weights, average = state
        slots = record['chosen_indices']
        np.savez_compressed(output / f'{name}.npz', center=center.cpu(), spread=spread.cpu(), anchor=anchor.cpu(),
                            coefficients=torch.stack([weights[slots[i], :, i] for i in range(2)], 1).cpu(),
                            average=average.cpu(), nonlinear=record['nonlinear'])
        print(f"{name} RGB score {record['validation']['selection_score']:.6f}", flush=True)
    # Choose the composite candidate on training folds; all validation scores are diagnostic.
    chosen = min(range(len(records)), key=lambda i: sum(records[i]['training_cv_mae'][slot][t] / scale
                 for t, (slot, scale) in enumerate(zip(records[i]['chosen_indices'],
                                                       data.targets[data.train].mean(0), strict=True))))
    result = {'stage': 'foreground', 'seed': seed, 'dataset_fingerprint': data.fingerprint, 'threshold': GATE,
              'folds': [[data.objects[i]['object_id'] for i in query] for _, query in data.folds(seed)],
              'selected_by_training_cv': records[chosen]['name'], 'candidates': records}
    atomic_json(output / 'scale-results.json', result)
    return result


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    seed_everything(SCREEN_SEED)
    data = Development.load(args.prepared)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Seed {SCREEN_SEED}, {len(data.train)} train and {len(data.val)} validation objects.', flush=True)
    scale_experiment(data, foreground_cache(data, args.output), args.output, SCREEN_SEED, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
