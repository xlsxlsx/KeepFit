"""Test how much within-category volume is present in learned geometry features."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_paper_teacher import BatchData, OUTPUT
from .metafood3d_v2_paper_teacher_data import image_features
from .metafood3d_v2_paper_teacher_results import masks, pairs
from .metafood3d_v2_train import ReproductionNet
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def centers(values, labels, train, size):
    out = np.zeros((size, values.shape[-1]), dtype=np.float64)
    for category in np.unique(labels[train]):
        out[category] = values[train[labels[train] == category]].mean(0)
    if not set(labels).issubset(set(labels[train])):
        raise ValueError('This mechanism requires a training class reference.')
    return out[labels]


def calibrate(bank, config, priors, log_volume):
    centers_by_category = centers(bank.mean(1), config.classes, config.train, len(config.labels))
    deviations = bank.astype(np.float64) - centers_by_category[:, None]
    x = deviations[config.train].mean(1)
    scale = x.std(0).clip(1e-5)
    x = x / scale
    penalty = 2. * x.shape[1]
    weight = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (log_volume - priors)[config.train, 0])
    logs = priors[config.val] + (deviations[config.val] / scale).clip(-8., 8.) @ weight
    ceiling = log_volume[config.train].max() + np.log(2.)
    return np.expm1(logs.clip(0., ceiling))


@torch.no_grad()
def representations(model, data, has_point_training):
    model.eval()
    latent, adapted = [], []
    for batch in data.features.split(128):
        r = model.rgb(batch)
        latent.append(r.cpu().numpy())
        adapted.append(model.adapter(r).cpu().numpy())
    before = np.concatenate(latent).reshape(len(data.data.objects), VIEWS, -1)
    after = np.concatenate(adapted).reshape(len(data.data.objects), VIEWS, -1)
    signals = {'rgb_projection': before, 'student_adapter': after}
    if has_point_training:
        indices = torch.arange(len(data.data.objects), device=data.device)
        teacher = [model.encode_geometry(data.points[ix], data.bounds[ix]).cpu().numpy() for ix in indices.split(32)]
        signals['actual_pointcloud_diagnostic'] = np.concatenate(teacher)[:, None]
    return signals


def stats(predicted, data, ranges, comparison):
    volume = data.targets[data.val, None, 0]
    error = predicted - volume
    row = {kind: {'mae_ml': float(np.abs(error[mask]).mean()), 'bias_ml': float(error[mask].mean()),
                  'log_mae': float(np.abs(np.log1p(predicted[mask]) - np.log1p(volume[mask])).mean())}
           for kind, mask in ranges.items() if mask.any()}
    if len(comparison):
        small, large = comparison.T
        diff = predicted[large].mean(1) - predicted[small].mean(1)
        row['pair_order_pct'] = float(100 * ((diff > 0).mean() + .5 * (diff == 0).mean()))
    return row


def run(directory, partial):
    torch.set_num_threads(3)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config = Development.load(PREPARED)
    source = directory / 'imagenet-features.pt'
    features = image_features(config, device, source)
    data = BatchData(config, device, features, False)
    protocol = read_json(directory / 'protocol.json')
    if protocol['backbone_trainable'] or sha256(source) != protocol['features_sha256']:
        raise ValueError('Probe expects frozen pretrained image features.')
    ranges, comparison = masks(config), pairs(config)
    log_volume = np.log1p(config.targets[:, :1].astype(np.float64))
    prior = centers(log_volume, config.classes, config.train, len(config.labels))
    report = {'dataset': config.fingerprint, 'probe_penalty': '2 × feature count', 'fit_objects': len(config.train),
              'val_objects': len(config.val), 'historical_test_evaluations': 0, 'partial': partial,
              'baseline_training_class_log_mean': stats(np.expm1(prior[config.val]), config, ranges, comparison),
              'native_dimensions_diagnostic': stats(calibrate(data.bounds.cpu().numpy()[:, None], config, prior, log_volume),
                                                   config, ranges, comparison), 'results': {}}
    for arm in protocol['arm_order']:
        scores = {}
        for seed in protocol['seeds']:
            result = directory / f'{arm}-seed{seed}'
            if partial and not (result / 'summary.json').is_file():
                continue
            parent = read_json(result / 'summary.json')
            if sha256(result / 'model.pt') != parent['model_sha256']:
                raise ValueError(f'Model checkpoint changed in {result}.')
            model = ReproductionNet(len(config.labels))
            del model.vit, model.resnet
            model.load_state_dict(torch.load(result / 'model.pt', map_location='cpu', weights_only=True)['model'])
            model.to(device)
            output = {}
            for field, signal in representations(model, data, arm != 'rgb-only').items():
                estimate = calibrate(signal, config, prior, log_volume)
                output[field] = stats(estimate, config, ranges, comparison)
            scores[seed] = output
            print(arm, seed, {signal: metrics['all']['mae_ml'] for signal, metrics in output.items()}, flush=True)
        if scores:
            report['results'][arm] = scores
    atomic_json(directory / ('partial-scale-probe.json' if partial else 'scale-probe.json'), report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=OUTPUT)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    run(args.directory, args.partial)
