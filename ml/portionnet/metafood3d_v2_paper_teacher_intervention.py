"""Intervene on shape and size independently inside a fitted point-cloud teacher."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_paper_teacher import BatchData, OUTPUT, evaluate
from .metafood3d_v2_paper_teacher_data import image_features
from .metafood3d_v2_paper_teacher_results import compare, describe, masks, pairs
from .metafood3d_v2_train import ReproductionNet
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def interventions(batch):
    data = batch.data
    ids = data.val
    sources = np.empty_like(ids)
    mean = batch.bounds.clone()
    for i, obj in enumerate(ids):
        group = data.train[data.classes[data.train] == data.classes[obj]]
        if not len(group):
            raise ValueError('A held class requires a training reference.')
        native_size = batch.bounds[group].mean(dim=1)
        representative = torch.argmin((native_size - native_size.median()).abs()).item()
        sources[i] = group[representative]
        mean[obj] = batch.bounds[group].mean(dim=0)
    with np.load(data.root / 'geometry.npz', allow_pickle=False) as source:
        native_train = source['extents'][data.view_indices[data.train, 0] // VIEWS]
    native_std = torch.from_numpy(native_train).to(batch.device).log().std(dim=0, unbiased=False).clamp_min(1e-6)
    result = {'correct_pointcloud': batch}
    for name in ('same_class_shape', 'same_class_mean_length', 'same_class_shape_and_mean_length',
                 'length_times_0.8', 'length_times_1.25'):
        condition = copy(batch)
        if name in ('same_class_shape', 'same_class_shape_and_mean_length'):
            condition.points = batch.points.clone()
            condition.points[ids] = batch.points[sources]
        if name in ('same_class_mean_length', 'same_class_shape_and_mean_length'):
            condition.bounds = mean
        if name.startswith('length_times_'):
            factor = float(name.removeprefix('length_times_'))
            condition.bounds = batch.bounds.clone()
            condition.bounds[ids] += float(np.log(factor)) / native_std
        result[name] = condition
    return result, sources


def run(directory, arm, partial):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(PREPARED)
    protocol = read_json(directory / 'protocol.json')
    features = directory / 'imagenet-features.pt'
    if sha256(features) != protocol['features_sha256'] or arm not in protocol['arm_order'] or arm == 'rgb-only':
        raise ValueError('Expected matching frozen-feature model with 3D training.')
    original = BatchData(data, device, image_features(data, device, features), False)
    conditions, donors = interventions(original)
    predictions = {key: [] for key in conditions}
    completed = []
    for seed in protocol['seeds']:
        model_root = directory / f'{arm}-seed{seed}'
        checkpoint = model_root / 'model.pt'
        if partial and not (model_root / 'summary.json').is_file():
            continue
        meta = read_json(model_root / 'summary.json')
        if sha256(checkpoint) != meta['model_sha256']:
            raise ValueError('Teacher checkpoint hash does not match.')
        model = ReproductionNet(len(data.labels))
        del model.vit, model.resnet
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'])
        model.to(device)
        for key, case in conditions.items():
            _, forecast, _ = evaluate(model, case, True)
            predictions[key].append(forecast.reshape(len(data.val), VIEWS, 2))
        completed.append(seed)
    predictions = {name: np.stack(values).astype(np.float64) for name, values in predictions.items()}
    reference = predictions['correct_pointcloud']
    groups = masks(data)
    category_pairs = pairs(data)
    truth = data.targets[data.val].astype(np.float64)
    ids = np.array([data.objects[i]['object_id'] for i in data.val])
    summary = {}
    for name, values in predictions.items():
        result = describe(values, truth, groups, category_pairs, original.means)
        result['paired_vs_correct_pointcloud'] = compare(values, reference, truth, groups, original.means, ids)
        if name.startswith('length_times_'):
            ratio = (values[..., 0] + 1) / (reference[..., 0] + 1)
            result['predicted_volume_median_ratio_smoothed_1ml'] = float(np.median(ratio))
        summary[name] = result
        print(name, result['all']['mae'], result.get('predicted_volume_median_ratio_smoothed_1ml'), flush=True)
    stem = 'pointcloud-intervention-partial' if partial else 'pointcloud-intervention'
    ledger = directory / f'{stem}.npz'
    np.savez_compressed(ledger, development_ids=data.val, **predictions)
    atomic_json(directory / f'{stem}.json', {'protocol_sha256': sha256(directory / 'protocol.json'),
                'source_sha256': sha256(__file__), 'archive_sha256': sha256(ledger), 'arm': arm,
                'source_seeds': completed, 'historical_test_evaluations': 0,
                'shape_donors': {obj: data.objects[donor]['object_id'] for obj, donor in zip(ids, donors, strict=True)},
                'results': summary})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=OUTPUT)
    parser.add_argument('--arm', default='dual-correct')
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    run(args.directory, args.arm, args.partial)
