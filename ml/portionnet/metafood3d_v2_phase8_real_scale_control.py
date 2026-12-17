"""Check whether crop-normalized features still react to a genuine rendered size change."""

from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_moge3_mesh_pairs as renders
from . import metafood3d_v2_seed7_mesh_virtual as virtual
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as paired
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, foreground_features


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-real-scale-control-v1')
ARMS = {'crop-normalized': ('crop', 'parts'), 'full-outline': ('full', 'outline'),
        'complete-probe': ('crop', 'parts', 'full', 'outline', 'geometry')}
WEIGHTS = {'crop': .5, 'parts': .25, 'full': .25, 'outline': .4, 'geometry': .3}


def kernels(real, query, known):
    grams = {}
    for name, training in real.items():
        x, y = training[known], query[name]
        width = x.shape[-1]
        if name in ('outline', 'geometry'):
            q = np.quantile(x.reshape(-1, width), (.05, .5, .95), axis=0).astype(np.float32)
            spread = ((q[2] - q[0]) / 3.2897).clip(.025)
            a = np.median(((x - q[1]) / spread).clip(-5., 5.), axis=1)
            b = ((y.reshape(-1, width) - q[1]) / spread).clip(-5., 5.)
            k = virtual.geometry_kernel
        else:
            center = x.mean((0, 1))
            a = common.unit(x.mean(1) - center)
            b = common.unit(y.reshape(-1, width) - center)
            k = paired.rgb_kernel
        grams[name] = k(a, a), k(b, a)
    return grams


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    ids, linear_sizes, _, cert = virtual.load(data, renders.OUTPUT)
    rgb, outline, rgb_hash = common.rgb_inputs(data)
    geometry, certificate = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    _, rgb_proof = paired.load_movements(data, paired.extraction.OUTPUT, ids, linear_sizes, cert, rgb_hash)
    with np.load(paired.extraction.OUTPUT / 'paired-rgb.npz', allow_pickle=False) as archive:
        scales = archive['scales'].astype(np.float64)
        altered = {name: archive[name] for name in paired.GROUPS}
    with np.load(renders.OUTPUT / 'features.npz', allow_pickle=False) as archive:
        altered['geometry'] = archive['features']
    items, _, _ = renders.checked_items(data)
    np.testing.assert_array_equal(ids, [i for i, _, _ in items])
    views = []
    for _, p, _ in items:
        with np.load(p, allow_pickle=False) as archive:
            frame = archive['rgb']
        view_feats = np.asarray([foreground_features(image) for image in frame.reshape(-1, *frame.shape[-3:])])
        views.append(view_feats.reshape(*frame.shape[:2], -1))
    altered['outline'] = np.asarray(views)
    real = {**dict(zip(paired.GROUPS, rgb, strict=True)), 'outline': outline, 'geometry': geometry}
    shape = (*altered['outline'].shape[:3], 2)
    predictions = {arm: np.full(shape, np.nan) for arm in ARMS}
    for known, held in data.folds(7):
        q = np.flatnonzero(np.isin(ids, held))
        if np.intersect1d(ids[q], known).size:
            raise ValueError('A transformed shape or its original must be out of the readout fit.')
        mats = kernels(real, {name: x[q] for name, x in altered.items()}, known)
        for name, labels in ARMS.items():
            gram, cross = [sum(WEIGHTS[k] * mats[k][dim] for k in labels) for dim in range(2)]
            estimate, _ = common.readout(gram, cross, np.log1p(data.targets[known].astype(np.float64)))
            predictions[name][q] = np.expm1(estimate.clip(0., 9.3)).reshape(-1, *shape[1:])
    true_ratio = scales ** 3
    midpoint = int(np.flatnonzero(scales == 1.)[0])
    rows = {}
    for name, values in predictions.items():
        if not np.isfinite(values).all():
            raise ValueError('Missing held render forecasts.')
        ratio = values / values[:, midpoint:midpoint + 1].clip(.01)
        rows[name] = {'median_predicted_ratio_by_scale_ml_kcal': np.median(ratio, axis=(0, 2)).tolist(),
                      'relative_size_mae_pp_by_scale_ml_kcal': (np.abs(ratio - true_ratio[None, :, None, None]).mean((0, 2)) * 100).tolist()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / 'held-scale-predictions.npz'
    np.savez_compressed(path, owners=ids, scales=scales, **predictions)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                                         'rgb_sha256': rgb_hash, 'geometry_sha256': certificate['features_sha256'],
                                         'mesh_features_sha256': cert['archive_sha256'], 'render_dino_sha256': rgb_proof['summary']['sha256'],
                                         'prediction_sha256': sha256(path), 'objects': len(ids), 'fixed_angles': shape[2],
                                         'linear_scales': scales.tolist(), 'synthetic_truth_ratio': true_ratio.tolist(),
                                         'results': rows, 'development_evaluations': 0, 'test_evaluations': 0})
    print(rows, flush=True)


if __name__ == '__main__':
    run()
