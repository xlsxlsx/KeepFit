"""Teach a single-image thickness estimate to respond to real same-camera size changes."""

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from . import metafood3d_v2_thickness_map_readout as profiles
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


WEIGHTS = (0., .5, 2., 8.)


def estimate(train, truth, query, weight):
    center, spread = train.reshape(-1, train.shape[-1]).mean(0), train.reshape(-1, train.shape[-1]).std(0).clip(.025)
    a, b = (((x - center) / spread).clip(-6., 6.) for x in (train, query))
    y = np.log(truth)
    rows = a.reshape(-1, a.shape[-1])
    typical = y.mean(0).mean((0, 1))
    matrix = rows.T @ rows / len(rows) + .10 * np.eye(rows.shape[1])
    response = rows.T @ (y.reshape(-1, y.shape[-1]) - typical) / len(rows)
    if weight:
        difference = (a[:, (0, 2)] - a[:, 1:2]).reshape(-1, a.shape[-1])
        target = (y[:, (0, 2)] - y[:, 1:2]).reshape(-1, y.shape[-1])
        matrix += weight * (difference.T @ difference) / len(difference)
        response += weight * (difference.T @ target) / len(difference)
    beta = np.linalg.solve(matrix, response)
    return np.exp(b @ beta + typical)


def run():
    data = Development.load(PREPARED)
    geometry, _, _, _, silhouette, rgb, depth, proof = profiles.read_inputs(data)
    ids = geometry['ids']
    native = geometry['span_native']
    rays = geometry['coverage']
    expected_span = (native * rays).sum((-1, -2)) / rays.sum((-1, -2)).clip(1.e-6)
    true_volume = data.targets[ids, 0, None, None] * geometry['scales'][None, :, None] ** 3
    true_volume = np.broadcast_to(true_volume, expected_span.shape)
    size = expected_span.shape
    truth = np.stack((expected_span, true_volume), axis=-1).astype(np.float64)
    structured = np.column_stack((silhouette, depth)).reshape(*size, -1)
    predictions = {str(weight): np.full_like(truth, np.nan) for weight in WEIGHTS}
    for fit, held in data.folds(7):
        a, b = (np.flatnonzero(np.isin(ids, select)) for select in (fit, held))
        appearance = []
        for kind in rgb:
            examples = kind.reshape(*size, -1)
            prototype = examples[a].mean((1, 2))
            pca = PCA(n_components=24, svd_solver='randomized', random_state=7).fit(prototype)
            projected = pca.transform(kind).reshape(*size, -1)
            appearance.append(projected)
        combined = np.concatenate((structured, *appearance), axis=-1)
        for weight in WEIGHTS:
            predictions[str(weight)][b] = estimate(combined[a], truth[a], combined[b], weight)
        print(f'Paired scale fit, held {len(b)} foods.', flush=True)
    if not all(np.isfinite(x).all() for x in predictions.values()):
        raise ValueError('Missing independent thickness predictions.')
    base = predictions['0.0']
    rows = {}
    for key, value in predictions.items():
        d_error = abs(value[..., 0] / expected_span - 1.) * 100.
        change = (d_error - abs(base[..., 0] / expected_span - 1.) * 100.).ravel()
        rows[key] = {'thickness_median_pct': float(np.median(d_error)), 'thickness_mean_pct': float(d_error.mean()),
                     'thickness_paired_vs_unconstrained_pp': profiles.paired(change, np.repeat(ids, size[1] * size[2])),
                     'thickness_size_response': profiles.size_response(value[..., 0], expected_span, size),
                     'volume_mae_ml': float(abs(value[..., 1] - true_volume).mean()),
                     'volume_size_response': profiles.size_response(value[..., 1], true_volume, size)}
    archive = profiles.OUTPUT / 'matched-scale-thickness-predictions.npz'
    np.savez_compressed(archive, ids=ids, scales=geometry['scales'], angles=geometry['angles'], truth=truth, **predictions)
    atomic_json(profiles.OUTPUT / 'matched-scale-thickness-results.json', {'results': rows, 'source_sha256': sha256(Path(__file__)),
                'prediction_sha256': sha256(archive), 'input_hashes': proof, 'images_per_prediction': 1,
                'original_development_evaluations': 0, 'historical_test_evaluations': 0})
    print(rows, flush=True)


if __name__ == '__main__':
    run()
