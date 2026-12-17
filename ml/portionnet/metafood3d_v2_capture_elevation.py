"""Compare changes of direction and camera elevation on reviewed synthetic mesh renders."""

import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_moge3_mesh_pairs as source
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/portionnet-capture-elevation-v1')
AZIMUTHS = (17, 107, 197, 287)
ELEVATIONS = (14, 49)
RIDGE = .10
ARMS = {
    'low_single': ((0, 0),),
    'azimuth_90': ((0, 0), (1, 0)),
    'azimuth_180': ((0, 0), (2, 0)),
    'elevation_35': ((0, 0), (0, 1)),
    'combined_90_35': ((0, 0), (1, 1)),
    'combined_180_35': ((0, 0), (2, 1)),
    'four_low': ((0, 0), (1, 0), (2, 0), (3, 0)),
    'four_mixed': ((0, 0), (2, 0), (1, 1), (3, 1)),
}
CONTRASTS = (('elevation_35', 'azimuth_90'), ('elevation_35', 'azimuth_180'),
             ('combined_90_35', 'azimuth_90'), ('combined_180_35', 'azimuth_180'),
             ('combined_90_35', 'elevation_35'), ('combined_180_35', 'elevation_35'),
             ('four_mixed', 'four_low'))


def load(data):
    folder = source.OUTPUT
    paths = [folder / name for name in ('features.npz', 'protocol.json', 'summary.json')]
    archive, protocol_path, summary_path = paths
    protocol, summary = read_json(protocol_path), read_json(summary_path)
    if (summary['archive_sha256'] != sha256(archive) or summary['protocol_sha256'] != sha256(protocol_path)
            or any(summary[k] != v for k, v in protocol.items()) or not protocol['training_only']
            or any(protocol[k] != 0 for k in ('development_evaluations', 'test_evaluations'))):
        raise ValueError('The signed synthetic render feature archive changed.')
    items, manifest, provenance = source.checked_items(data)
    if any(protocol[k] != v for k, v in provenance.items()):
        raise ValueError('The feature archive and reviewed render geometry differ.')
    if protocol['source_render_sha256'] != [digest for _, _, digest in items]:
        raise ValueError('The signed render sequence changed.')
    ids = np.array([i for i, _, _ in items])
    expected_angles = [(yaw, elevator) for elevator in ELEVATIONS for yaw in AZIMUTHS]
    with np.load(archive, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['object_ids'], ids)
        np.testing.assert_array_equal(stored['angles'], expected_angles)
        np.testing.assert_allclose(stored['scales'], manifest['linear_scales'], rtol=1e-7, atol=0)
        x = stored['features'].astype(np.float64)
    if protocol['source_identities'] != ids.tolist() or list(x.shape) != summary['shape'] or not np.isfinite(x).all():
        raise ValueError('Missing identities or invalid feature values in paired render archive.')

    labels = source.STUDY / 'generated-samples.csv'
    if sha256(labels) != manifest['label_ledger_sha256']:
        raise ValueError('The signed target ledger changed.')
    volumes = {}
    with labels.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            key = row['object_id'], int(row['scale_index']), int(row['view'])
            if key in volumes or row['original_split'] != 'train':
                raise ValueError('Unexpected target ledger entry.')
            volumes[key] = float(row['volume_ml'])
    y = np.array([[[volumes[data.objects[i]['object_id'], s, a] for a in range(x.shape[2])]
                   for s in range(x.shape[1])] for i in ids])
    np.testing.assert_array_equal(y, np.broadcast_to(y[..., :1], y.shape))
    np.testing.assert_allclose(y[..., 0], data.targets[ids, :1] * np.asarray(manifest['linear_scales']) ** 3,
                               rtol=1.e-7, atol=1.e-6)
    return ids, x, y[..., 0], {'original_dataset': data.fingerprint, 'source_archives': {p.name: sha256(p) for p in paths},
                               'target_ledger_sha256': sha256(labels), **provenance}


def frame_ids(arm):
    return np.array([[(start + azimuth) % 4 + 4 * elevation for azimuth, elevation in arm] for start in range(4)])


def ridge(x, y, query):
    columns = x.shape[-1]
    x = x.reshape(-1, columns)
    center, spread = x.mean(0), x.std(0).clip(.03)
    standardized = ((x - center) / spread).clip(-5, 5)
    y = np.log1p(y.ravel())
    y_center = y.mean()
    system = standardized.T @ standardized + RIDGE * len(x) * np.eye(columns)
    coefficients = np.linalg.solve(system, standardized.T @ (y - y_center))
    prediction = y_center + ((query - center) / spread).clip(-5, 5) @ coefficients
    return np.expm1(prediction).clip(0)


def evaluate(data, ids, x, y):
    holdouts = [np.flatnonzero(np.isin(ids, held)) for _, held in data.folds(7)]
    starts = np.arange(len(AZIMUTHS))
    predictions = {regression: {name: np.full((*y.shape, len(starts)), np.nan) for name in ARMS}
                   for regression in ('joint_ridge', 'shared_single_view_ridge')}
    arm_frames = {name: frame_ids(arm) for name, arm in ARMS.items()}
    combined = {}
    for name, frames in arm_frames.items():
        seen = x[..., frames, :]
        combined[name] = np.concatenate((seen.mean(-2), seen.std(-2)), axis=-1)
    for held in holdouts:
        fit = np.setdiff1d(np.arange(len(ids)), held)
        every_view = np.broadcast_to(y[fit, :, None], x[fit].shape[:-1])
        shared = ridge(x[fit], every_view, x[held])
        label = np.broadcast_to(y[fit, :, None], (*y[fit].shape, len(starts)))
        for name, current in combined.items():
            predictions['joint_ridge'][name][held] = ridge(current[fit], label, current[held])
            predictions['shared_single_view_ridge'][name][held] = shared[..., arm_frames[name]].mean(-1)
    assert all(np.isfinite(p).all() for arms in predictions.values() for p in arms.values())
    return holdouts, predictions


def report(arms, y, holdouts):
    errors = {name: np.abs(values - y[..., None]) for name, values in arms.items()}
    draws = np.random.default_rng(7).integers(0, len(y), (10000, len(y)))

    def compare(name, other):
        delta = errors[name] - errors[other]
        grouped = delta.mean((1, 2))
        return {'mae_difference_ml': float(grouped.mean()),
                'ci95_paired_specimen_bootstrap_ml': np.quantile(grouped[draws].mean(1), [.025, .975]).tolist(),
                'instances_improved': int((grouped < 0.).sum()),
                'fold_delta_mae_ml': [float(grouped[g].mean()) for g in holdouts]}

    return {'arms': {name: {'mae_ml': float(error.mean()), 'by_scale_mae_ml': error.mean((0, 2)).tolist(),
                            'mape_pct': float(100. * (error / y[..., None]).mean()),
                            'p90_abs_error_ml': float(np.quantile(error, .90)), 'vs_low_single': compare(name, 'low_single')}
                     for name, error in errors.items()},
            'contrasts': {f'{name}_minus_{other}': compare(name, other) for name, other in CONTRASTS}}


def main():
    data = Development.load(PREPARED)
    ids, x, y, provenance = load(data)
    holdouts, values = evaluate(data, ids, x, y)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {name: report(arms, y, holdouts) for name, arms in values.items()}
    ledger = OUTPUT / 'paired-predictions.csv'
    with ledger.open('w', encoding='utf-8', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('calibration', 'arm', 'object_id', 'scale_index', 'starting_azimuth', 'true_volume_ml',
                         'predicted_volume_ml'))
        for calibration, arms in values.items():
            for arm, prediction in arms.items():
                for i, s, a in np.ndindex(prediction.shape):
                    writer.writerow((calibration, arm, data.objects[ids[i]]['object_id'], s, AZIMUTHS[a], y[i, s],
                                     prediction[i, s, a]))
    atomic_json(OUTPUT / 'results.json', {**provenance, 'source_sha256': sha256(__file__), 'test_evaluations': 0,
                'fixed_development_evaluations': 0, 'specimens': len(ids), 'scale_levels': x.shape[1],
                'starting_azimuths': AZIMUTHS, 'elevations_deg': ELEVATIONS, 'arms_relative_azimuth_and_elevation': ARMS,
                'ridge_regularization': RIDGE, 'fold_sizes': [len(x) for x in holdouts],
                'paired_volume_prediction_sha256': sha256(ledger), 'results': results})
    for name, value in results.items():
        print(name, {arm: round(summary['mae_ml'], 3) for arm, summary in value['arms'].items()}, flush=True)


if __name__ == '__main__':
    main()
