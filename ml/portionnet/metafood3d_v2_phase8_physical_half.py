"""Compare the exact same half-image pixels under physical removal and digital hiding."""

import csv
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_seed7_additive_data as additive
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as krr
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-physical-half-v1')
ARMS = ('dinov2', 'dinov2-outline-moge3')
FIELDS = ('crop', 'full', 'parts')


def assets(data):
    directory = additive.OUTPUT
    manifest_path = directory / 'render-manifest.json'
    verification = read_json(directory / 'render-verification.json')
    manifest = read_json(manifest_path)
    render_path = directory / 'paired-renders.npz'
    feature_record = read_json(directory / 'feature-summary.json')
    feature_path = directory / 'paired-features.npz'
    if (manifest['dataset'] != data.fingerprint or manifest['sha256'] != sha256(render_path)
            or verification['renders_sha256'] != manifest['sha256']
            or not verification['all_same_angle_unions_exact'] or not verification['original_label_sums_verified']
            or feature_record['render_manifest_sha256'] != sha256(manifest_path)
            or feature_record['render_archive_sha256'] != manifest['sha256']
            or feature_record['archive_sha256'] != sha256(feature_path)
            or any(record['test_evaluations'] for record in (manifest, verification, feature_record))):
        raise ValueError('The original training-only render and features must match the published checksums.')
    with np.load(render_path, allow_pickle=False) as package:
        parent, angle, rgb = (package[k] for k in ('parents', 'angles', 'rgb'))
    if (not np.array_equal(parent, [x['parents'] for x in manifest['accepted']])
            or len(np.unique(parent)) != parent.size or not np.isin(parent, data.train).all()):
        raise ValueError('Both rendered objects in each pair must be distinct original training specimens.')
    truth = data.targets[parent, 0].astype(float)
    np.testing.assert_array_equal(truth, np.asarray([x['targets'] for x in manifest['accepted']])[..., 0])
    np.testing.assert_array_equal(truth.sum(1), np.asarray([x['sum_volume_energy'] for x in manifest['accepted']])[:, 0])
    with np.load(feature_path, allow_pickle=False) as package:
        np.testing.assert_array_equal(package['parents'], parent)
        np.testing.assert_array_equal(package['angles'], angle)
        features = {x: package[x] for x in (*FIELDS, 'outline', 'geometry')}
    np.testing.assert_array_equal(rgb[:, :2].max(1), rgb[:, 2])
    return parent, angle, truth, rgb, features, manifest, feature_record


def image_half(rgb):
    # A zero-padded left half preserves every retained pixel and the camera scale.
    union = rgb[:, 2]
    middle = union.shape[3] // 2
    left, right = union.copy(), union.copy()
    left[:, :, :, middle:] = 0
    right[:, :, :, :middle] = 0
    retained = np.where((left == rgb[:, 0]).all((2, 3, 4)), 0, 1)
    pairs = np.arange(len(rgb))[:, None]
    angles = np.arange(union.shape[1])[None]
    np.testing.assert_array_equal(left, rgb[pairs, retained, angles])
    np.testing.assert_array_equal(right, rgb[pairs, 1 - retained, angles])
    areas = (rgb[:, :2].max(-1) > 2).sum((3, 4)).astype(float)
    if np.any(areas <= 0):
        raise ValueError('Both measured constituents must be visibly present.')
    return retained, areas


def original_banks(data, stamps):
    rgb, outline, rgb_hash = krr.rgb_inputs(data)
    geometry, geometry_stamp = krr.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    if (stamps['dino']['original_embeddings_sha256'] != rgb_hash
            or stamps['moge_weight_sha256'] != geometry_stamp['weight_sha256']):
        raise ValueError('Physical half readout compares only matched feature models.')
    return {**dict(zip(FIELDS, rgb, strict=True)), 'outline': outline, 'geometry': geometry}, {
        'rgb_sha256': rgb_hash, 'outline_sha256': sha256(krr.FOREGROUND), 'geometry_sha256': geometry_stamp['features_sha256']}


def kernels(train, query, mode):
    if mode == 'visual':
        center = train.mean((0, 1))
        reference = krr.unit(train.mean(1) - center)
        incoming = krr.unit(query.reshape(-1, query.shape[-1]) - center)

        def inner(x, y):
            sim = x @ y.T
            return sim + np.exp(3. * (sim - 1.))
    else:
        q = np.quantile(train.reshape(-1, train.shape[-1]), (.05, .50, .95), axis=0).astype(np.float32)
        spread = ((q[2] - q[0]) / 3.2897).clip(.025)
        reference = np.median(((train - q[1]) / spread).clip(-5., 5.), axis=1)
        incoming = ((query.reshape(-1, train.shape[-1]) - q[1]) / spread).clip(-5., 5.)

        def inner(x, y):
            dot = x @ y.T / x.shape[-1]
            d2 = (np.square(x).mean(1, keepdims=True) + np.square(y).mean(1) - 2. * dot).clip(0.)
            return .25 * dot + np.exp(-.65 * d2)
    return inner(reference, reference), inner(incoming, reference)


def predict(data, parents, original, sensitivity):
    prediction = {key: np.full(sensitivity['outline'].shape[:3], np.nan) for key in ARMS}
    folds = np.array_split(np.random.default_rng(7).permutation(len(parents)), 5)
    metadata = []
    for fold in folds:
        excluded = parents[fold].ravel()
        fit = data.train[~np.isin(data.train, excluded)]
        g, q = (0., 0.)
        for name, weight in zip(FIELDS, (.5, .25, .25), strict=True):
            a, b = kernels(original[name][fit], sensitivity[name][fold], 'visual')
            g += weight * a
            q += weight * b
        target = np.log1p(data.targets[fit, 0].astype(float))
        estimate = krr.readout(g, q, target)[0]
        prediction[ARMS[0]][fold] = np.expm1(estimate.clip(0., 9.3)).reshape(prediction[ARMS[0]][fold].shape)
        for name, weight in (('outline', .4), ('geometry', .3)):
            a, b = kernels(original[name][fit], sensitivity[name][fold], 'geometry')
            g += weight * a
            q += weight * b
        estimate = krr.readout(g, q, target)[0]
        prediction[ARMS[1]][fold] = np.expm1(estimate.clip(0., 9.3)).reshape(prediction[ARMS[1]][fold].shape)
        metadata.append({'pair_indices': fold.tolist(), 'excluded_parent_ids': excluded.tolist(), 'fit_original_specimens': len(fit)})
    if not all(np.isfinite(x).all() and (x[:, 2] > 0.).all() for x in prediction.values()):
        raise ValueError('Every held pair must have a positive predicted total and defined components.')
    return prediction, metadata


def summarize_ratio(ratio, gold):
    diff = ratio - gold
    return {'mean_ratio': float(ratio.mean()), 'mean_bias_percentage_points': float(100. * diff.mean()),
            'mae_percentage_points': float(100. * np.abs(diff).mean()),
            'within_10_percentage_points': int(np.count_nonzero(np.abs(diff) <= .1)), 'scored_component_views': ratio.size}


def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    parents, angles, truth, rgb, features, manifest, feature_record = assets(data)
    retained, areas = image_half(rgb)
    original, stamps = original_banks(data, feature_record)
    outputs, folds = predict(data, parents, original, features)
    truth_ratio = truth / truth.sum(1, keepdims=True)
    gold = np.broadcast_to(truth_ratio[..., None], areas.shape)
    close = (np.abs(truth_ratio[:, 0] - .5) <= .05)
    result = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'original_inputs': stamps,
              'render_sha256': manifest['sha256'], 'render_feature_sha256': feature_record['archive_sha256'],
              'pairs': len(parents), 'angles_per_pair': len(angles), 'exact_50pct_pixel_masks_matching_one_physical_component': retained.size * 2,
              'exact_half_ratio_pairs': int((truth[:, 0] == truth[:, 1]).sum()), 'pairs_with_45_to_55pct_volume': int(close.sum()),
              'min_max_component_fraction': [float(gold.min()), float(gold.max())],
              'mean_same_input_label_gap_ml': float(truth.mean()), 'fit_pair_blocks': folds,
              'equal_weight_ambiguity_lower_bound_ml': float(truth.mean() / 2.),
              'development_evaluations': 0, 'test_evaluations': 0, 'images_per_prediction': 1}
    result['ratio_references'] = {
        'half_assumed': summarize_ratio(np.full_like(gold, .5), gold),
        'visible_pixel_fraction': summarize_ratio(areas / areas.sum(1, keepdims=True), gold),
        'visible_pixel_fraction_power_1p5': summarize_ratio(areas ** 1.5 / (areas ** 1.5).sum(1, keepdims=True), gold)}
    result['readouts'] = {}
    for name, estimate in outputs.items():
        share = estimate[:, :2] / estimate[:, 2:3]
        a_error = np.abs(estimate[:, :2] - truth[..., None])
        gold_total = truth.sum(1)[:, None]
        result['readouts'][name] = {'volume_ratio_physical_removal': summarize_ratio(share, gold),
                                    'volume_ratio_physical_near_half_subset': summarize_ratio(share[close], gold[close]),
                                    'volume_ratio_same_object_hidden': summarize_ratio(share, np.ones_like(share)),
                                    'single_component_mae_ml': float(a_error.mean()),
                                    'both_components_mae_ml': float(np.abs(estimate[:, 2] - gold_total).mean()),
                                    'same_object_hidden_mae_ml': float(np.abs(estimate[:, :2] - gold_total[:, None]).mean())}

    OUTPUT.mkdir(parents=True, exist_ok=True)
    ledger = OUTPUT / 'component-predictions.csv'
    with ledger.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('pair_index', 'category', 'yaw_deg', 'elevation_deg', 'component_index', 'side_of_50pct_mask',
                         'component_ml', 'full_scene_ml', 'foreground_pixel_share', *[f'{x}_{col}' for x in ARMS for col in ('component_ml', 'full_scene_ml')]))
        for i, record in enumerate(manifest['accepted']):
            for j, (yaw, elev) in enumerate(angles):
                for side, component in (('left', int(retained[i, j])), ('right', 1 - int(retained[i, j]))):
                    writer.writerow((i, record['category'], yaw, elev, component, side, truth[i, component], truth[i].sum(),
                                     areas[i, component, j] / areas[i, :, j].sum(),
                                     *[outputs[name][i, c, j] for name in ARMS for c in (component, 2)]))
    result['ledger_sha256'] = sha256(ledger)
    atomic_json(OUTPUT / 'results.json', result)
    print({key: (v['volume_ratio_physical_removal']['mae_percentage_points'], v['volume_ratio_same_object_hidden']['mae_percentage_points'])
           for key, v in result['readouts'].items()}, flush=True)


if __name__ == '__main__':
    run()
