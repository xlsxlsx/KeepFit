"""Independently replay resize ledgers, paired intervals, and the fixed-outline control."""

import csv

import numpy as np

from . import metafood3d_v2_phase8_resize as fit
from . import metafood3d_v2_phase8_resize_features as raw
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


def read_ledger(path, expected):
    rows = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['object_id'], row['rgb_member']
            if key in rows or key not in expected:
                raise ValueError(f'Unexpected source RGB {key}.')
            truth = [float(row['true_volume_ml']), float(row['true_energy_kcal'])]
            np.testing.assert_array_equal(truth, expected[key])
            value = np.asarray([float(row['volume_ml']), float(row['energy_kcal'])])
            if not np.isfinite(value).all() or (value < 0).any():
                raise ValueError(f'Invalid prediction at {key}.')
            rows[key] = value
    if rows.keys() != expected.keys():
        raise ValueError('Not every development RGB was scored.')
    return np.stack([rows[key] for key in expected])


def paired_signed(prediction):
    effects = prediction - prediction[:1]
    by_object = effects.mean(2)
    draws = np.random.default_rng(7).integers(by_object.shape[1], size=(10000, by_object.shape[1]))
    bounds = np.quantile(by_object[:, draws, :].mean(2), [.025, .975], axis=1).transpose(1, 2, 0)
    return {name: {'signed_change_ml_kcal': item.mean(0).tolist(), 'ci95_ml_kcal': ci.tolist()}
            for name, item, ci in zip(raw.VARIANTS, by_object, bounds, strict=True)}


def run():
    data = Development.load(PREPARED)
    output = raw.OUTPUT
    known, _, train_info = fit.cache(data, output, 'train')
    dev, zoom, dev_info = fit.cache(data, output, 'dev')
    signed = read_json(output / 'results.json')
    archive = output / 'development-predictions.npz'
    if signed['archive_sha256'] != sha256(archive):
        raise ValueError('Development result changed after evaluation.')
    expected = {(data.objects[i]['object_id'], name): data.targets[i].astype(float)
                for i in data.val for name in data.objects[i]['views']}
    with np.load(archive, allow_pickle=False) as a:
        np.testing.assert_array_equal(a['ids'], data.val)
        np.testing.assert_array_equal(a['frames'], data.view_indices[data.val])
        np.testing.assert_array_equal(a['effective_zoom'], zoom)
        for name, digest in signed['ledger_sha256'].items():
            path = output / name
            if digest != sha256(path):
                raise ValueError('CSV hash changed.')
            model, encoded = next((k, v) for k in fit.RECIPES for v in raw.VARIANTS if name == f'{k}-{v}.csv')
            np.testing.assert_array_equal(read_ledger(path, expected), a[model][raw.VARIANTS.index(encoded)].reshape(-1, 2))
        change = paired_signed(a[fit.BASE])
        exact_zoom = zoom[4] == 1.25
        exact_delta = (a[fit.BASE][4] - a[fit.BASE][0])[exact_zoom]
    target = data.targets[data.train].astype(float)
    y_dev = data.targets[data.val].astype(float)
    original_outline = {**dev, 'outline': np.broadcast_to(dev['outline'][:1], dev['outline'].shape)}
    control = fit.forecasts(known, original_outline, target)[fit.BASE]
    atomic_json(output / 'unchanged-outline-control.json', {'result': fit.comparison(control, y_dev, target.mean(0)),
                'source_sha256': sha256(__file__), 'training_features_sha256': train_info['sha256'],
                'development_features_sha256': dev_info['sha256'], 'uses_original_outline_on_transformed_image': True,
                'test_evaluations': 0})
    atomic_json(output / 'verification.json', {'archive_sha256': sha256(archive), 'source_sha256': sha256(__file__),
                'original_images': len(expected), 'verified_ledgers': len(signed['ledger_sha256']), 'test_evaluations': 0,
                'paired_signed_change': change, 'exact_zoom_125': {'images': int(exact_zoom.sum()),
                    'signed_change_ml_kcal': exact_delta.mean(0).tolist(), 'mean_abs_change_ml_kcal': np.abs(exact_delta).mean(0).tolist()}})
    print(f'Verified {len(signed["ledger_sha256"])} ledgers × {len(expected)} independent original RGB identities.', flush=True)


if __name__ == '__main__':
    run()
