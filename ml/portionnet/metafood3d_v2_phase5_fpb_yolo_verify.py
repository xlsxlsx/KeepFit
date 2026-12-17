"""Independently recalculate grouped FPB YOLO transfer decisions from signed ledgers."""

import numpy as np

from . import metafood3d_v2_phase5_fpb_yolo as study
from . import metafood3d_v2_phase5_fpb_yolo_features as source
from . import metafood3d_v2_phase5_unidepth_reference as current
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


def run():
    data = Development.load(PREPARED)
    strong, slots, energy = current.updated_reference(data)
    fit_rows, features = study.signed_head(data, 'train', data.train, slots)
    root = source.OUTPUT
    rule_path, plan_path, pack = [root / name for name in ('training-lock.json', 'plan.json', 'training-oof.npz')]
    rules, plan = read_json(rule_path), read_json(plan_path)
    if (rules['plan_sha256'] != sha256(plan_path) or rules['oof_sha256'] != sha256(pack)
            or plan['external_head_sha256'] != features['archive_sha256'] or plan['source_sha256'] != sha256(study.__file__)
            or plan['anchor_sha256'] != sha256(current.ANCHOR) or sha256(source.WEIGHTS) != source.WEIGHTS_SHA):
        raise ValueError('Training lock or official source digest is incorrect.')
    grouped = []
    for spec, (fit, held) in zip(rules['partitions'], data.folds(7), strict=True):
        np.testing.assert_array_equal(fit, spec['fit'])
        np.testing.assert_array_equal(held, spec['held'])
        grouped.append(np.searchsorted(data.train, held))
    np.testing.assert_array_equal(np.sort(np.concatenate(grouped)), np.arange(len(data.train)))
    truth = data.targets[data.train, None].astype(np.float64)
    scale = truth[:, 0].mean(0)
    anchor = strong[np.arange(len(slots))[:, None], slots].copy()
    anchor[..., 1] = energy
    with np.load(pack, allow_pickle=False) as record:
        np.testing.assert_array_equal(record['ids'], data.train)
        np.testing.assert_array_equal(record['slots'], slots)
        np.testing.assert_array_equal(record['frames'], data.view_indices[data.train[:, None], slots])
        for name in study.ARMS:
            mae = np.abs(record[name] - truth).mean((0, 1))
            expected = rules['metrics'][name]
            np.testing.assert_allclose(mae, [expected['volume_ml'], expected['energy_kcal']], rtol=0., atol=1.e-11)
            np.testing.assert_allclose(np.mean(mae / scale), expected['composite'], rtol=0., atol=1.e-12)
        for endpoint, (candidates, chosen) in enumerate(zip(rules['table'], rules['choices'], strict=True)):
            qualified = []
            for candidate in candidates:
                x = record[candidate['control']][..., endpoint]
                y = record[candidate['candidate']][..., endpoint]
                w = candidate['strength']
                shift = np.clip(np.log1p(y) - np.log1p(x), -.5, .5) * w
                validity = []
                for base, proof in zip((x, anchor[..., endpoint]), candidate['scores'], strict=True):
                    predicted = np.expm1(np.log1p(base) + shift).clip(0.) if w else base
                    movement = (np.abs(predicted - truth[..., endpoint]) - np.abs(base - truth[..., endpoint])).mean(1)
                    values = [float(movement[g].mean()) for g in grouped]
                    count = sum(value < 0. for value in values)
                    np.testing.assert_allclose(proof['mae_delta'], movement.mean(), rtol=0., atol=1.e-11)
                    np.testing.assert_allclose(proof['folds'], values, rtol=0., atol=1.e-11)
                    if proof['wins'] != count:
                        raise ValueError('Incorrect improvement count in YOLO trial.')
                    validity.append(count >= 4 and movement.mean() < 0.)
                eligible = not w or all(validity)
                if eligible != candidate['eligible']:
                    raise ValueError('YOLO training gate eligibility changed.')
                if eligible:
                    qualified.append(candidate)
            if chosen != min(qualified, key=lambda r: r['worst']):
                raise ValueError('YOLO frozen recipe differs from independent gate.')
    summary = {'original_training_images': fit_rows.shape[0] * fit_rows.shape[1], 'original_specimens': len(data.train),
               'verified_folds': len(grouped), 'recomputed_candidate_trials': sum(map(len, rules['table'])),
               'per_prediction_images': 1, 'input_resolution': features['size'], 'weights_sha256': source.WEIGHTS_SHA,
               'source_commit': source.COMMIT, 'training_lock_sha256': sha256(rule_path), 'oof_sha256': sha256(pack),
               'nonzero_choices': sum(x['strength'] > 0 for x in rules['choices']),
               'development_features': int((root / 'development-head.npz').exists()), 'test_evaluations': 0}
    atomic_json(root / 'verification.json', summary)
    print('Verified official FPB grouped CPU transfer:', summary, flush=True)


if __name__ == '__main__':
    run()
