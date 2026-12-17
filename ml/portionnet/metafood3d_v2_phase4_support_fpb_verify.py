"""Independently check the archived FPB training predictions and locked choices."""

import numpy as np

from . import metafood3d_v2_phase4_geo_mass_reference as current
from . import metafood3d_v2_phase4_support_fpb as study
from . import metafood3d_v2_phase4_support_fpb_expand as expanded
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


def verify(folder, data, strong, slots, latest_energy):
    plan_path, lock_path, forecast_path = (folder / n for n in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    plan, lock = read_json(plan_path), read_json(lock_path)
    if (plan['dataset'] != data.fingerprint or sha256(study.__file__) != plan['source_sha256']
            or sha256(plan_path) != lock['plan_sha256'] or sha256(forecast_path) != lock['archive_sha256']
            or plan['anchor_sha256'] != sha256(current.ANCHOR)):
        raise ValueError('FPB plan, experiment code, reference or OOF archive changed.')
    for recorded, (fit, held) in zip(lock['partitions'], data.folds(7), strict=True):
        np.testing.assert_array_equal(recorded['fit'], fit)
        np.testing.assert_array_equal(recorded['held'], held)
    labels = data.targets[data.train, None].astype(np.float64)
    scale = labels[:, 0].mean(0)
    positions = np.arange(len(data.train))[:, None], slots
    grouped = [np.searchsorted(data.train, x) for _, x in data.folds(7)]
    with np.load(forecast_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['ids'], data.train)
        np.testing.assert_array_equal(archive['frames'], data.view_indices[data.train])
        for arm, score in lock['metrics'].items():
            mae = np.mean(np.abs(archive[arm] - labels), axis=(0, 1))
            np.testing.assert_allclose(mae, [score['volume_mae_ml'], score['energy_mae_kcal']], rtol=0., atol=1.e-11)
            np.testing.assert_allclose(np.mean(mae / scale), score['selection_score'], rtol=0., atol=1.e-12)
        for endpoint, (row, trials) in enumerate(zip(lock['chosen'], lock['trials'], strict=True)):
            eligible = []
            control = archive['matched-original'][..., endpoint]
            for trial in trials:
                proposal = archive[trial['arm']][..., endpoint]
                strength = trial['strength']
                shift = np.clip(np.log1p(proposal) - np.log1p(control), -.5, .5) * strength
                refs = {'matched': (control, shift), 'strong': (strong[..., endpoint], shift)}
                if endpoint == 1:
                    refs['exact_energy'] = latest_energy, shift[positions]
                passes = []
                for key, (origin, change) in refs.items():
                    candidate = np.maximum(0., np.expm1(np.log1p(origin) + change)) if strength else origin
                    local = (np.abs(candidate - labels[..., endpoint]) - np.abs(origin - labels[..., endpoint])).mean(1)
                    grouped_scores = [float(local[x].mean()) for x in grouped]
                    count = sum(x < 0. for x in grouped_scores)
                    np.testing.assert_allclose(local.mean(), trial['checks'][key]['change'], rtol=0., atol=1.e-11)
                    np.testing.assert_allclose(grouped_scores, trial['checks'][key]['folds'], rtol=0., atol=1.e-11)
                    if count != trial['checks'][key]['wins']:
                        raise ValueError('Incorrect FPB fold-win evidence.')
                    passes.append(count >= 4 and local.mean() < 0.)
                valid = not strength or all(passes)
                if valid != trial['eligible']:
                    raise ValueError('FPB candidate eligibility differs from training evidence.')
                if valid:
                    eligible.append(trial)
            if row != min(eligible, key=lambda x: x['worst_change']):
                raise ValueError('FPB lock did not choose the training-only optimum.')
    file = folder / 'results.json'
    scored = read_json(file) if file.exists() else None
    if scored is not None and scored['test_evaluations']:
        raise ValueError('Unexpected test scoring in FPB experiment.')
    summary = {'source_plan_sha256': sha256(plan_path), 'training_lock_sha256': sha256(lock_path),
               'archive_sha256': sha256(forecast_path), 'incumbent_sha256': sha256(current.ANCHOR),
               'training_specimens': len(data.train), 'training_rgb_rows': data.view_indices[data.train].size,
               'folds_verified': len(grouped), 'external_class_gram_groups': plan['fpb_audit']['group_count'],
               'external_classes': plan['fpb_audit']['class_count'], 'external_at_least_187_g': plan['fpb_audit']['group_large_187_g'],
               'choices': lock['chosen'], 'tests_replayed': sum(map(len, lock['trials'])),
               'development_evaluations': int(scored is not None), 'test_evaluations': 0}
    atomic_json(folder / 'verification.json', summary)
    print(folder.name, summary['training_rgb_rows'], summary['external_class_gram_groups'], 'verified.', flush=True)


if __name__ == '__main__':
    data = Development.load(PREPARED)
    anchors = current.updated_reference(data)
    for root in (study.OUTPUT, expanded.OUTPUT):
        verify(root, data, *anchors)
