"""Correct steep side-view bias using a pose inferred from the current RGB."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from . import metafood3d_v2_phase6_view_calibration as base
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = base.common.ROOT / 'metafood3d-v2-phase6-view-pose-v1'
NEIGHBORS = 16
POSE = np.arange(VIEWS)
POSE_GROUPS = np.rint(4 * (1 - np.cos(2 * np.pi * POSE / VIEWS)) / 2).astype(int)
REGIMES = ('tree-uniform', 'tree-local', 'tree-side', 'retrieval-uniform', 'retrieval-local', 'retrieval-side')


def measure_training_pose(data):
    for i in data.train:
        endings = [int(Path(frame).stem.rsplit('_', 1)[-1]) for frame in data.objects[i]['views']]
        if not np.array_equal(endings, np.arange(VIEWS) * 10):
            raise ValueError('Training views do not reproduce the canonical render sequence.')


def infer_pose(visual, shape, fit, query):
    visual = [base.common.unit(x) for x in visual]
    fit_prototypes = [x[fit].mean(1) for x in visual]
    visual_similarity = np.zeros((len(query) * VIEWS, len(fit)), np.float32)
    for vec, prototypes, weight in zip(visual, fit_prototypes, (.5, .25, .25), strict=True):
        center = prototypes.mean(0)
        view = vec[query].reshape(-1, vec.shape[-1])
        visual_similarity += weight * (base.common.unit(view - center) @ base.common.unit(prototypes - center).T)
    neighbors = np.argpartition(-visual_similarity, NEIGHBORS - 1, axis=1)[:, :NEIGHBORS]
    likeness = np.take_along_axis(visual_similarity, neighbors, axis=1)
    score = np.exp(12. * (likeness - likeness.max(1, keepdims=True)))
    score /= score.sum(-1, keepdims=True)

    def projection(x):
        # A deterministic appearance projection keeps pose fitting small.
        rng = np.random.default_rng(base.common.SEED)
        axes = rng.normal(0., 1. / np.sqrt(x.shape[-1]), (x.shape[-1], 64)).astype(np.float32)
        return x @ axes

    cues = np.concatenate((shape, projection(visual[0]), projection(visual[2])[..., :32]), axis=-1)
    model = ExtraTreesClassifier(n_estimators=112, max_depth=16, min_samples_leaf=3,
                                 max_features=.65, random_state=base.common.SEED, n_jobs=4)
    model.fit(cues[fit].reshape(-1, cues.shape[-1]), np.tile(POSE_GROUPS, len(fit)))
    tree = model.predict_proba(cues[query].reshape(-1, cues.shape[-1]))
    np.testing.assert_array_equal(model.classes_, np.arange(5))

    # Compare to all known angles of the closest training specimens.
    view_likeness = np.zeros((*neighbors.shape, VIEWS), np.float32)
    for vec, weight in zip(visual, (.55, .20, .25), strict=True):
        originals = vec[fit]
        flat = vec[query].reshape(-1, vec.shape[-1])
        for begin in range(0, len(flat), 128):
            take = slice(begin, begin + 128)
            nearest = originals[neighbors[take]]
            view_likeness[take] += weight * np.einsum('bd,bkvd->bkv', flat[take], nearest)
    standardized = base.normalized(shape, fit)
    flat = standardized[query].reshape(-1, standardized.shape[-1])
    originals = standardized[fit]
    for begin in range(0, len(flat), 128):
        take = slice(begin, begin + 128)
        difference = originals[neighbors[take]] - flat[take, None, None]
        view_likeness[take] -= (.035 * np.minimum(np.square(difference), 4).mean(-1)).astype(np.float32)
    proximity = np.exp(38. * (view_likeness - view_likeness.max(-1, keepdims=True)))
    proximity /= proximity.sum(-1, keepdims=True)
    retrieval = proximity @ np.eye(5)[POSE_GROUPS]
    return tree, retrieval, neighbors, score


def fit_shifts(data, bank, fit, held, target, diagnostic):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('The pose readout may not use held objects for fitting.')
    tree, retrieval_by_neighbor, neighbors, weights = infer_pose(*bank, fit, held)
    retrieval = (retrieval_by_neighbor * weights[..., None]).sum(1)
    ref = np.log1p(target[np.searchsorted(data.train, fit)])
    centered = ref - ref.mean(1, keepdims=True)
    pool = np.stack([centered[:, POSE_GROUPS == i].mean(1) for i in range(5)], axis=1)
    typical = pool.mean(0)
    local = .35 * np.einsum('bn,bnvd->bvd', weights, pool[neighbors]) + .65 * typical
    result = {}
    for key, posterior in (('tree', tree), ('retrieval', retrieval)):
        result[f'{key}-local'] = np.einsum('bv,bvd->bd', posterior, local)
        result[f'{key}-uniform'] = posterior @ typical
        result[f'{key}-side'] = (posterior[:, 2:3] - np.mean(POSE_GROUPS == 2)) * typical[2]
    evidence = {}
    if diagnostic:
        expected = np.tile(POSE_GROUPS, len(held))
        comparison = expected == 2
        for key, posterior in (('tree', tree), ('retrieval', retrieval)):
            guess = posterior.argmax(1)
            evidence[key] = {'pose_accuracy': float((guess == expected).mean()),
                             'side_recall': float((guess[comparison] == 2).mean()),
                             'mean_side_probability_true_side': float(posterior[comparison, 2].mean()),
                             'mean_side_probability_other': float(posterior[~comparison, 2].mean())}
        evidence['typical_log_pose_profile'] = typical.tolist()
    return {k: v.reshape(len(held), VIEWS, 2) for k, v in result.items()}, evidence


def run(stage, output):
    common, dense, incumbent = base.common, base.dense, base.incumbent
    data = Development.load(common.PREPARED)
    measure_training_pose(data)
    visual, outline, dino = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = visual, base.geometry_cues(outline, geometry)
    reference, slots, energy = incumbent.updated_reference(data)
    plan = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'view_calibration_source_sha256': sha256(base.__file__),
            'dino_sha256': dino, 'moge_sha256': stamp['features_sha256'], 'anchor_sha256': sha256(incumbent.ANCHOR),
            'outline_sha256': sha256(common.FOREGROUND), 'arms': list(REGIMES), 'strengths': list(base.STRENGTHS),
            'neighbors': NEIGHBORS, 'training_pose_labels': POSE_GROUPS.tolist(),
            'images_per_prediction': 1, 'query_uses_view_labels': False, 'test_evaluations': 0,
            'selection': 'greatest q90-q10 spread reduction (minimum 3%), non-increasing MAE and four wins on all and signed views',
            'training_proxy': 'Second-level grouped folds reuse first-level archived predictions whose training sets overlap.'}
    plan_path, lock_path, archive = (output / key for key in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if stage == 'train':
        output.mkdir(parents=True, exist_ok=True)
        if lock_path.exists():
            raise FileExistsError(lock_path)
        atomic_json(plan_path, plan)
        panel = {key: np.full_like(reference, np.nan) for key in REGIMES}
        diagnostics = []
        for number, (fit, held) in enumerate(data.folds(common.SEED), 1):
            predictions, evidence = fit_shifts(data, bank, fit, held, reference, diagnostic=True)
            rows = np.searchsorted(data.train, held)
            for key, value in predictions.items():
                panel[key][rows] = value
            diagnostics.append(evidence)
            print(f'Image-only pose calibration fold {number}/5: {evidence}', flush=True)
        if not all(np.isfinite(x).all() for x in panel.values()):
            raise ValueError('Missing training RGB pose calibrations.')
        choices, trials = base.choose(data, panel, reference, slots, energy)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train],
                            slots=slots, reference=reference, energy=energy, **panel)
        atomic_json(lock_path, {'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(archive),
                               'chosen': choices, 'diagnostics': diagnostics, 'results': trials,
                               'reference_mean_spread_ml_kcal': base.spread(reference).mean(0).tolist(),
                               'development_evaluations': 0, 'test_evaluations': 0})
        print(f'Locked pose calibrations: {choices}', flush=True)
        return

    lock = read_json(lock_path)
    if read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path) or lock['oof_sha256'] != sha256(archive):
        raise ValueError('The pose calibration plan changed after training.')
    rules = lock['chosen']
    if not any(rule['strength'] for rule in rules):
        print('No nonzero pose correction qualified.', flush=True)
        return
    predictions, _ = fit_shifts(data, bank, data.train, data.val, reference, diagnostic=False)
    baseline = open_ledger(incumbent.ANCHOR, data)
    candidate = baseline.copy()
    for j, rule in enumerate(rules):
        if rule['strength']:
            candidate[..., j] = base.corrected(baseline[..., j], predictions[rule['arm']][..., j], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    if ledger.exists():
        raise FileExistsError(ledger)
    save_predictions(ledger, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
    result = {'baseline': metrics(data, baseline, data.val), 'candidate': metrics(data, candidate, data.val),
              'paired_delta': paired(data, baseline, candidate),
              'baseline_mean_spread_ml_kcal': base.spread(baseline).mean(0).tolist(),
              'candidate_mean_spread_ml_kcal': base.spread(candidate).mean(0).tolist(),
              'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock_path),
              'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(output / 'results.json', result)
    print(f'Locked single-RGB pose calibration: {result}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.stage, args.output)
