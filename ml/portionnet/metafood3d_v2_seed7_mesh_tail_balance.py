"""Reweight only enlarged matched exemplars with genuinely large training parents."""

from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_mesh_virtual as mesh
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_paired_rgb_compare as matched
from . import metafood3d_v2_seed7_paired_rgb_features as encoder
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-mesh-tail-balance-v1'
ANCHOR = matched.OUTPUT / 'locked-rgb-geometry.csv'
STRENGTHS = (0., .0625, .125, .25, .5)
TAIL_FRACTION = .25
TAIL_WEIGHT = 1.75


def forecast(data, rgb, outline, geometry, ids, scales, movements, rgb_movements, fit, query, truth):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('A synthetic exemplar must be trained on its disjoint original parent.')
    fit_parent = np.isin(ids, fit)
    parents = ids[fit_parent]
    template = np.searchsorted(fit, parents).repeat(len(scales))
    repeated = np.r_[np.arange(len(fit)), template]
    rgb_fit, rgb_query = matched.moved_visual(rgb, rgb_movements, fit, query, fit_parent, template, 1.)
    sil_fit, sil_query = common.physical_kernel(outline, fit, query)
    q = np.quantile(geometry[fit].reshape(-1, geometry.shape[-1]), (.05, .5, .95), axis=0).astype(np.float32)
    spread = ((q[2] - q[0]) / 3.2897).clip(.025)

    def normalize(values):
        return ((values - q[1]) / spread).clip(-5., 5.)

    observed = np.median(normalize(geometry[fit]), axis=1)
    changed = np.median(geometry[fit], axis=1)[template] + movements[fit_parent].reshape(len(template), -1)
    changed[:, :2] = changed[:, :2].clip(0., 1.)
    changed[:, 2:4] = changed[:, 2:4].clip(.001)
    support = np.concatenate((observed, normalize(changed)))
    query_geo = normalize(geometry[query]).reshape(len(query) * VIEWS, -1)
    fit_gram = (rgb_fit + .4 * sil_fit[np.ix_(repeated, repeated)]) + common.GEO_WEIGHT * mesh.geometry_kernel(support, support)
    query_gram = (rgb_query + .4 * sil_query[:, repeated]) + common.GEO_WEIGHT * mesh.geometry_kernel(query_geo, support)
    target = np.log1p(np.concatenate((truth[fit], truth[fit][template] * np.tile(scales ** 3, len(parents))[:, None])))
    weights = np.r_[np.ones(len(fit)), np.full(len(template), mesh.VIRTUAL_WEIGHT)]

    parent_tail = np.zeros(len(parents), dtype=bool)
    for category in np.unique(data.classes[parents]):
        known = truth[fit[data.classes[fit] == category], 0]
        eligible = data.classes[parents] == category
        if len(known) >= 4:
            parent_tail[eligible] = truth[parents[eligible], 0] >= np.quantile(known, 1. - TAIL_FRACTION)
    positive = len(fit) + np.flatnonzero(np.tile(scales > 1., len(parents)))
    adjusted = weights.copy()
    relative = np.where(parent_tail, TAIL_WEIGHT, 1.)
    adjusted[positive] *= relative / relative.mean()
    if not np.isclose(weights[positive].sum(), adjusted[positive].sum(), rtol=0., atol=1.e-10):
        raise ValueError('The sum of virtual weights changed instead of being redistributed.')
    prediction = tuple(mesh.estimate(fit_gram, query_gram, target, profile).reshape(len(query), VIEWS, 2)
                       for profile in (weights, adjusted))
    return prediction, {'fit_ids': fit.tolist(), 'held_ids': query.tolist(), 'parents': parents.tolist(),
                        'reweighted_tail_parents': parents[parent_tail].tolist()}


def run():
    data = Development.load(common.PREPARED)
    rgb, outline, signature = common.rgb_inputs(data)
    geometry, geom_spec = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    ids, scales, changes, mesh_inputs = mesh.load(data, mesh.mesh.OUTPUT)
    rotations, visual = matched.load_movements(data, encoder.OUTPUT, ids, scales, mesh_inputs, signature)
    source = matched.OUTPUT / 'training-oof.npz'
    prior_lock = matched.OUTPUT / 'training-lock.json'
    base = read_json(matched.OUTPUT / 'results.json')
    if (base['training_lock_sha256'] != sha256(prior_lock)
            or read_json(prior_lock)['training_oof_sha256'] != sha256(source)
            or base['candidates'][ANCHOR.stem]['ledger_sha256'] != sha256(ANCHOR)
            or not read_json(matched.OUTPUT / 'verification.json')['winning_transfer_exact_replay']
            or np.count_nonzero(scales > 1.) != 1):
        raise ValueError('The matched paired RGB and geometry control changed.')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(Path(__file__)), 'reference_sha256': sha256(ANCHOR), 'control_oof_sha256': sha256(source),
            'positive_tail_quantile': 1. - TAIL_FRACTION, 'tail_multiplier_before_normalization': TAIL_WEIGHT,
            'only_volume_transferred': True, 'min_folds_improved_each_reference': 4, 'strengths': list(STRENGTHS),
            'geometry_sha256': geom_spec['features_sha256'], 'mesh_sha256': mesh_inputs['archive_sha256'],
            'paired_rgb_sha256': visual['summary']['sha256'], 'original_rgb_sha256': signature}
    atomic_json(OUTPUT / 'experiment-plan.json', plan)
    targets = np.zeros_like(data.targets, dtype=np.float64)
    targets[data.train] = data.targets[data.train]
    inputs = (data, rgb, outline, geometry, ids, scales, changes, rotations)
    control, adjusted = np.full((2, len(data.train), VIEWS, 2), np.nan)
    details = []
    for fit, held in data.folds(common.SEED):
        indices = np.searchsorted(data.train, held)
        (control[indices], adjusted[indices]), proof = forecast(*inputs, fit, held, targets)
        details.append(proof)
        print(f'Upper-tail exemplar weights fold {len(details)}/5.', flush=True)
    with np.load(source, allow_pickle=False) as saved:
        if not np.array_equal(saved['ids'], data.train) or not np.allclose(control, saved['rgb-full'], atol=1.e-8, rtol=0.):
            raise ValueError('Reweighting control differs from the original signed model.')
        strong = common.transfer(saved['strong_anchor'], saved['virtual-scale'], control,
                                 [row['strength'] for row in base['choices']])
    if not np.isfinite(adjusted).all():
        raise ValueError('Incomplete held-view estimates.')
    trials = []
    for strength in STRENGTHS:
        detail = []
        for ref in (control, strong):
            proposal = common.transfer(ref, control, adjusted, (strength, 0.))
            error = (np.abs(proposal[..., 0] - targets[data.train, 0, None]) - np.abs(ref[..., 0] - targets[data.train, 0, None])).mean(1)
            changes_by_fold = [float(error[np.searchsorted(data.train, row['held_ids'])].mean()) for row in details]
            detail.append({'delta_ml': float(error.mean()), 'fold_delta_ml': changes_by_fold,
                           'objective': float(error.mean() + .4 * np.std(changes_by_fold)),
                           'improved_folds': sum(x < 0. for x in changes_by_fold)})
        trials.append({'strength': strength, 'references': detail, 'objective': max(entry['objective'] for entry in detail),
                       'eligible': strength == 0. or all(entry['improved_folds'] >= 4 for entry in detail)})
    selected = min((row for row in trials if row['eligible']), key=lambda row: row['objective'])
    np.savez_compressed(OUTPUT / 'training-oof.npz', ids=data.train, control=control, adjusted=adjusted, strong=strong)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {**plan, 'training_oof_sha256': sha256(OUTPUT / 'training-oof.npz'), 'folds': details,
                       'trials': trials, 'selected': selected})
    (baseline, updated), full_fit = forecast(*inputs, data.train, data.val, targets)
    stored = open_ledger(matched.OUTPUT / 'rgb-full.csv', data)
    if not np.allclose(stored, baseline, atol=1.e-8, rtol=0.):
        raise ValueError('Reweighting control differs on unchanged development RGB identities.')
    anchor = open_ledger(ANCHOR, data)
    result = common.transfer(anchor, baseline, updated, (selected['strength'], 0.)) if selected['strength'] else anchor.copy()
    result[..., 1] = anchor[..., 1]
    path = OUTPUT / 'locked-tail-weight.csv'
    save_predictions(path, data, result, data.val)
    replay = open_ledger(path, data)
    if not np.allclose(replay, result, atol=1.e-8, rtol=0.) or not np.array_equal(replay[..., 1], anchor[..., 1]):
        raise ValueError('Development RGB identity replay or fixed energy changed.')
    score = metrics(data, replay, data.val)
    row = {'metrics': score, 'ledger_sha256': sha256(path), 'paired_vs_reference': paired(data, anchor, replay)}
    atomic_json(OUTPUT / 'results.json', {**{key: plan[key] for key in ('dataset', 'seed', 'images_per_prediction', 'test_evaluations')},
                       'training_lock_sha256': sha256(lock), 'replayed_rgb_rows': int(replay.shape[0] * replay.shape[1]),
                       'full_fit': full_fit, 'selected': selected, 'candidates': {path.stem: row}})
    print(f'Upper-tail exemplar weights: {score["selection_score"]:.6%}; strength {selected["strength"]}.', flush=True)


if __name__ == '__main__':
    run()
