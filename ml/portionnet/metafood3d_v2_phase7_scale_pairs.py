"""Learn depth-to-volume changes from same-angle scales and test upward-only volume edits."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_moge3_mesh_pairs as renders
from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_seed7_mesh_virtual as old_mesh
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


ROOT = Path('research/portionnet')
OUTPUT = ROOT / 'metafood3d-v2-phase7-scale-pairs-v1'
PARENT = ROOT / 'metafood3d-v2-phase6-tail-portion-gate-v1' / 'volume-only-predictions.csv'
PARENT_STRENGTH = .125
MODELS = ('render-pair', 'render-pair-shape', 'render-and-real-pairs')
STRENGTHS = (.0625, .125, .25, .5, .75, 1.)


def descriptors(area, geo):
    size = np.stack((1.5 * area, 1.5 * geo[..., 19], geo[..., 18], geo[..., 20], 1.5 * geo[..., 21],
                     3. * geo[..., 15], 3. * geo[..., 16], 3. * geo[..., 17]), axis=-1)
    shape = np.stack((geo[..., 17] - geo[..., 15], geo[..., 16] - geo[..., 15],
                      geo[..., 20] - 1.5 * geo[..., 19]), axis=-1)
    return size, shape


def synthetic(data):
    ids, _, _, stamp = old_mesh.load(data, renders.OUTPUT)
    files, _, _ = renders.checked_items(data)
    np.testing.assert_array_equal(ids, [i for i, _, _ in files])
    with np.load(renders.OUTPUT / 'features.npz', allow_pickle=False) as cache:
        geo, scales = cache['features'], cache['scales'].astype(np.float64)
    area = []
    for _, path, _ in files:
        with np.load(path, allow_pickle=False) as cache:
            rgb = cache['rgb']
        area.append(np.log((rgb.max(-1) > 2).mean((-1, -2)).clip(1.e-8)))
    return ids, scales, descriptors(np.asarray(area, dtype=np.float32), geo), stamp['archive_sha256']


def fit_scale(fit, synthetic_bank, real, labels, classes):
    ids, scales, (size, shape) = synthetic_bank
    available = np.isin(ids, fit)
    unit = int(np.flatnonzero(scales == 1.)[0])
    nonunit = scales != 1.
    difference = (size[available][:, nonunit] - size[available][:, unit, None]).reshape(-1, size.shape[-1])
    conditions = np.broadcast_to(shape[available][:, unit, None], (*size[available][:, nonunit].shape[:-1], shape.shape[-1])).reshape(-1, shape.shape[-1])
    target = np.broadcast_to((3. * np.log(scales[nonunit]))[None, :, None], size[available][:, nonunit].shape[:-1]).ravel()
    center, spread = np.median(conditions, axis=0), conditions.std(0).clip(.10)
    z = ((conditions - center) / spread).clip(-3., 3.)
    x = difference.clip(-2., 2.)
    prior = np.r_[.5, .5, np.zeros(x.shape[1] - 2)]

    def estimate(variables, response, initial, penalty):
        normal = variables.T @ variables / len(variables) + penalty * np.eye(variables.shape[-1])
        return initial + np.linalg.solve(normal, variables.T @ (response - variables @ initial) / len(variables))

    baseline = estimate(x, target, prior, .15)
    interactions = (x[..., None] * z[:, None, :]).reshape(len(x), -1)
    conditioned = estimate(np.column_stack((x, interactions)), target,
                           np.r_[baseline, np.zeros(interactions.shape[-1])], .25)
    real_x, real_y = [], []
    measured = np.median(real, axis=1)
    for cls in np.unique(classes):
        group = np.flatnonzero(classes == cls)
        i, j = np.triu_indices(len(group), k=1)
        real_x.append(measured[group[i]] - measured[group[j]])
        real_y.append(labels[group[i]] - labels[group[j]])
    real_x = np.concatenate(real_x).clip(-2., 2.)
    real_y = np.concatenate(real_y).clip(-2., 2.)
    mixture = estimate(real_x, real_y, baseline, .4)
    return baseline, conditioned, mixture, center, spread


def positive_delta(plain, estimate, baseline):
    return np.minimum((estimate - baseline).clip(0., .6), (estimate - plain).clip(0., .6))


def forecast(data, fit, query, known, held, query_shape, base, synthetic_bank):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, query).size:
        raise ValueError('A held object or its paired render cannot donate volume information.')
    true_log = np.log1p(data.targets[fit, 0].astype(np.float64))
    fixed, conditional, real, center, spread = fit_scale(fit, synthetic_bank, known[-1], true_log, data.classes[fit])
    for pose_weight, score, difference in tail.matched_pairs(known, held):
        if pose_weight == .25:
            break
    weight = np.exp(18. * (score - score.max(-1, keepdims=True)))
    weight /= weight.sum(-1, keepdims=True)
    raw = np.broadcast_to(true_log, weight.shape)
    plain = tail.weighted_quantile(raw, weight, .5)
    base_log = np.log1p(base.ravel())
    shape = ((query_shape.reshape(-1, len(center)) - center) / spread).clip(-3., 3.)
    size = difference.clip(-2., 2.)
    # The control reconstructs Phase 6 using the original two scale cues.
    original = size[..., :2].mean(-1, dtype=np.float64)
    varied = conditional[:size.shape[-1]] + shape @ conditional[size.shape[-1]:].reshape(size.shape[-1], -1).T
    proposed = (original, size @ fixed, np.einsum('qnf,qf->qn', size, varied), size @ real)
    shifts = {}
    for name, q in zip(('phase6', *MODELS), proposed, strict=True):
        scaled = tail.weighted_quantile(raw + q, weight, .5)
        if name == 'phase6':
            agrees = tail.weighted_quantile(raw + size[..., :2].min(-1).clip(0.), weight, .5)
            shift = np.minimum((agrees - base_log).clip(0., .6), (scaled - plain).clip(0., .6))
        else:
            # Require the familiar two cues to agree on the direction before using calibrated size.
            votes = tail.weighted_quantile(raw + size[..., :2].min(-1).clip(0.), weight, .5)
            shift = positive_delta(plain, scaled, base_log) * (votes > plain)
        shifts[name] = shift.reshape(base.shape)
    return shifts


def choose(data, base, shifts, slots, global_tail):
    targets = data.targets[data.train, 0, None].astype(np.float64)
    where = (np.arange(len(slots))[:, None], slots)
    parent = tail.apply(base, shifts['phase6'], PARENT_STRENGTH)
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    trials = []
    for name in MODELS:
        for gate in ('all', 'above-train-median', 'above-train-q75'):
            for strength in STRENGTHS:
                levels = global_tail[gate]
                proposal = tail.apply(base, shifts[name], strength)
                adjust = np.where(base >= levels, proposal, parent)
                delta = np.abs(adjust - targets) - np.abs(parent - targets)
                changes = [float(delta[x].mean()) for x in folds]
                aligned = [float(delta[where][x].mean()) for x in folds]
                outside = global_tail['outside']
                tail_change = float(delta[outside].mean())
                overall = float(delta.mean())
                eligible = (overall < 0 and tail_change < 0 and sum(x < 0. for x in changes) >= 4
                            and sum(x < 0. for x in aligned) >= 4)
                trials.append({'arm': name, 'gate': gate, 'strength': strength, 'all_change_ml': overall,
                               'tail_change_ml': tail_change, 'aligned_change_ml': float(delta[where].mean()),
                               'folds': changes, 'aligned_folds': aligned, 'eligible': eligible})
    best = min((x for x in trials if x['eligible']), key=lambda x: x['all_change_ml'], default=None)
    fallback = min(trials, key=lambda x: x['all_change_ml'])
    return best, fallback, trials


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(tail.features.common.PREPARED)
    rgb, outline, dino = tail.features.common.rgb_inputs(data)
    from . import metafood3d_v2_seed7_moge3_dense_compare as dense
    geometry, geo = tail.features.common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    images = rgb, outline, geometry
    sizes, shapes = descriptors(outline[..., 0], geometry)
    sizes[..., :2] = 1.5 * np.stack((outline[..., 0], geometry[..., 19]), -1)
    ids, scales, pairs, synth = synthetic(data)
    synthesis = ids, scales, pairs
    anchor, slots, _ = tail.incumbent.updated_reference(data)
    all_slots = np.broadcast_to(np.arange(VIEWS), (len(data.objects), VIEWS))

    def gather(objects, selection):
        profile = tail.gather(images, objects, selection, np.zeros((*selection.shape, 3), dtype=np.float32))
        return (*profile[:2], sizes[objects[:, None], selection])

    support = gather(data.train, slots)
    signature = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'phase6_sha256': sha256(PARENT),
                 'phase5_sha256': sha256(tail.incumbent.ANCHOR), 'visual_sha256': dino,
                 'outline_sha256': sha256(tail.features.common.FOREGROUND), 'geometry_sha256': geo['features_sha256'],
                 'synthetic_sha256': synth, 'synthetic_parents': len(ids), 'test_evaluations': 0, 'query_images': 1}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        oof = {name: np.full(anchor.shape[:2], np.nan) for name in ('phase6', *MODELS)}
        gates = {name: np.zeros((len(data.train), 1)) for name in ('all', 'above-train-median', 'above-train-q75')}
        gates['outside'] = np.zeros(len(data.train), dtype=bool)
        for n, (known, query) in enumerate(data.folds(7), 1):
            k, q = (np.searchsorted(data.train, group) for group in (known, query))
            panel = forecast(data, known, query, tuple(x[k] for x in support), gather(query, all_slots[query]),
                             shapes[query], anchor[q, :, 0], synthesis)
            for name, adjustment in panel.items():
                oof[name][q] = adjustment
            gates['above-train-median'][q] = np.quantile(data.targets[known, 0], .5)
            gates['above-train-q75'][q] = np.quantile(data.targets[known, 0], .75)
            gates['outside'][q] = tail.tail_masks(data, known, query)['above_class_training_max'][:, 0]
            print(f'Paired scale fold {n}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Some original training views lack a paired scale result.')
        selected, fallback, trials = choose(data, anchor[..., 0], oof, slots, gates)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        archive = OUTPUT / 'training-oof.npz'
        np.savez_compressed(archive, ids=data.train, slots=slots, **oof)
        atomic_json(lock_path, {**signature, 'selected': selected, 'exploratory': fallback, 'trials': trials,
                                'oof_sha256': sha256(archive), 'development_evaluations': 0})
        print('Paired scale lock:', selected, 'exploratory', fallback, flush=True)
        return

    lock = read_json(lock_path)
    if any(lock[k] != v for k, v in signature.items()) or lock['oof_sha256'] != sha256(OUTPUT / 'training-oof.npz'):
        raise ValueError('The paired scale training lock changed.')
    parent = open_ledger(PARENT, data)
    base = open_ledger(tail.incumbent.ANCHOR, data)
    proposal = forecast(data, data.train, data.val, support, gather(data.val, all_slots[data.val]),
                        shapes[data.val], base[..., 0], synthesis)
    reconstructed = tail.apply(base[..., 0], proposal['phase6'], PARENT_STRENGTH)
    np.testing.assert_allclose(reconstructed, parent[..., 0], rtol=1.e-7, atol=1.e-8)
    choice = lock['selected'] or lock['exploratory']
    gate = {'all': 0., 'above-train-median': np.quantile(data.targets[data.train, 0], .5),
            'above-train-q75': np.quantile(data.targets[data.train, 0], .75)}[choice['gate']]
    forecast_ml = tail.apply(base[..., 0], proposal[choice['arm']], choice['strength'])
    candidate = parent.copy()
    candidate[..., 0] = np.where(base[..., 0] >= gate, forecast_ml, parent[..., 0])
    np.testing.assert_array_equal(candidate[..., 1], base[..., 1])
    ledger = OUTPUT / 'locked-predictions.csv'
    if ledger.exists():
        raise FileExistsError(ledger)
    save_predictions(ledger, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
    result = {'baseline': metrics(data, parent, data.val), 'candidate': metrics(data, candidate, data.val),
              'paired': paired(data, parent, candidate), 'strata': tail.stress_score(data, parent, candidate),
              'choice': choice, 'exploratory': lock['selected'] is None, 'test_evaluations': 0, 'development_evaluations': 1,
              'ledger_sha256': sha256(ledger), 'lock_sha256': sha256(lock_path),
              'phase6_max_replay_error_ml': float(np.max(np.abs(reconstructed - parent[..., 0])))}
    atomic_json(OUTPUT / 'results.json', result)
    print(result['candidate'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
