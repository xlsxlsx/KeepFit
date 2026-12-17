"""Fit same-photo resize and occlusion adjustments over the signed Phase 6 reference."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_phase7_scale_pairs as parent
from . import metafood3d_v2_phase8_occlusion as cut
from . import metafood3d_v2_phase8_occlusion_aug as half
from . import metafood3d_v2_phase8_resize as resize
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase9-reference-v1')
STRENGTHS = (.0625, .125, .25, .5, 1.)
DIRECT = ('averaged-zoom', 'trained-resize', 'trained-occlusion', 'joint-average')
LEARNED = ('clean-residual', 'paired-residual')


def input_source(data, stage):
    anchor, slots, energy = tail.incumbent.updated_reference(data)
    reference_archive = parent.OUTPUT / 'training-oof.npz'
    signed = read_json(parent.OUTPUT / 'training-lock.json')
    if signed['oof_sha256'] != sha256(reference_archive) or signed['phase6_sha256'] != sha256(parent.PARENT):
        raise ValueError('The signed volume-only reference changed.')
    match = np.arange(len(slots))[:, None], slots
    reference = anchor[match].copy()
    with np.load(reference_archive, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['ids'], data.train)
        np.testing.assert_array_equal(stored['slots'], slots)
        reference[..., 0] = tail.apply(reference[..., 0], stored['phase6'][match], parent.PARENT_STRENGTH)
    reference[..., 1] = energy
    clean_train, clean_dev, frames, source = cut.full_banks(data)
    np.testing.assert_array_equal(frames, data.view_indices[data.train[:, None], slots])
    half_train, _, hproof = cut.read_transformed(data, 'training', frames, cut.FORMS[:2])
    zoom_train, _, zproof = resize.cache(data, resize.OUTPUT, 'train')
    proof = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'parent_sha256': sha256(parent.PARENT),
             'teacher_oof_sha256': sha256(reference_archive), 'training_half_sha256': hproof['archive_sha256'],
             'training_zoom_sha256': zproof['sha256'], **source, 'images_per_prediction': 1, 'test_evaluations': 0}
    train = (zoom_train, [clean_train, *half_train])
    if stage == 'train':
        return reference, train, None, proof
    zoom_dev, _, _ = resize.cache(data, resize.OUTPUT, 'dev')
    half_dev, _, _ = cut.read_transformed(data, 'development', data.view_indices[data.val], cut.FORMS)
    return reference, train, (zoom_dev, [clean_dev, *half_dev[:2]]), proof


def signals(known, query, truth):
    a, b = known
    x, y = query
    absolute = []
    for aug in (False, True):
        left, right = resize.visual_kernel(resize.training_views(a['full'], aug), x['full'])
        g, h = resize.outline_kernel(resize.training_views(a['outline'], aug), x['outline'])
        out, _ = resize.kernels.readout(left + .4 * g, right + .4 * h, np.log1p(truth))
        absolute.append(np.expm1(out.clip(0., 9.3)).reshape(*x['outline'].shape[:3], 2))
    cuts = half.fit_comparison(b, y, truth, [1.])
    return {'zoom-raw': absolute[0], 'zoom-fit': absolute[1], 'cut-raw': cuts['baseline'], 'cut-fit': cuts['1.0']}


def subset(bank, index):
    return ({k: x[:, index] for k, x in bank[0].items()}, [{k: x[index] for k, x in row.items()} for row in bank[1]])


def proposal_bank(panel):
    zoom, zoom_fit, half_raw, half_fit = (np.log1p(panel[name]) for name in ('zoom-raw', 'zoom-fit', 'cut-raw', 'cut-fit'))
    changes = (zoom[3:].mean(0) - zoom[0], zoom_fit[0] - zoom[0], half_fit[0] - half_raw[0])
    return dict(zip(DIRECT, (*changes, np.mean(changes, axis=0)), strict=True))


def regression_features(base, panel, outline, kind):
    zoom = np.log1p(panel['zoom-raw'])
    cut = np.log1p(panel['cut-raw'])
    amounts = np.log1p(base)
    ordinary = (amounts, amounts[..., 1:2] - amounts[..., :1], zoom[0], cut[0], outline)
    extra = (zoom[3] - zoom[0], zoom[4] - zoom[0], zoom[1] - zoom[0], np.abs(cut[1] - cut[2]),
             cut[1:].mean(0) - cut[0], *proposal_bank(panel).values())
    return np.concatenate(ordinary + extra if kind == 'paired-residual' else ordinary, axis=-1)


def fit_residual(base, x, query, truth):
    rows = x.reshape(-1, x.shape[-1]).astype(np.float64)
    median, spread = np.median(rows, axis=0), rows.std(0).clip(.04)
    features = ((rows - median) / spread).clip(-4., 4.)
    other = ((query - median) / spread).clip(-4., 4.)
    a = np.column_stack((np.ones(len(rows)), features))
    b = np.concatenate((np.ones((*other.shape[:-1], 1)), other), axis=-1)
    penalty = np.eye(a.shape[-1]) * .3
    penalty[0, 0] = .05
    out = []
    for j in (0, 1):
        normal = np.mean(base[..., j]).clip(1.)
        prior = base[..., j].ravel()
        target = (truth[:, j, None] - base[..., j]).ravel() / normal
        design = a * (1. + prior[:, None]) / normal
        coeff = np.zeros(a.shape[-1])
        for _ in range(8):
            weight = .18 / np.abs(target - design @ coeff).clip(.18)
            lhs = design.T * weight
            coeff = np.linalg.solve(lhs @ design / len(a) + penalty, lhs @ target / len(a))
        out.append((b @ coeff).clip(-.45, .45))
    return np.stack(out, axis=-1)


def adjust(base, shift, strength, arm):
    if arm in LEARNED:
        return (base + strength * (base + 1.) * shift).clip(0.)
    return tail.apply(base, shift.clip(-.45, .45), strength)


def select(anchor, truth, panels, folds):
    choices, exploratory, details = [], [], []
    for endpoint in (0, 1):
        options = []
        prior_abs = np.abs(anchor[..., endpoint] - truth[:, endpoint, None])
        for name, shifts in panels.items():
            for weight in STRENGTHS:
                adjusted = adjust(anchor[..., endpoint], shifts[..., endpoint], weight, name)
                diff = (np.abs(adjusted - truth[:, endpoint, None]) - prior_abs).mean(1)
                change = [float(diff[h].mean()) for h in folds]
                mean = float(diff.mean())
                wins = sum(x < 0. for x in change)
                options.append({'arm': name, 'strength': weight, 'mae_change': mean, 'fold_change': change,
                                'wins': wins, 'eligible': wins >= 4 and mean < 0.})
        eligible = [v for v in options if v['eligible']]
        choices.append(min(eligible, key=lambda v: v['mae_change']) if eligible else None)
        exploratory.append(min(options, key=lambda v: v['mae_change']))
        details.append(options)
    return choices, exploratory, details


def run(stage):
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    anchor, known, query, proof = input_source(data, stage)
    truth = data.targets[data.train].astype(np.float64)
    lock = OUTPUT / 'training-lock.json'
    archive = OUTPUT / 'training-oof.npz'
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        estimated = {}
        folds = []
        for fit, held in data.folds(7):
            i, j = (np.searchsorted(data.train, group) for group in (fit, held))
            folds.append((i, j))
            for name, a in signals(subset(known, i), subset(known, j), truth[i]).items():
                estimated.setdefault(name, np.full((len(a), *anchor.shape), np.nan))[:, j] = a
        if not all(np.isfinite(x).all() for x in estimated.values()):
            raise ValueError('Missing grouped out-of-fold branch predictions.')
        solutions = proposal_bank(estimated)
        for name in LEARNED:
            feature = regression_features(anchor, estimated, known[0]['outline'][0], name)
            values = np.full_like(anchor, np.nan)
            for i, j in folds:
                values[j] = fit_residual(anchor[i], feature[i], feature[j], truth[i])
            solutions[name] = values
        choices, fallback, grid = select(anchor, truth, solutions, [j for _, j in folds])
        OUTPUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archive, **estimated)
        atomic_json(lock, {**proof, 'selected': choices, 'best_exploratory': fallback, 'grid': grid,
                           'oof_sha256': sha256(archive), 'development_evaluations': 0,
                           'limitation': 'The stronger archived OOF reference approximates Phase 6; source fits overlap.'})
        print('Selected:', choices, 'Exploratory:', fallback, flush=True)
        return
    record = read_json(lock)
    if any(record[k] != v for k, v in proof.items()) or record['oof_sha256'] != sha256(archive):
        raise ValueError('Protocol differs from original locked fit.')
    with np.load(archive, allow_pickle=False) as npz:
        estimated = {k: npz[k] for k in npz.files}
    before = open_ledger(parent.PARENT, data)
    observed = signals(known, query, truth)
    corrections = proposal_bank(observed)
    for name in LEARNED:
        features = regression_features(anchor, estimated, known[0]['outline'][0], name)
        new = regression_features(before, observed, query[0]['outline'][0], name)
        corrections[name] = fit_residual(anchor, features, new, truth)
    arms = {'training-qualified': record['selected'], 'exploratory-best': record['best_exploratory']}
    for name in ('clean-residual', 'paired-residual'):
        arms[name] = [min((v for v in candidates if v['arm'] == name), key=lambda v: v['mae_change']) for candidates in record['grid']]
    results = {}
    for name, picks in arms.items():
        out = before.copy()
        for j, rule in enumerate(picks):
            if rule:
                arm = rule['arm']
                out[..., j] = adjust(before[..., j], corrections[arm][..., j], rule['strength'], arm)
        path = OUTPUT / f'{name}.csv'
        if path.exists():
            raise FileExistsError(path)
        save_predictions(path, data, out, data.val)
        np.testing.assert_array_equal(open_ledger(path, data), out)
        results[name] = {'score': metrics(data, out, data.val), 'paired': paired(data, before, out), 'choices': picks,
                         'ledger_sha256': sha256(path)}
    atomic_json(OUTPUT / 'results.json', {'baseline': metrics(data, before, data.val), 'results': results,
                                         'training_lock_sha256': sha256(lock), 'test_evaluations': 0})
    print({k: v['score']['selection_score'] for k, v in results.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
