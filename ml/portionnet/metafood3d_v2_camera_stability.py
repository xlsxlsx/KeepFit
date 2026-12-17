"""Measure whether single-RGB zoom disagreement reliably improves portion predictions."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase8_resize as resize
from . import metafood3d_v2_phase8_resize_canonical as canonical
from . import metafood3d_v2_phase7_gate as groups
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_paper_scale_transfer import REFERENCE, base_oof
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-camera-stability-v1')
VOLUME_CUTOFFS = (-1., .50, .65, .80)
BLENDS = (.0625, .125, .25, .50, 1.)
TRANSFER_SOURCES = ('canonical', 'canonical-zoom-center', 'canonical-restoring', 'raw-zoom-center')
TRANSFER_GATES = ('all', 'raw-sensitive', 'canonical-stabler', 'stable-canonical', 'denoising-agreement')
STANDALONE_GATES = ('all', 'within-25pct', 'within-65pct', 'over-25pct', 'over-65pct')


def feature_bank(data, split):
    raw, scales, first = resize.cache(data, resize.OUTPUT, split)
    c, second = canonical.load(data, split)
    if c.shape != raw['full'].shape or first['checkpoint_sha256'] != second['checkpoint_sha256']:
        raise ValueError('Raw and canonical banks must address the same photographs and use the same encoder.')
    if np.any(scales <= 0.):
        raise ValueError('Every measured raster transform requires a positive scale.')
    return {'raw': raw, 'canonical': c}, {'raw': first['sha256'], 'canonical': second['sha256']}


def subset(bank, indices):
    return {'raw': {name: x[:, indices] for name, x in bank['raw'].items()},
            'canonical': bank['canonical'][:, indices]}


def forecast(fit, query, y):
    tests = query['raw']
    fitting = fit['raw']
    f, q = resize.visual_kernel(resize.training_views(fitting['full'], False), tests['full'])
    g, w = resize.outline_kernel(resize.training_views(fitting['outline'], False), tests['outline'])
    shape = tests['outline'].shape[:3]
    target = y[:, 0:1].astype(np.float64)

    def estimate(gram, cross):
        v, _ = resize.kernels.readout(gram, cross, np.log1p(target))
        return v.clip(0., 9.3).reshape(shape)

    h, t = resize.visual_kernel(resize.training_views(fit['canonical'], False), query['canonical'])
    return {'raw': estimate(f + .4 * g, q + .4 * w), 'canonical': estimate(h, t)}


def crossfit(data, known, original_volume):
    shape = known['canonical'].shape[:3]
    panel = {key: np.full(shape, np.nan) for key in ('raw', 'canonical')}
    within, tail = [np.zeros(len(data.train), dtype=bool) for _ in range(2)]
    thresholds = {q: np.zeros_like(original_volume) for q in VOLUME_CUTOFFS}
    folds = []
    for fit, held in data.folds(7):
        a, b = (np.searchsorted(data.train, x) for x in (fit, held))
        if np.intersect1d(fit, held).size:
            raise ValueError('Each food specimen and all its derivatives must stay in one fold.')
        for key, p in forecast(subset(known, a), subset(known, b), data.targets[fit]).items():
            panel[key][:, b] = p
        tail[b], within[b] = groups.split_masks(data, fit, held)
        for q in VOLUME_CUTOFFS:
            thresholds[q][b] = 0. if q < 0 else np.quantile(data.targets[fit, 0], q)
        folds.append(b)
        print(f'Completed signed train fold {len(folds)}/5.', flush=True)
    if not all(np.isfinite(p).all() for p in panel.values()):
        raise ValueError('The matched RGB transform scores are incomplete.')
    return panel, tail, within, thresholds, folds


def zoom_stats(panel):
    raw, canon = (panel[key] for key in ('raw', 'canonical'))
    raw_zoom = raw[3:] - raw[:1]
    canon_zoom = canon[3:] - canon[:1]
    raw_sensitivity, canon_sensitivity = [np.abs(x).mean(0) for x in (raw_zoom, canon_zoom)]
    raw_center = np.median(raw[[0, 3, 4]], axis=0)
    canonical_center = np.median(canon[[0, 3, 4]], axis=0)
    movements = {'canonical': canon[0] - raw[0], 'canonical-zoom-center': canonical_center - raw[0],
                 'canonical-restoring': canonical_center - canon[0], 'raw-zoom-center': raw_center - raw[0]}
    gates = {'all': np.ones_like(raw_sensitivity, dtype=bool), 'raw-sensitive': raw_sensitivity >= .12,
             'canonical-stabler': (raw_sensitivity - canon_sensitivity) >= .08,
             'stable-canonical': (canon_sensitivity <= .06) & (raw_sensitivity >= .12),
             'denoising-agreement': ((canonical_center - raw[0]) * (raw_center - raw[0]) > 0.)}
    return movements, gates


def phase6_move(anchor, panel, rule, threshold):
    movement, gates = zoom_stats(panel)
    advised = movement[rule['source']].clip(-.45, .45)
    if rule['direction'] == 'upward':
        advised = advised.clip(0.)
    delta = np.where(gates[rule['gate']] & (anchor >= threshold), advised, 0.)
    return np.where(delta == 0., anchor, np.expm1(np.log1p(anchor) + rule['weight'] * delta).clip(0.))


def qualifications(stats):
    return (stats['mae_change_ml'] < 0. and stats['upper_mae_change_ml'] <= 0.
            and stats['within_mae_change_ml'] <= 0. and stats['mape_change_pp'] <= 0.
            and stats['fold_wins'] >= 4)


def transfer_search(panel, baseline, y, tail, within, thresholds, folds):
    records = []
    for source, gate, q, direction, weight in product(TRANSFER_SOURCES, TRANSFER_GATES, VOLUME_CUTOFFS,
                                                       ('both', 'upward'), BLENDS):
        rule = {'source': source, 'gate': gate, 'train_volume_quantile': q, 'direction': direction, 'weight': weight}
        p = phase6_move(baseline, panel, rule, thresholds[q])
        stats = groups.trial_metrics(p, baseline, y, tail, within, folds)
        records.append({**rule, **stats, 'eligible': qualifications(stats)})
    ranked = sorted(records, key=lambda x: (x['mae_change_ml'], x['upper_mae_change_ml'], x['mape_change_pp']))
    return next((x for x in ranked if x['eligible']), None), ranked


def merge_panel(panel, gate, weight):
    raw, canon = panel['raw'], panel['canonical']
    difference = canon - raw
    if gate == 'all':
        accept = np.ones_like(raw, dtype=bool)
    else:
        which, q = gate.split('-')
        limit = np.log1p(float(q.removesuffix('pct')) / 100.)
        accept = (np.abs(difference) <= limit) if which == 'within' else (np.abs(difference) > limit)
    return np.expm1(raw + weight * np.where(accept, difference, 0.))


def robustness(pred, truth):
    error = np.abs(pred - truth[None])
    mae = error.mean((1, 2))
    return {'mae_mL': dict(zip(resize.VARIANTS, mae.tolist(), strict=True)),
            'original_mape_pct': float(100. * (error[0] / truth).mean()),
            'zoom_drift_ml': float(np.abs(pred[3:] - pred[:1]).mean()),
            'downsample_drift_ml': float(np.abs(pred[1:3] - pred[:1]).mean()),
            'worst_transformed_mae_ml': float(mae[1:].max())}


def standalone_search(panel, y, tail, within, folds):
    reference = np.expm1(panel['raw'])
    base = robustness(reference, y)
    records = []
    for gate, weight in product(STANDALONE_GATES, BLENDS):
        p = merge_panel(panel, gate, weight)
        stats = groups.trial_metrics(p[0], reference[0], y, tail, within, folds)
        score = robustness(p, y)
        eligible = (qualifications(stats) and score['zoom_drift_ml'] < base['zoom_drift_ml']
                    and score['worst_transformed_mae_ml'] <= base['worst_transformed_mae_ml'])
        records.append({'gate': gate, 'weight': weight, **stats, **score, 'eligible': eligible})
    ranked = sorted(records, key=lambda x: (x['zoom_drift_ml'], x['mae_change_ml']))
    return next((x for x in ranked if x['eligible']), None), ranked


def score_transfer(phase6, candidate, data):
    expected = data.targets[data.val, None, 0].astype(np.float64)
    tail, within = groups.split_masks(data, data.train, data.val)
    return {**groups.trial_metrics(candidate[..., 0], phase6[..., 0], expected, tail, within, [np.arange(len(tail))]),
            'score': metrics(data, candidate, data.val), 'paired_vs_phase6': paired(data, phase6, candidate),
            'changed_original_images': int((candidate[..., 0] != phase6[..., 0]).sum())}


def run(stage):
    data = Development.load(PREPARED)
    raw, receipts = feature_bank(data, 'train')
    baseline, slots = base_oof(data)
    np.testing.assert_array_equal(slots, resize.index(data, 'train')[1])
    truth = data.targets[data.train].astype(np.float64)
    stamp = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'phase6_sha256': sha256(REFERENCE),
             'resize_train_sha256': receipts, 'train_views': int(slots.size), 'test_evaluations': 0}
    lock = OUTPUT / 'training-lock.json'
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if stage == 'train':
        panel, tail, within, thresholds, folds = crossfit(data, raw, baseline)
        choice, candidates = transfer_search(panel, baseline, truth[:, :1], tail, within, thresholds, folds)
        standalone, controls = standalone_search(panel, truth[:, :1], tail, within, folds)
        archive = OUTPUT / 'training-oof.npz'
        np.savez_compressed(archive, training_ids=data.train, slots=slots, phase6_volume=baseline, **panel)
        atomic_json(lock, {**stamp, 'archive_sha256': sha256(archive), 'phase6_selected': choice,
                          'phase6_candidate_count': len(candidates), 'phase6_candidates': candidates,
                          'standalone_selected': standalone, 'standalone_controls': controls,
                          'standalone_raw': robustness(np.expm1(panel['raw']), truth[:, :1]),
                          'development_evaluations': 0})
        print(f'Phase6 transfer: {choice}; strongest loss-only {candidates[0]}; standalone: {standalone}.', flush=True)
        return
    frozen = read_json(lock)
    if any(frozen[k] != p for k, p in stamp.items()):
        raise ValueError('Fit settings or signed inputs changed before evaluation.')
    observed, certificate = feature_bank(data, 'dev')
    panel = forecast(raw, observed, truth)
    dev_truth = data.targets[data.val, 0:1].astype(np.float64)
    handoff = frozen['phase6_selected']
    phase6 = open_ledger(REFERENCE, data)
    active = phase6.copy()
    if handoff:
        q = handoff['train_volume_quantile']
        limit = 0. if q < 0. else float(np.quantile(truth[:, 0], q))
        active[..., 0] = phase6_move(phase6[..., 0], panel, handoff, limit)
    archive = OUTPUT / 'development-predictions.npz'
    np.savez_compressed(archive, development_ids=data.val, frames=data.view_indices[data.val], **panel)
    ledger = OUTPUT / 'phase6-locked-predictions.csv'
    save_predictions(ledger, data, active, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), active)
    np.testing.assert_array_equal(active[..., 1], phase6[..., 1])
    standalone = frozen['standalone_selected']
    control = frozen['standalone_controls'][0]
    stats = {'phase6': score_transfer(phase6, active, data),
             'phase6_reference': metrics(data, phase6, data.val),
             'standalone_raw': robustness(np.expm1(panel['raw']), dev_truth),
             'standalone_canonical': robustness(np.expm1(panel['canonical']), dev_truth),
             'standalone_best_training_zoom_drift': robustness(merge_panel(panel, control['gate'], control['weight']), dev_truth),
             'standalone_locked': (robustness(merge_panel(panel, standalone['gate'], standalone['weight']), dev_truth)
                                   if standalone else None)}
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'ledger_sha256': sha256(ledger),
                'archive_sha256': sha256(archive), 'dev_resize_sha256': certificate, 'stats': stats, 'test_evaluations': 0})
    print(stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
