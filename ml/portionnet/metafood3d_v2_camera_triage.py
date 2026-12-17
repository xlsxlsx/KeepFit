"""Rank which single-photo predictions most need optional metric-scale information."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_camera_stability as zoom
from . import metafood3d_v2_phase7_depth_consensus as sources
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger
from .metafood3d_v2_paper_scale_transfer import REFERENCE
from .metafood3d_v2_seed7_moge3_dense_compare import DENSE, WEIGHT_SHA256
from .metafood3d_v2_seed7_moge_capacity import checked_moge
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics


OUTPUT = Path('research/portionnet/portionnet-camera-triage-v1')
BUDGETS = (.10, .20, .30)
DESIGNS = {'volume-fit': ('volume',), 'volume+zoom': ('volume', 'zoom'),
           'volume+depth': ('volume', 'depth'), 'volume+zoom+depth': ('volume', 'zoom', 'depth')}


def stable_inputs(data, split):
    trained = split == 'train'
    recipe_path = zoom.OUTPUT / 'training-lock.json'
    lock = read_json(recipe_path)
    if lock['dataset'] != data.fingerprint or lock['phase6_sha256'] != sha256(REFERENCE):
        raise ValueError('The zoom audit and this experiment require the same Phase 6 data.')
    archive = zoom.OUTPUT / ('training-oof.npz' if trained else 'development-predictions.npz')
    expected = lock['archive_sha256'] if trained else read_json(zoom.OUTPUT / 'results.json')['archive_sha256']
    if sha256(archive) != expected:
        raise ValueError('The signed resize predictions changed.')
    ids = data.train if trained else data.val
    with np.load(archive, allow_pickle=False) as packet:
        np.testing.assert_array_equal(packet['training_ids' if trained else 'development_ids'], ids)
        raw, canonical = (packet[k] for k in ('raw', 'canonical'))
        if trained:
            slots = packet['slots']
            volume = packet['phase6_volume']
        else:
            slots = np.broadcast_to(np.arange(VIEWS), (len(ids), VIEWS))
            np.testing.assert_array_equal(packet['frames'], data.view_indices[ids])
            volume = open_ledger(REFERENCE, data)[..., 0]
    dpro, cert = sources.uni.depthpro.read_features(data, split, ids, slots)
    uni_path = (sources.uni.OUTPUT / 'unidepth-train.npz' if trained else sources.OUTPUT / 'unidepth-dev.npz')
    info = (read_json(sources.uni.OUTPUT / 'training-lock.json') if trained
            else read_json(sources.OUTPUT / 'unidepth-dev.json'))
    if info['feature_sha256'] != sha256(uni_path):
        raise ValueError('The UniDepth receipts changed.')
    uni = sources.load_uni(uni_path, data.view_indices[ids[:, None], slots])
    moge, geo = checked_moge(DENSE, data, WEIGHT_SHA256)
    cues, valid = sources.metric_cues((None, moge[ids[:, None], slots], dpro, uni))
    cert = {'zoom_archive_sha256': expected, 'depthpro_archive_sha256': cert['archive_sha256'],
            'unidepth_archive_sha256': info['feature_sha256'], 'moge_archive_sha256': geo['features_sha256']}
    return {'volume': volume, 'raw': raw, 'canonical': canonical, 'cues': np.concatenate(cues, axis=-1),
            'valid': np.concatenate((valid, valid), axis=-1)}, cert


def slicer(x, idx):
    return {key: p[:, idx] if key in ('raw', 'canonical') else p[idx] for key, p in x.items()}


def blocks(bank, fit_bank):
    volume = np.log1p(bank['volume'])
    raw, canon = bank['raw'], bank['canonical']
    gap = np.abs(raw[0] - canon[0])
    raw_sens, canon_sens = [np.abs(feature[3:] - feature[:1]).mean(0) for feature in (raw, canon)]
    zoom_features = np.stack((gap, raw[0] - volume, canon[0] - volume, raw_sens, canon_sens, raw_sens - canon_sens,
                              np.abs(raw[1:3] - raw[:1]).mean(0), np.abs(canon[1:3] - canon[:1]).mean(0)), -1)
    scale = np.nanmedian(np.where(fit_bank['valid'], fit_bank['cues'], np.nan), axis=(0, 1))
    aligned = np.where(bank['valid'], bank['cues'] - scale, 0.)
    relative = np.concatenate((np.ptp(aligned[..., :3], axis=-1, keepdims=True),
                               np.ptp(aligned[..., 3:], axis=-1, keepdims=True)), axis=-1)
    depth_features = np.concatenate((aligned, relative, bank['valid'][..., :3].mean(-1, keepdims=True)), -1)
    return {'volume': np.stack((volume, volume ** 2), -1), 'zoom': zoom_features, 'depth': depth_features}


def fit_risk(fit, query, labels):
    forecast = {'phase6-volume': query['volume'],
                'rgb-zoom-disagreement': query['volume'] * np.abs(query['raw'][0] - query['canonical'][0]),
                'rgb-zoom-drift': query['volume'] * np.abs(query['raw'][3:] - query['raw'][:1]).mean(0)}
    target = np.sqrt(np.abs(fit['volume'] - labels[:, None])).ravel()
    fitting, held = blocks(fit, fit), blocks(query, fit)
    for arm, parts in DESIGNS.items():
        x, y = [np.concatenate([design[k] for k in parts], -1) for design in (fitting, held)]
        flat_x = x.reshape(-1, x.shape[-1])
        limits = np.quantile(flat_x, (.05, .5, .95), axis=0)
        spread = ((limits[2] - limits[0]) / 3.2897).clip(.025)
        x, y = [((a - limits[1]) / spread).clip(-5., 5.) for a in (flat_x, y)]
        center = x.mean(0)
        x -= center
        inner = (x.T @ x) / len(x) + .08 * np.eye(x.shape[-1])
        coeff = np.linalg.solve(inner, (x.T @ (target - target.mean())) / len(x))
        forecast[arm] = (y - center) @ coeff + target.mean()
    return forecast


def top(score, budget):
    n = int(round(score.size * budget))
    mask = np.zeros(score.size, dtype=bool)
    if n:
        mask[np.argsort(-score.ravel(), kind='stable')[:n]] = True
    return mask.reshape(score.shape)


def describe(selected, errors, upper, truth):
    abs_error = np.abs(errors)
    checked = (~selected)
    return {'coverage_pct': float(100 * selected.mean()), 'flagged_images': int(selected.sum()),
            'within_above_class_max_coverage_pct': float(100 * selected[upper].mean()) if upper.any() else None,
            'captured_absolute_error_pct': float(100 * abs_error[selected].sum() / abs_error.sum()),
            'captured_underestimate_error_pct': float(100 * (-errors.clip(max=0.))[selected].sum() / (-errors.clip(max=0.)).sum()),
            'flagged_mae_ml': float(abs_error[selected].mean()) if selected.any() else None,
            'remaining_mae_ml': float(abs_error[checked].mean()) if checked.any() else None,
            'remaining_mape_pct': float(100 * (abs_error / truth)[checked].mean()) if checked.any() else None}


def strength(risk, errors, folds):
    result = np.zeros(len(BUDGETS))
    for h in folds:
        for i, budget in enumerate(BUDGETS):
            result[i] += np.abs(errors[h])[top(risk[h], budget)].sum()
    return 100. * result / np.abs(errors).sum()


def paired_bootstrap(first, second, error, budget):
    rng = np.random.default_rng(7)
    changes = []
    for draw in rng.integers(0, len(error), (4000, len(error))):
        selected = top(first[draw], budget)
        original = top(second[draw], budget)
        E = np.abs(error[draw])
        changes.append(100. * (E[selected].sum() - E[original].sum()) / E.sum())
    return np.quantile(changes, (.025, .975)).tolist()


def train(data, fitting, stamp):
    y = data.targets[data.train, 0].astype(np.float64)
    risk, held_sets = {}, []
    tail = np.zeros(len(y), bool)
    for fit, held in data.folds(7):
        a, b = [np.searchsorted(data.train, ids) for ids in (fit, held)]
        held_sets.append(b)
        tail[b], _ = sources.tail.tail_masks(data, fit, held)['above_class_training_max'].T
        batch = fit_risk(slicer(fitting, a), slicer(fitting, b), y[a])
        for key, score in batch.items():
            risk.setdefault(key, np.full(fitting['volume'].shape, np.nan))[b] = score
    if not all(np.isfinite(s).all() for s in risk.values()):
        raise ValueError('Every risk score must be covered in grouped out-of-fold fitting.')
    errors = fitting['volume'] - y[:, None]
    summary = {}
    for name, score in risk.items():
        cutoffs = np.quantile(score, [1. - b for b in BUDGETS], method='higher')
        summary[name] = {'thresholds': cutoffs.tolist(), 'fold_budget_captured_error_pct': strength(score, errors, held_sets).tolist(),
                         'at_locked_threshold': [describe(score >= cutoff, errors, tail, y[:, None]) for cutoff in cutoffs]}
    controls = ('phase6-volume', 'volume-fit')
    full = min((k for k in summary if k not in controls), key=lambda k: -float(np.mean(summary[k]['fold_budget_captured_error_pct'])))
    base = min(controls, key=lambda k: -float(np.mean(summary[k]['fold_budget_captured_error_pct'])))
    selected = full if np.mean(summary[full]['fold_budget_captured_error_pct']) > np.mean(summary[base]['fold_budget_captured_error_pct']) else base
    oof = OUTPUT / 'triage-oof.npz'
    np.savez_compressed(oof, train_ids=data.train, volume=fitting['volume'], **risk)
    atomic_json(OUTPUT / 'training-lock.json', {**stamp, 'oof_archive_sha256': sha256(oof), 'budget_targets': BUDGETS,
                'training_controls': summary, 'selected': selected, 'best_extra_input': full,
                'best_volume_only': base, 'historical_test_evaluations': 0})


def evaluate(data, fitting, stamp):
    lock = OUTPUT / 'training-lock.json'
    signed = read_json(lock)
    if any(signed[k] != v for k, v in stamp.items()) or signed['oof_archive_sha256'] != sha256(OUTPUT / 'triage-oof.npz'):
        raise ValueError('The earlier training lock or input cache changed.')
    observed, info = stable_inputs(data, 'dev')
    y = data.targets[data.val, 0].astype(np.float64)[:, None]
    base = open_ledger(REFERENCE, data)
    np.testing.assert_array_equal(base[..., 0], observed['volume'])
    truth = data.targets[data.train, 0].astype(np.float64)
    tail, _ = sources.tail.tail_masks(data, data.train, data.val)['above_class_training_max'].T
    raw = fit_risk(fitting, observed, truth)
    errors = observed['volume'] - y
    result = {}
    for arm, scores in raw.items():
        budgets = signed['training_controls'][arm]['thresholds']
        result[arm] = {'at_locked_threshold': [describe(scores >= cutoff, errors, tail, y) for cutoff in budgets],
                       'equal_budget_diagnostic': [describe(top(scores, b), errors, tail, y) for b in BUDGETS]}
    selected = signed['selected']
    extras = signed['best_extra_input']
    thresholds = signed['training_controls'][selected]['thresholds']
    ledger = OUTPUT / 'triage.csv'
    with REFERENCE.open(encoding='utf-8', newline='') as parent, ledger.open('w', encoding='utf-8', newline='') as out:
        parents = csv.DictReader(parent)
        maps = {data.objects[obj]['object_id']: (i, {m: j for j, m in enumerate(data.objects[obj]['views'])})
                for i, obj in enumerate(data.val)}
        warnings = [f'require_scale_{int(100 * b)}pct_target' for b in BUDGETS]
        writer = csv.DictWriter(out, fieldnames=[*parents.fieldnames, 'risk_score', *warnings])
        writer.writeheader()
        for row in parents:
            i, frame = maps[row['object_id']]
            j = frame[row['rgb_member']]
            value = raw[selected][i, j]
            writer.writerow({**row, 'risk_score': float(value), **dict(zip(warnings, [int(value >= t) for t in thresholds], strict=True))})
    atomic_json(OUTPUT / 'results.json', {'training_lock_sha256': sha256(lock), 'ledger_sha256': sha256(ledger),
                'development_input_hashes': info, 'development': result, 'selected': selected,
                'best_extra_input': extras, 'budget_targets': BUDGETS, 'unmodified_phase6': metrics(data, base, data.val),
                'whole_dev_images': int(errors.size), 'historical_test_evaluations': 0,
                'paired_equal_budget_captured_pp_ci95_extra_vs_predicted_volume': [
                    paired_bootstrap(raw[extras], raw['phase6-volume'], errors, b) for b in BUDGETS]})
    print('Selected', selected, '; extra model', extras, result[extras], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = Development.load(PREPARED)
    fitting, provenance = stable_inputs(data, 'train')
    stamp = {'dataset': data.fingerprint, 'phase6_ledger_sha256': sha256(REFERENCE),
             'source_sha256': sha256(__file__), 'input_hashes': provenance}
    if args.stage == 'train':
        train(data, fitting, stamp)
    else:
        evaluate(data, fitting, stamp)
