"""Measure the gain from an actual second view of the food, matched to every original RGB."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_phase7_scale_pairs as phase7
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase11-multiview-v1')
OFFSETS = (1, 3, 5, 7, 10)
TYPES = ('plain-average', 'equal-log', 'risk-weighted')


def train_reference(data):
    strong, slots, energy = tail.incumbent.updated_reference(data)
    archive = phase7.OUTPUT / 'training-oof.npz'
    record = read_json(phase7.OUTPUT / 'training-lock.json')
    if record['oof_sha256'] != sha256(archive) or record['phase6_sha256'] != sha256(phase7.PARENT):
        raise ValueError('The strong archived training reference changed.')
    with np.load(archive, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'], data.train)
        np.testing.assert_array_equal(z['slots'], slots)
        strong[..., 0] = tail.apply(strong[..., 0], z['phase6'], phase7.PARENT_STRENGTH)
    strong[np.arange(len(slots))[:, None], slots, 1] = energy
    return strong, slots, sha256(archive)


def clean_features(data):
    source = tail.features.common.FOREGROUND
    with np.load(source, allow_pickle=False) as z:
        if z['fingerprint'].item() != data.fingerprint:
            raise ValueError('The outline cache does not match the original RGBs.')
        outline = z['features']
    return outline, sha256(source)


def design(points, shape):
    log = np.log1p(points)
    return np.concatenate((log, log[..., 1:2] - log[..., :1], shape[..., [0, 1, 2, 3, 5, 9, 11, 12, 13]]), axis=-1)


def risk_model(features, base, truth):
    x = features.reshape(-1, features.shape[-1])
    y = np.log1p(np.abs(base - truth[:, None])).reshape(-1, 2)
    center, width = np.median(x, axis=0), x.std(0).clip(.04)
    standardized = ((x - center) / width).clip(-5., 5.)
    expected = y.mean(0)
    system = standardized.T @ standardized + .2 * np.eye(x.shape[-1]) * len(x)
    coefficient = np.linalg.solve(system, standardized.T @ (y - expected))
    return center, width, expected, coefficient


def risk_scores(x, estimate):
    center, width, expected, coefficient = estimate
    return expected + ((x - center) / width).clip(-5., 5.) @ coefficient


def two_views(single, risk, offset, kind):
    other = np.roll(single, -offset, axis=1)
    if kind == 'plain-average':
        return .5 * (single + other)
    if kind == 'equal-log':
        return np.expm1(.5 * (np.log1p(single) + np.log1p(other)))
    # Deliberately limit the reliability ratio so one apparently easy view cannot suppress the other.
    probability = (1. / (1. + np.exp(-np.clip(np.roll(risk, -offset, axis=1) - risk, -1., 1.)))).clip(.30, .70)
    return probability * single + (1. - probability) * other


def qualification(data, base, truth, risk, slots):
    denom = truth.mean(0)
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(7)]
    aligned = np.arange(len(slots))[:, None], slots
    starting = np.abs(base - truth[:, None])
    trials = []
    for kind in TYPES:
        for pos in OFFSETS:
            values = two_views(base, risk, pos, kind)
            errors = np.abs(values - truth[:, None])
            difference = ((errors - starting) / denom).mean(-1) * 100.
            ordinary = [float(difference[k].mean()) for k in folds]
            signed = [float(difference[aligned][k].mean()) for k in folds]
            mean_change = float(difference.mean())
            mean_aligned = float(difference[aligned].mean())
            trials.append({'method': kind, 'frame_offset': pos, 'score_pct': float((errors / denom).mean() * 100.),
                           'all_delta_pp': mean_change, 'aligned_first_view_delta_pp': mean_aligned,
                           'all_fold_deltas_pp': ordinary, 'aligned_fold_deltas_pp': signed,
                           'eligible': mean_change < 0. and mean_aligned < 0. and sum(x < 0. for x in ordinary) >= 4
                           and sum(x < 0. for x in signed) >= 4})
    best = min((x for x in trials if x['eligible']), key=lambda x: max(x['all_delta_pp'], x['aligned_first_view_delta_pp']), default=None)
    return best, trials


def compare(data, single, outcomes):
    truth = data.targets[data.val].astype(np.float64)
    training = data.targets[data.train].astype(np.float64)
    upper = np.array([training[data.classes[data.train] == data.classes[i]].max(0) for i in data.val])
    reported = {}
    for name, x in outcomes.items():
        matched = paired(data, single, x)
        error = np.abs(x - truth[:, None])
        source = np.abs(single - truth[:, None])
        by_object = ((error - source) / training.mean(0)).mean((1, 2))
        object_ahead = truth > upper
        reported[name] = {'metrics': metrics(data, x, data.val), 'paired': matched, 'objects_improved': int((by_object < 0.).sum()),
                          'objects_worsened': int((by_object > 0.).sum()),
                          'above_class_max_objects_by_endpoint': object_ahead.sum(0).tolist(),
                          'above_class_max_mae_ml_kcal': [float(error[object_ahead[:, j], :, j].mean()) for j in (0, 1)],
                          'changed_side_spread_ml_kcal': (x.std(1).mean(0) - single.std(1).mean(0)).tolist()}
    return reported


def verify_order(data):
    for i in np.r_[data.train, data.val]:
        stems = [int(Path(img).stem.rsplit('_', 1)[-1]) for img in data.objects[i]['views']]
        np.testing.assert_array_equal(stems, np.arange(VIEWS) * 10)


def write_panel(path, data, base, method, count):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['object_id', 'first_rgb', 'second_rgb', 'volume_ml', 'energy_kcal'])
        for i, row in enumerate(data.val):
            item = data.objects[row]
            for j, frame in enumerate(item['views']):
                writer.writerow([item['object_id'], frame, item['views'][(j + count) % VIEWS], *base[i, j]])


def run(stage):
    data = Development.load(PREPARED)
    verify_order(data)
    anchor, slots, reference_hash = train_reference(data)
    outline, cache = clean_features(data)
    x = design(anchor, outline[data.train])
    y = data.targets[data.train].astype(np.float64)
    signing = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'outline_sha256': cache,
               'reference_sha256': sha256(phase7.PARENT), 'oof_sha256': reference_hash, 'test_evaluations': 0,
               'protocol': 'Every case starts from the same held RGB; the optional second image is picked by sequence offset only. '
                           'The archived Phase 6 training reference is approximate and the second view may use its proxy.'}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        risk = np.full_like(anchor, np.nan)
        for fit, held in data.folds(7):
            k, q = (np.searchsorted(data.train, ids) for ids in (fit, held))
            risk[q] = risk_scores(x[q], risk_model(x[k], anchor[k], y[k]))
        if not np.isfinite(risk).all():
            raise ValueError('Missing disjoint predictions for risk fit.')
        selected, trials = qualification(data, anchor, y, risk, slots)
        atomic_json(lock_path, {**signing, 'selected': selected, 'trials': trials, 'development_evaluations': 0})
        print('Training-selected two-view rule:', selected, flush=True)
        return

    locked = read_json(lock_path)
    if any(locked[k] != v for k, v in signing.items()):
        raise ValueError('The original two-view protocol changed.')
    before = open_ledger(phase7.PARENT, data)
    risk = risk_scores(design(before, outline[data.val]), risk_model(x, anchor, y))
    outcomes = {'single': before}
    for row in locked['trials']:
        key = f'{row["method"]}-{row["frame_offset"]}'
        outcomes[key] = two_views(before, risk, row['frame_offset'], row['method'])
    outcomes['three-distinct-views'] = (before + np.roll(before, -7, 1) + np.roll(before, -13, 1)) / 3.
    outcomes['all-20-views'] = np.broadcast_to(before.mean(1, keepdims=True), before.shape)
    result = compare(data, before, outcomes)
    choice = locked['selected']
    if choice is None:
        chosen = None
    else:
        chosen = f'{choice["method"]}-{choice["frame_offset"]}'
        path = OUTPUT / 'locked-two-view-predictions.csv'
        pairs = OUTPUT / 'locked-paired-rgb.csv'
        save_predictions(path, data, outcomes[chosen], data.val)
        write_panel(pairs, data, outcomes[chosen], choice['method'], choice['frame_offset'])
        np.testing.assert_array_equal(open_ledger(path, data), outcomes[chosen])
        result[chosen]['ledger_sha256'] = sha256(path)
        result[chosen]['all_pair_ids_sha256'] = sha256(pairs)
    source = OUTPUT / 'predictions.npz'
    np.savez_compressed(source, objects=data.val, views=data.view_indices[data.val], **outcomes)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'selected': chosen, 'results': result,
                'prediction_archive_sha256': sha256(source), 'training_lock_sha256': sha256(lock_path),
                'development_evaluations': 1, 'test_evaluations': 0})
    print({k: f'{r["metrics"]["selection_score"]:.5%}' for k, r in result.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
