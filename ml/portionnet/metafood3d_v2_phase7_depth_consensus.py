"""Calibrate independent metric depth votes for a volume-only upward correction."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase4_shape as shape
from . import metafood3d_v2_phase5_unidepth as uni
from . import metafood3d_v2_phase5_unidepth_reference as reference
from . import metafood3d_v2_phase6_tail as tail
from . import metafood3d_v2_phase6_tail_guard as previous
from . import metafood3d_v2_phase6_tail_portion_gate as phase6
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/metafood3d-v2-phase7-depth-consensus-v1')
INCUMBENT = phase6.OUTPUT / 'volume-only-predictions.csv'
STRENGTHS = (.0625, .125, .25, .5, .75)
GATES = (.5, .65, .75)
CUES = ('area', 'area-and-relief')
VOTES = ('two-both', 'three-majority', 'three-all')


def load_uni(path, frames):
    with np.load(path, allow_pickle=False) as source:
        np.testing.assert_array_equal(source['frames'], frames)
        values = source['values']
    if values.shape != (*frames.shape, len(uni.FIELDS)) or not np.isfinite(values).all():
        raise ValueError('UniDepth descriptors do not match the original frames.')
    return values


def aligned_oof(data, slots, baseline):
    path = tail.OUTPUT / 'training-oof.npz'
    guard = read_json(previous.OUTPUT / 'training-lock.json')
    frozen = read_json(phase6.OUTPUT / 'training-lock.json')
    rule = frozen['volume_choice']
    if (guard['parent_oof_sha256'] != sha256(path) or frozen['upstream_oof_sha256'] != sha256(path)
            or rule != guard['choices'][0] or frozen['parent_lock_sha256'] != sha256(previous.OUTPUT / 'training-lock.json')):
        raise ValueError('The Phase 6 correction does not match its held-training predictions.')
    with np.load(path, allow_pickle=False) as items:
        np.testing.assert_array_equal(items['ids'], data.train)
        np.testing.assert_array_equal(items['slots'], slots)
        shifts = previous.shifts(baseline, items[rule['model']])[rule['arm']][..., 0]
    return tail.apply(baseline[..., 0], shifts, rule['strength'])


def bundle(bank, ids, slots, depth, descriptors):
    rgb, _, geometry = bank
    index = ids[:, None], slots
    return [v[index] for v in rgb], geometry[index], depth, descriptors


def index_rows(values, indices):
    rgb, geometry, depth, descriptors = values
    return [x[indices] for x in rgb], geometry[indices], depth[indices], descriptors[indices]


def metric_cues(values):
    _, m, d, u = values
    # Under uniform scaling, 1.5 times log projected area and log(area x relief)
    # are both in log-volume units. Mix them equally as a second observation model.
    area = 1.5 * np.stack((m[..., 19], d[..., 2], u[..., 4]), -1)
    relief = np.stack((m[..., 20], d[..., 4], u[..., 8] + np.log(1.e6)), -1)
    valid = np.stack((m[..., 0] > .5, d[..., -1] > .5, u[..., -1] > .5), -1)
    return (area, .5 * area + .5 * relief), valid


def forecast(data, fit, held, known, query):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Metric calibration must exclude the query objects.')
    left_rgb, right_rgb = uni.surface.visual_kernel(known[0], query[0])
    left_shape, right_shape = uni.kernels.numeric_kernel(shape.shape_inputs(known[1]), shape.shape_inputs(query[1]))
    left, right = left_rgb + .2 * left_shape, right_rgb + .2 * right_shape
    actual = np.log1p(data.targets[fit, 0].astype(np.float64))
    (seen_cues, _), (test_cues, valid) = metric_cues(known), metric_cues(query)
    outputs = {}
    for name, seen, test in zip(CUES, seen_cues, test_cues, strict=True):
        # Retain the physical scale term at inference and calibrate only the nuisance offset.
        residual = actual[:, None] - np.median(seen, axis=1)
        estimated = test + uni.common.readout(left, right, residual)[0].reshape(test.shape)
        outputs[name] = np.where(valid, estimated, -np.inf)
    return outputs


def vote(arrays, method):
    if method == 'two-both':
        return arrays[..., :2].min(-1)
    if method == 'three-majority':
        return np.median(arrays, axis=-1)
    return arrays.min(-1)


def delta_for(baseline, phase5, estimate, threshold, variant):
    safe = (baseline >= threshold) & np.isfinite(estimate)
    upper = (estimate - np.log1p(baseline)).clip(0., .6)
    if variant == 'add':
        return np.where(safe, upper, 0.)
    # The correction stays above Phase 5 even when concordance vetoes its prior rise.
    prior = (np.log1p(baseline) - np.log1p(phase5)).clip(0., .6)
    return np.where((~np.isfinite(estimate)) | (estimate <= np.log1p(phase5)), -prior, 0.)


def search(data, known, old, strong, folds):
    columns = {name: np.full((*old.shape, 3), np.nan) for name in CUES}
    high = np.zeros(len(data.train), dtype=bool)
    upper = np.zeros(len(data.train), dtype=bool)
    cutoffs = {key: np.zeros(old.shape) for key in GATES}
    blocks = []
    for fit, held in folds:
        i, j = [np.searchsorted(data.train, ids) for ids in (fit, held)]
        estimates = forecast(data, fit, held, index_rows(known, i), index_rows(known, j))
        masks = tail.tail_masks(data, fit, held)
        high[j], upper[j] = masks['global_top_quartile'][:, 0], masks['above_class_training_max'][:, 0]
        blocks.append(j)
        for key, term in estimates.items():
            columns[key][j] = term
        for key in GATES:
            cutoffs[key][j] = np.quantile(data.targets[fit, 0], key)
    if any(np.isnan(x).any() for x in columns.values()):
        raise ValueError('The held depth predictions do not cover the whole original cohort.')
    truth = data.targets[data.train, None, 0]
    options = []
    for name, bank in columns.items():
        for method in VOTES:
            estimate = vote(bank, method)
            for variant, gates in (('add', GATES), ('veto', (.5,))):
                for gate in gates:
                    shift = delta_for(old, strong, estimate, cutoffs[gate], variant)
                    for weight in STRENGTHS:
                        after = tail.apply(old, shift, weight)
                        change = (np.abs(after - truth) - np.abs(old - truth)).mean(1)
                        folds_ml = [float(change[ids].mean()) for ids in blocks]
                        pooled, large, beyond = float(change.mean()), float(change[high].mean()), float(change[upper].mean())
                        wins = sum(x < 0. for x in folds_ml)
                        rule = {'cues': name, 'vote': method, 'variant': variant, 'gate': gate, 'strength': weight,
                                'pooled_ml': pooled, 'above_class_ml': beyond, 'upper_quartile_ml': large,
                                'folds_ml': folds_ml, 'wins': wins, 'edited_views': int(np.count_nonzero(after != old)),
                                'eligible': pooled < 0. and wins >= 4 and large < 0. and beyond < 0.}
                        options.append(rule)
    by_family = {'two-depth': [x for x in options if x['vote'] == 'two-both'],
                 'three-depth': [x for x in options if x['vote'] != 'two-both']}
    chosen = {}
    for family, grids in by_family.items():
        eligible = [x for x in grids if x['eligible']]
        chosen[family] = min(eligible or grids, key=lambda r: r['pooled_ml'] + .25 * r['above_class_ml'])
    return chosen, options, columns


def run(stage):
    uni.torch.set_num_threads(2)
    data = Development.load(uni.common.PREPARED)
    strong, slots, _ = reference.updated_reference(data)
    aligned = strong[np.arange(len(slots))[:, None], slots]
    old = aligned_oof(data, slots, aligned)
    train_uni_path = uni.OUTPUT / 'unidepth-train.npz'
    train_uni_hash = sha256(train_uni_path)
    if read_json(uni.OUTPUT / 'training-lock.json')['feature_sha256'] != train_uni_hash:
        raise ValueError('The training UniDepth descriptors changed.')
    orig_frames = data.view_indices[data.train[:, None], slots]
    uni_train = load_uni(train_uni_path, orig_frames)
    refs, feature_hashes = uni.depthpro.inputs(data)
    dp_train, depth_proof = uni.depthpro.read_features(data, 'train', data.train, slots)
    trained = bundle(refs, data.train, slots, dp_train, uni_train)
    lock = OUTPUT / 'training-lock.json'
    contract = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'phase5_sha256': sha256(reference.ANCHOR),
                'phase6_sha256': sha256(INCUMBENT), 'phase6_lock_sha256': sha256(phase6.OUTPUT / 'training-lock.json'),
                'unidepth_train_sha256': train_uni_hash, 'depthpro_train_sha256': depth_proof['archive_sha256'],
                'inputs': feature_hashes, 'images_per_prediction': 1, 'test_evaluations': 0}
    if stage == 'train':
        if lock.exists():
            raise FileExistsError(lock)
        selected, trials, oof = search(data, trained, old, aligned[..., 0], data.folds(7))
        OUTPUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUTPUT / 'training-oof.npz', frames=orig_frames, phase6=old, **oof)
        atomic_json(lock, {**contract, 'selection': selected, 'trials': trials, 'development_evaluations': 0,
                           'training_oof_sha256': sha256(OUTPUT / 'training-oof.npz')})
        print(selected, flush=True)
        return
    frozen = read_json(lock)
    if (any(frozen[k] != v for k, v in contract.items()) or frozen['training_oof_sha256'] != sha256(OUTPUT / 'training-oof.npz')
            or (OUTPUT / 'results.json').exists()):
        raise ValueError('The training lock changed or development already scored.')
    test_slots = np.broadcast_to(np.arange(VIEWS), (len(data.val), VIEWS))
    dp_dev, _ = uni.depthpro.read_features(data, 'dev', data.val, test_slots)
    descriptor_path = OUTPUT / 'unidepth-dev.npz'
    descriptor_stamp = read_json(OUTPUT / 'unidepth-dev.json')
    if (descriptor_stamp['dataset'] != data.fingerprint or descriptor_stamp['feature_sha256'] != sha256(descriptor_path)
            or descriptor_stamp['weights_sha256'] != uni.MODEL_SHA or descriptor_stamp['images'] != len(data.val) * VIEWS
            or descriptor_stamp['test_evaluations'] != 0):
        raise ValueError('The development UniDepth cache is unsigned or incomplete.')
    uni_dev = load_uni(descriptor_path, data.view_indices[data.val])
    held = bundle(refs, data.val, test_slots, dp_dev, uni_dev)
    predictions = forecast(data, data.train, data.val, trained, held)
    old, baseline = open_ledger(INCUMBENT, data), open_ledger(reference.ANCHOR, data)
    np.testing.assert_array_equal(old[..., 1], baseline[..., 1])
    np.testing.assert_allclose(old[..., 0] >= baseline[..., 0], True)
    report = {}
    for family, selected in frozen['selection'].items():
        vote_ml = vote(predictions[selected['cues']], selected['vote'])
        t = np.quantile(data.targets[data.train, 0], selected['gate'])
        shift = delta_for(old[..., 0], baseline[..., 0], vote_ml, t, selected['variant'])
        result = old.copy()
        result[..., 0] = tail.apply(old[..., 0], shift, selected['strength'])
        ledger = OUTPUT / f'{family}-predictions.csv'
        save_predictions(ledger, data, result, data.val)
        reloaded = open_ledger(ledger, data)
        np.testing.assert_array_equal(reloaded, result)
        np.testing.assert_array_equal(reloaded[..., 1], baseline[..., 1])
        report[family] = {'metrics': metrics(data, result, data.val), 'selection': selected,
                          'paired_vs_phase6': paired(data, old, result), 'paired_vs_phase5': paired(data, baseline, result),
                          'tail_vs_phase6': tail.stress_score(data, old, result), 'tail_vs_phase5': tail.stress_score(data, baseline, result),
                          'ledger_sha256': sha256(ledger), 'edited_views': int(np.count_nonzero(result[..., 0] != old[..., 0]))}
    atomic_json(OUTPUT / 'results.json', {'phase5': metrics(data, baseline, data.val), 'phase6': metrics(data, old, data.val),
                                         'results': report, 'training_lock_sha256': sha256(lock),
                                         'unidepth_dev_sha256': sha256(descriptor_path), 'development_evaluations': len(report),
                                         'heat_predictions_exactly_unchanged': True, 'test_evaluations': 0})
    print({k: r['metrics']['selection_score'] for k, r in report.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    run(parser.parse_args().stage)
