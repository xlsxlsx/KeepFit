"""Compare inferred closed shape with the original RGB and visible depth for portion size."""

import argparse
from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr

from . import metafood3d_v2_single_consensus_gain as incumbent
from . import metafood3d_v2_single_caption_addon as latest
from . import metafood3d_v2_single_joint_retest as ensemble
from . import metafood3d_v2_virtual_scale_readout as visible
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_canonical_thickness_rings import teachers
from .metafood3d_v2_under30 import PREPARED, VIEWS, Development, metrics, save_predictions


OUTPUT = ensemble.ROOT / 'portionnet-triposr-shape-v1'
MODES = ('visible', 'filled', 'shuffled', 'filled-direct', 'visible-direct')
STEPS = (.125, .25, .5, .75, 1.)
SEEDS = (7, 53)


def shape_inputs(data, archive):
    details = read_json(archive.with_name('features.json'))
    if details['sha256'] != sha256(archive) or details['dataset'] != data.fingerprint:
        raise ValueError('Mismatched TripoSR image features.')
    with np.load(archive, allow_pickle=False) as cache:
        rows = cache['rows']
        reconstruction = cache['features'].astype(np.float64)
        names = cache['names'].tolist()
    source = visible.virtual.OUTPUT / 'virtual-views.npz'
    if sha256(source) != read_json(visible.virtual.OUTPUT / 'features.json')['feature_sha256']:
        raise ValueError('Depth-only control does not match its original signature.')
    with np.load(source, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['rows'], rows)
        size_proxy = cache['proxy']
    if (reconstruction.ndim != 2 or reconstruction.shape != (len(rows), len(names))
            or not np.isfinite(reconstruction).all() or np.any(reconstruction[:, 0] <= 0.)):
        raise ValueError('Invalid shape features or occupied volume.')
    visual_features, outline, dino_hash = visible.visual.rgb_inputs(data)
    depth, check = visible.visual.checked_moge(visible.DENSE, data, visible.WEIGHT_SHA256)
    ids, slots = rows // VIEWS, rows % VIEWS
    position = np.searchsorted(data.train, ids[:len(data.train)*3])
    np.testing.assert_array_equal(position, np.repeat(np.arange(len(data.train)), 3))
    np.testing.assert_array_equal(ids[len(position):], np.repeat(data.val, VIEWS))
    appearance = visual_features[0][ids, slots]
    outline = outline[ids, slots]
    depth = depth[ids, slots]
    # The closed mesh is normalized. Apparent foreground area supplies the image scale term.
    reconstructed_size = np.log(reconstruction[:, 0]) + 1.5 * outline[:, 0]
    geometric = reconstruction.copy()
    geometric[:, 0] = np.log(geometric[:, 0])
    proof = {'reconstruction_sha256': details['sha256'], 'depth_sha256': check['features_sha256'],
             'rgb_sha256': dino_hash, 'proxy_sha256': sha256(source), 'feature_names': names}
    return ids, (appearance, outline, depth, geometric), (size_proxy, reconstructed_size), proof


def standardized_kernel(x, fit, query):
    center = np.median(x[fit], 0)
    spread = x[fit].std(0).clip(.005)
    a, b = [((x[p] - center) / spread).clip(-5., 5.).astype(np.float32) for p in (fit, query)]
    def score(rows):
        dot = (rows @ a.T) / a.shape[1]
        dist = (np.square(rows).mean(1, keepdims=True) + np.square(a).mean(1) - 2.*dot).clip(0.)
        return .2*dot + np.exp(-.5*dist)
    return score(a), score(b)


def estimate(data, ids, bank, proxies, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('Expected disjoint fitting and query specimens.')
    f = np.flatnonzero(np.isin(ids, fit))
    h = np.flatnonzero(np.isin(ids, held))
    vis_left, vis_right = visible.kernel(bank[0][f], bank[0][h])
    out_left, out_right = standardized_kernel(bank[1], f, h)
    dep_left, dep_right = standardized_kernel(bank[2], f, h)
    geo_left, geo_right = standardized_kernel(bank[3], f, h)
    order = visible.shuffled_group_rows(data, ids[f])
    true = np.log(data.targets[ids[f], 0].astype(np.float64))
    ordinary = vis_left + .4*out_left + .36*dep_left
    query = vis_right + .4*out_right + .36*dep_right
    results = {}
    for mode in MODES:
        left, right = ordinary.copy(), query.copy()
        offset = np.zeros(len(ids))
        label_offset = np.zeros(len(f))
        if mode in ('filled', 'filled-direct'):
            left += .36 * geo_left
            right += .36 * geo_right
        elif mode == 'shuffled':
            left += .36 * geo_left[np.ix_(order, order)]
            right += .36 * geo_right[:, order]
        if mode == 'visible':
            offset, label_offset = proxies[0], proxies[0][f]
        elif mode in ('filled', 'shuffled'):
            offset = proxies[1]
            label_offset = offset[f] if mode == 'filled' else offset[f][order]
        y = true - label_offset
        matrix = left.astype(np.float64)
        matrix.flat[::len(f)+1] += 1.4
        coeff = cho_solve(cho_factor(matrix, check_finite=False), y-y.mean(), check_finite=False)
        results[mode] = np.exp((y.mean() + right @ coeff + offset[h]).clip(-3., 9.2))
    return h, results


def training_base(data):
    base, alternatives, provenance = ensemble.training(data)
    parent = ensemble.candidate(base, alternatives, 0, np.ones(len(ensemble.SOURCES[0])))
    path = incumbent.OUTPUT / 'training-lock.json'
    lock = read_json(path)
    if lock['decisions']['unit-cap'][0]['config'] is not None:
        raise ValueError('Parent volume no longer matches the grouped ledger.')
    return parent.ravel(), {**provenance, 'parent_selection_sha256': sha256(path)}


def shape_diagnostic(data, shape, feature_names, dev_rows):
    names = {name:i for i,name in enumerate(feature_names)}
    archive = data.root/'geometry.npz'
    if sha256(archive) != read_json(data.root/'dataset.json')['cache_sha256'][archive.name]:
        raise ValueError('Original geometry changed.')
    specimens = np.r_[data.train, data.val]
    with np.load(archive, allow_pickle=False) as mesh:
        scans = mesh['points'][data.view_indices[specimens,0] // VIEWS].astype(np.float64)
    xyz = scans - scans.mean(1, keepdims=True)
    _, axes = np.linalg.eigh(xyz.transpose(0,2,1) @ xyz)
    dimensions = np.sort(np.ptp(xyz @ axes, axis=1), axis=1)
    observed_ratio = dimensions[:,0] / dimensions[:,2]
    typical = np.median(observed_ratio[:len(data.train)])
    ratio = observed_ratio[len(data.train):]
    shape_columns = shape[dev_rows]
    infer_ratio = shape_columns[:,names['pca_short']] / shape_columns[:,names['pca_long']].clip(.001)
    infer_ratio = infer_ratio.reshape(len(data.val), VIEWS)
    teacher, _ = teachers(data, data.val)
    true_fill = np.exp(teacher[:,1])
    estimated_fill = shape_columns[:,names['bbox_fill']].reshape(len(data.val),VIEWS)
    return {'true_point_cloud_short_over_long_median': float(np.median(ratio)),
            'constant_training_median_short_over_long_abs_error': float(abs(ratio-typical).mean()),
            'single_photo_short_over_long_abs_error': float(abs(infer_ratio-ratio[:,None]).mean()),
            'single_photo_short_over_long_spearman': float(spearmanr(infer_ratio.mean(1),ratio).statistic),
            'occupancy_vs_convex_hull_bbox_fraction_spearman': float(
                spearmanr(estimated_fill.mean(1),true_fill).statistic)}


def run(stage, archive):
    data = Development.load(PREPARED)
    ids, bank, proxies, passport = shape_inputs(data, archive)
    base, track = training_base(data)
    contract = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'inputs': passport,
                'parent_sources': track, 'images_per_prediction': 1, 'historical_test_evaluations': 0}
    lock_path = OUTPUT / 'training-lock.json'
    if stage == 'train':
        changes = {k: [] for k in product(('filled', 'filled-direct'), STEPS)}
        readouts = {}
        for seed in SEEDS:
            oof = {k: np.full(len(base), np.nan) for k in MODES}
            sections = []
            for fit, held in data.folds(seed):
                h, pred = estimate(data, ids, bank, proxies, fit, held)
                for mode in MODES:
                    oof[mode][h] = pred[mode]
                sections.append(h)
            y = data.targets[ids[:len(base)], 0]
            old = abs(base - y)
            if any(not np.isfinite(x).all() for x in oof.values()):
                raise ValueError('Missing OOF output.')
            readouts[str(seed)] = {k: float(abs(v-y).mean()) for k,v in oof.items()}
            for (mode, step), records in changes.items():
                before = oof['visible-direct' if mode.endswith('-direct') else 'visible']
                tuned = visible.visual.transfer(base, before, oof[mode], step)
                diff = abs(tuned-y) - old
                by_fold = [float(diff[h].mean()) for h in sections]
                large = y >= np.quantile(y, .75)
                records.append({'seed': seed, 'paired_ml': float(diff.mean()), 'fold_ml': by_fold,
                                'large_ml': float(diff[large].mean()), 'mape_pp': float(100.*(diff/y).mean())})
        trials = []
        for (mode, step), rows in changes.items():
            p = float(np.mean([r['paired_ml'] for r in rows]))
            allowance = all(r['paired_ml'] < 0. and r['large_ml'] <= 0. and
                            sum(v < 0. for v in r['fold_ml']) >= 4 for r in rows)
            trials.append({'mode': mode, 'step': step, 'training_ml': p, 'records': rows, 'allowed': allowance})
        ranked = sorted(trials, key=lambda x: x['training_ml'])
        selection = {'protected': next((x for x in ranked if x['allowed']), None), 'training-best': ranked[0]}
        atomic_json(lock_path, {**contract, 'selection': selection, 'training': readouts, 'trials': ranked,
                                'development_evaluations': 0})
        print('TripoSR training lock', selection, flush=True)
        return
    frozen = read_json(lock_path)
    if any(frozen.get(k) != v for k,v in contract.items()):
        raise ValueError('Training choices no longer match source.')
    parent = latest.OUTPUT/'locked-predictions.csv'
    report = read_json(latest.OUTPUT/'results.json')
    if sha256(parent) != report['results']['locked']['ledger_sha256']:
        raise ValueError('Current signed development parent changed.')
    before = open_ledger(parent, data)
    preceding = open_ledger(incumbent.OUTPUT/'unit-cap-predictions.csv', data)
    np.testing.assert_array_equal(before[..., 0], preceding[..., 0])
    h, raw = estimate(data, ids, bank, proxies, data.train, data.val)
    y = data.targets[ids[h], 0]
    result = {}
    for label, rule in frozen['selection'].items():
        v = before.copy()
        if rule:
            mode = rule['mode']
            control = raw['visible-direct' if mode.endswith('-direct') else 'visible']
            v[..., 0] = visible.visual.transfer(before[..., 0], control.reshape(v.shape[:2]),
                                                raw[mode].reshape(v.shape[:2]), rule['step'])
        ledger = OUTPUT/(label+'-predictions.csv')
        save_predictions(ledger, data, v, data.val)
        np.testing.assert_array_equal(v, open_ledger(ledger, data))
        result[label] = {'metrics': metrics(data, v, data.val), 'paired': paired(data, before, v),
                         'ledger_sha256': sha256(ledger)}
    atomic_json(OUTPUT/'results.json', {**contract, 'lock_sha256': sha256(lock_path), 'baseline': metrics(data,before,data.val),
                'development': result, 'matched_mae_ml': {k: float(abs(x-y).mean()) for k,x in raw.items()},
                'shape_diagnostic': shape_diagnostic(data,bank[3],passport['feature_names'],h),
                'proxy_spearman_object_level': [float(spearmanr(p[h].reshape(-1,VIEWS).mean(1), y[::VIEWS]).statistic)
                                                for p in proxies]})
    print('TripoSR locked scores', {k: v['metrics']['selection_score'] for k,v in result.items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train', 'evaluate'))
    cli.add_argument('--archive', type=type(OUTPUT), default=OUTPUT/'shapes.npz')
    args = cli.parse_args()
    run(args.stage, args.archive)
