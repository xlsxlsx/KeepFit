"""Compare native 1024- and 4096-point food surface scans, and train a one-photo student."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import product
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from plyfile import PlyData
from scipy import ndimage
from scipy.spatial import cKDTree

from . import metafood3d_v2_air_gap_gate as gaps
from . import metafood3d_v2_gap_calibration as calibration
from . import metafood3d_v2_single_caption_addon as incumbent
from . import metafood3d_v2_voxel_shell as shell
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_mesh_scale_data import archive_weights
from .metafood3d_v2_smoke import CLOUD_ROOT
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = Path('research/portionnet/portionnet-dense-cloud-gaps-v1')
BANDS = ('1024-release', '1024-from-4096', '4096-release', '4096-fixed-shell')
GEOMETRY = (*shell.NAMES, 'short-axis', 'middle-axis', 'long-axis')
PHOTOS = ('1024-outer', '1024-filled', '4096-outer', '4096-filled', '4096-shuffled', '4096-fixed', '4096-axes')


def read_points(archive, path, count):
    vertex = PlyData.read(BytesIO(archive.read(path)))['vertex']
    if vertex.count != count:
        raise ValueError(f'Expected {count} vertices in {path}.')
    xyz = np.column_stack([vertex[axis] for axis in 'xyz']).astype(np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError(f'Non-finite point in {path}.')
    return xyz


def raster_volume(points, with_radius=None, shape=None):
    hull, alpha = shell.alpha.alpha_volume(points) if shape is None else shape
    width = np.ptp(points, axis=0).max() / 40.
    coordinate = (points - points.min(0)) / width
    spacing = np.quantile(cKDTree(coordinate).query(coordinate, k=4)[0][:, -1], .80)
    radii = np.clip(spacing * np.array([.8, 1.2, 1.7]), 1.1, 7.5)
    radii_native = radii * width if with_radius is None else with_radius
    applied = radii_native / width
    padding = 2 + int(np.ceil(applied.max()))
    idx = np.rint(coordinate).astype(int) + padding
    surface = np.zeros(idx.max(0) + padding + 1, dtype=bool)
    surface[tuple(idx.T)] = True
    distance = ndimage.distance_transform_edt(~surface)
    volume = []
    for r in applied:
        filled_shell = ndimage.binary_fill_holes(distance <= r)
        eroded = ndimage.distance_transform_edt(filled_shell) > r
        volume.append(min(hull, max(width**3, eroded.sum()*width**3)))
    return np.r_[hull, hull*(.35 + .30*alpha[0] + .35*alpha[1]), volume], radii_native


def axes_in(points, common_axes, central):
    local = points @ common_axes
    if central:
        lo, hi = np.quantile(local, (.02, .98), axis=0)
        return hi-lo
    return np.ptp(local, axis=0)


def shape_of_pair(pair):
    index, sparse, dense = pair
    centered = dense - dense.mean(0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    pick = np.random.default_rng(index + 274).choice(len(dense), 1024, replace=False)
    sparse_shape, common_radius = raster_volume(sparse)
    subset_shape, _ = raster_volume(dense[pick])
    alpha_geometry = shell.alpha.alpha_volume(dense)
    dense_shape, raised_radius = raster_volume(dense, shape=alpha_geometry)
    shared_shape, _ = raster_volume(dense, common_radius, alpha_geometry)
    cloud_groups = (sparse, dense[pick], dense, dense)
    cloud_measures = (sparse_shape, subset_shape, dense_shape, shared_shape)
    features = np.stack([np.r_[measures, axes_in(points, axes, True)]
                         for points, measures in zip(cloud_groups, cloud_measures, strict=True)])
    shortest = axes_in(dense, axes, True)[0]
    nearest = cKDTree(dense).query(sparse, k=1)[0]
    reverse = cKDTree(sparse).query(dense, k=1)[0]
    longest = axes_in(dense, axes, False)[-1]
    quality = np.r_[axes_in(dense, axes, False) / axes_in(sparse, axes, False),
                    axes_in(dense, axes, True) / axes_in(sparse, axes, True),
                    np.median(nearest) / longest, np.quantile(nearest, .95) / longest,
                    np.quantile(reverse, .95) / longest, (nearest == 0.).mean(),
                    (dense_shape[0] / sparse_shape[0]), np.min(np.ptp(dense, axis=0))/shortest,
                    raised_radius[-1] / common_radius[-1],
                    np.quantile(nearest, .95) / shortest, np.quantile(reverse, .95) / shortest]
    return features, quality


def geometry(data, ids):
    index = read_json(data.root / 'dataset.json')
    source = Path(index['archive'])
    with ZipFile(source) as archive:
        weights = dict(zip((row['workbook_row'] for row in index['objects']), archive_weights(archive, index), strict=True))
        matching = {}
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            parts = path.parts
            if len(parts) != 7 or parts[:4] != (*CLOUD_ROOT, '4096') or path.suffix != '.ply':
                continue
            key = tuple(p.casefold() for p in parts[4:6])
            if key in matching:
                raise ValueError(f'Duplicate 4096-point source {key}.')
            matching[key] = info.filename
        cre = []
        windows = []
        for i in ids:
            sample = data.objects[i]
            old = sample['cloud_member']
            key = tuple(p.casefold() for p in PurePosixPath(old).parts[4:6])
            dense = matching[key]
            windows.append((int(i), read_points(archive, old, 1024), read_points(archive, dense, 4096)))
            cre.append({'food': sample['object_id'], '1024': old, '4096': dense,
                        '1024_crc32': archive.getinfo(old).CRC, '4096_crc32': archive.getinfo(dense).CRC})
    with ThreadPoolExecutor(max_workers=6) as pool:
        models = list(pool.map(shape_of_pair, windows))
    measurements, quality = (np.stack(x) for x in zip(*models))
    mass = np.array([weights[data.objects[i]['workbook_row']] for i in ids], dtype=np.float64)
    if not np.isfinite(measurements).all() or (measurements <= 0).any() or not np.isfinite(mass).all():
        raise ValueError('Invalid native shape or recorded mass.')
    return np.log(measurements), quality, cre, mass


def cal(geometry, check, truth, classes, method):
    if method == 'axes':
        # Add log aspect ratios to the convex/occupancy inputs, as shape cues with the same length unit.
        def expand(a):
            out = a[..., :5]
            aspect = a[..., 5:7] - a[..., -1:]
            return np.concatenate((out, out[..., :1] + aspect), axis=-1)
        return calibration.fitted_conversion(expand(geometry), expand(check), truth, 'filled', classes)
    return calibration.fitted_conversion(geometry[..., :5], check[..., :5], truth, method, classes)


def postprocess(raw, base, control, alternative, gain, high):
    adjustment = (np.log1p(raw[alternative]) - np.log1p(raw[control])).clip(-.4, .4)
    return np.expm1(np.log1p(base) + gain * np.where(high, adjustment, 0.)).clip(0.)


def predict(data, banks, geo, fit, held):
    if np.intersect1d(fit, held).size or not np.isin(fit, data.train).all():
        raise ValueError('RGB fit excludes every held food and its cloud.')
    visual, border, depth = banks
    a, b = shell.bank.visual_kernel(visual, fit, held)
    c, d = shell.bank.physical_kernel(border, fit, held)
    e, f = shell.bank.physical_kernel(depth, fit, held)
    teacher = {}
    for name, band, method in zip(PHOTOS, (0, 0, 2, 2, 2, 3, 2),
                                  ('outer', 'filled', 'outer', 'filled', 'shuffled', 'filled', 'axes'), strict=True):
        train_only = geo[fit, band]
        learned, _ = cal(train_only, train_only[:0], data.targets[fit, 0], data.classes[fit], method)
        teacher[name] = learned
    target = np.column_stack(tuple(teacher.values()))
    physical = shell.bank.readout(.3*a + .7*c + .65*e, .3*b + .7*d + .65*f, target)[0]
    mass_like = np.log(data.targets[fit, 0, None].clip(.01))
    offset = shell.bank.readout(a + .15*c, b + .15*d, mass_like - target)[0]
    values = np.exp((physical + offset).clip(-5., 9.3)).reshape(len(held), VIEWS, -1)
    return dict(zip(PHOTOS, np.moveaxis(values, -1, 0), strict=True))


def measure_delta(data, prediction, prior, mask):
    err = np.abs(prediction[mask] - data.targets[data.val[mask], 0])
    old = np.abs(prior[mask] - data.targets[data.val[mask], 0])
    d = err - old
    resample = np.random.default_rng(843).integers(0, len(d), (10000, len(d)))
    return {'foods': len(d), 'ml': float(err.mean()), 'delta_ml': float(d.mean()),
            'ci95_ml': np.quantile(d[resample].mean(1), (.025, .975)).tolist(),
            'improved_foods': int((d < 0).sum())}


def majority_density(data, weight_train, weight_held):
    real = np.log(weight_train / data.targets[data.train, 0])
    coarse = np.median(real)
    fit_class = data.classes[data.train]
    estimates = []
    for kind in data.classes[data.val]:
        sample = real[fit_class == kind]
        n = len(sample)
        estimates.append((n*np.median(sample)+3*coarse)/(n+3) if n else coarse)
    return {'measured-mass-global-density': weight_held/np.exp(coarse),
            'measured-mass-known-class-density': weight_held/np.exp(estimates)}


def scan_density(data, train, held, weight_train, weight_held):
    def features(shape, mass):
        envelope = shape[:, :1]
        native_bulk = np.log(mass[:, None]) - envelope
        occupancy = shape[:, 1:5] - envelope
        aspect = shape[:, 5:7] - shape[:, -1:]
        return np.concatenate((native_bulk, occupancy, aspect), axis=1)
    real_density = np.log(weight_train / data.targets[data.train, 0])
    a, b = features(train, weight_train), features(held, weight_held)
    x0, scale = np.median(a, axis=0), np.std(a, axis=0).clip(.08)
    def design(matrix):
        return np.column_stack((np.ones(len(matrix)), ((matrix - x0) / scale).clip(-5., 5.)))
    x, q = design(a), design(b)
    ridge = np.diag(np.r_[.0001, np.full(x.shape[1]-1, .10 * len(x))])
    w = np.ones(len(x))
    for _ in range(5):
        coeff = np.linalg.solve((x.T*w)@x + ridge, (x.T*w)@real_density)
        w = 1. / np.maximum(1., abs(x @ coeff - real_density)/.25)
    return weight_held / np.exp(np.clip(q @ coeff, -4., 3.))


def scan_experiment(data, train, held, weights, gap_group):
    fit_y = data.targets[data.train, 0].astype(np.float64)
    h_y = data.targets[data.val, 0].astype(np.float64)
    scans = {}
    for band, name in enumerate(BANDS):
        for method in ('outer', 'filled', 'shuffled', 'axes'):
            _, estimated = cal(train[:, band], held[:, band], fit_y, data.classes[data.train], method)
            scans[name+'-'+method] = np.exp(estimated.clip(-5., 9.3))
        scans[name+'-mass-scan-density'] = scan_density(data, train[:, band], held[:, band], *weights)
    scans.update(majority_density(data, *weights))
    base = scans['1024-release-outer']
    groups = {'all': np.ones(len(data.val), bool), 'high_gap': gap_group,
              'low_gap': ~gap_group, 'large_food': h_y >= np.quantile(fit_y, .75)}
    cases = {name: {group: measure_delta(data, value, base, choose) for group, choose in groups.items()}
             for name, value in scans.items()}
    paired_density = {}
    for method in ('outer', 'filled', 'shuffled', 'axes'):
        dense = scans['4096-release-'+method]
        sparse = scans['1024-release-'+method]
        subset = scans['1024-from-4096-'+method]
        paired_density[method] = {'dense_vs_release': measure_delta(data, dense, sparse, groups['all']),
                                  'dense_vs_its_subset': measure_delta(data, dense, subset, groups['all']),
                                  'dense_vs_release_high_gap': measure_delta(data, dense, sparse, gap_group)}
    occupied = scans['4096-release-filled']
    calib = np.c_[(held[:, 2, 0] - held[:, 0, 0]), (held[:, 2, 4] - held[:, 2, 0])]
    order = np.argsort((abs(occupied-h_y) - abs(scans['1024-release-filled']-h_y)))
    examples = [{'food': data.objects[data.val[i]]['object_id'], 'truth_ml': float(h_y[i]),
                 'scan_1024_ml': float(scans['1024-release-filled'][i]), 'scan_4096_ml': float(occupied[i]),
                 'box_log_volume_difference': float(calib[i, 0]), 'dense_shell_log_fraction': float(calib[i, 1])}
                for i in np.r_[order[:4], order[-4:]]]
    return cases, paired_density, examples


def run():
    data = Development.load(PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    geom = np.full((len(data.objects), len(BANDS), len(GEOMETRY)), np.nan)
    train, qtrain, train_files, fit_mass = geometry(data, data.train)
    geom[data.train] = train
    path = OUTPUT/'train-geometry.npz'
    np.savez_compressed(path, ids=data.train, columns=GEOMETRY, bands=BANDS, geometry=train, quality=qtrain)
    atomic_json(OUTPUT/'train-geometry-files.json', {'sources': train_files, 'data_sha256': sha256(path)})
    print('Read 456 native point-cloud pairs', flush=True)
    visual, outline, vsha = shell.bank.rgb_inputs(data)
    depth, dsha = shell.bank.checked_moge(shell.DENSE, data, shell.WEIGHT_SHA256)
    banks = visual, outline, depth
    garchive = shell.OUTPUT.parent/'portionnet-local-patch-gallery-guard-v1'
    source = garchive/'training-oof.npz'
    if read_json(garchive/'training-lock.json')['training_oof_sha256'] != sha256(source):
        raise ValueError('Strong out-of-fold reference changed.')
    with np.load(source) as z:
        np.testing.assert_array_equal(z['ids'], data.train)
        base, slots = z['base'][..., 0], z['slots']
    cache = data.rgb_cache()
    train_gap = np.array([[gaps.visible(cache[j]) for j in data.view_indices[i]] for i in data.train])
    quantile = float(np.median(np.median(train_gap, axis=1)))
    truth = data.targets[data.train, 0, None]
    contrasts = (('1024-filled', '4096-filled'), ('4096-outer', '4096-filled'),
                 ('1024-filled', '4096-fixed'), ('1024-filled', '4096-axes'))
    values = {}
    tests = {}
    for seed in (7, 53):
        oof = {k: np.full(slots.shape, np.nan) for k in PHOTOS}
        thresholds = np.zeros((len(data.train), 1))
        groups = []
        for fit, held in data.folds(seed):
            f, h = (np.searchsorted(data.train, i) for i in (fit, held))
            observed = predict(data, banks, geom, fit, held)
            for k in PHOTOS:
                oof[k][h] = observed[k][np.arange(len(h))[:, None], slots[h]]
            thresholds[h] = np.median(np.median(train_gap[f], axis=1))
            groups.append(h)
        if any(not np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Missing an RGB fold.')
        values[seed] = oof
        gaps_only = np.take_along_axis(train_gap, slots, axis=1) >= thresholds
        for names, strength, scope in product(contrasts, (.125, .375, .75, 1.), ('all', 'high_gap')):
            select = np.ones_like(gaps_only) if scope == 'all' else gaps_only
            forecast = postprocess(oof, base, *names, strength, select)
            delta = np.abs(forecast - truth) - np.abs(base - truth)
            change = [float(delta[h].mean()) for h in groups]
            tests.setdefault((*names, strength, scope), []).append({'folds': change, 'mean_ml': float(delta.mean()),
                    'mape_pp': float((100.*delta/truth).mean()),
                    'p75_ml': float(delta[truth[:, 0]>=np.quantile(truth, .75)].mean())})
        print('Five RGB folds finished', seed, flush=True)
    trials = sorted(({'rule': rule, 'repeats': details, 'mean_ml': float(np.mean([z['mean_ml'] for z in details])),
                       'passed': all(z['mean_ml'] < 0 and z['mape_pp'] <= .05 and z['p75_ml'] <= .05
                                     and sum(v < 0 for v in z['folds']) >= 4 for z in details)}
                      for rule, details in tests.items()), key=lambda x:x['mean_ml'])
    screen = {'locked': next((t for t in trials if t['passed']), None), 'best-training': trials[0]}
    lock = OUTPUT/'training-lock.json'
    oof_out = OUTPUT/'training-oof.npz'
    np.savez_compressed(oof_out, ids=data.train, slots=slots, base=base, **values[7])
    atomic_json(lock, {'source_sha256': sha256(__file__), 'dataset': data.fingerprint, 'geometry_sha256': sha256(path),
                'geometry_files_sha256': sha256(OUTPUT/'train-geometry-files.json'), 'baseline_oof_sha256': sha256(source),
                'visual_sha256': vsha, 'depth_sha256': dsha['features_sha256'], 'trials': trials, 'choices': screen,
                'gap_threshold': quantile, 'training_oof_sha256': sha256(oof_out), 'development_evaluations': 0,
                'historical_test_evaluations': 0})
    # RGB inference does not read any of the development scan or weight values.
    raw = predict(data, banks, geom, data.train, data.val)
    incumbent_file = incumbent.OUTPUT/'locked-predictions.csv'
    if read_json(incumbent.OUTPUT/'results.json')['results']['locked']['ledger_sha256'] != sha256(incumbent_file):
        raise ValueError('Development RGB reference changed.')
    base_rgb = open_ledger(incumbent_file, data)
    dev_gap = np.array([[gaps.visible(cache[j]) for j in data.view_indices[i]] for i in data.val])
    high_group = np.median(dev_gap, axis=1) >= quantile
    result = {}
    for name, chosen in screen.items():
        outcome = base_rgb.copy()
        if chosen:
            a, b, power, group = chosen['rule']
            active = dev_gap >= quantile if group == 'high_gap' else np.ones_like(dev_gap, dtype=bool)
            outcome[..., 0] = postprocess(raw, base_rgb[..., 0], a, b, power, active)
        target = OUTPUT/(name+'-predictions.csv')
        save_predictions(target, data, outcome, data.val)
        np.testing.assert_array_equal(open_ledger(target, data), outcome)
        result[name] = {'metrics': metrics(data, outcome, data.val), 'paired': paired(data, base_rgb, outcome),
                        'ledger_sha256': sha256(target)}
    held, qheld, files, mass = geometry(data, data.val)
    atomic_json(OUTPUT/'development-geometry-files.json', {'sources': files})
    path = OUTPUT/'development-diagnostic.npz'
    np.savez_compressed(path, ids=data.val, geometry=held, quality=qheld, high_gap=high_group, **raw)
    all_quality = np.concatenate((qtrain, qheld))
    quality_metrics = dict(zip(
        ('full_short_dense_sparse', 'full_mid_dense_sparse', 'full_long_dense_sparse',
         'central_short_dense_sparse', 'central_mid_dense_sparse', 'central_long_dense_sparse',
         'sparse_to_dense_median_per_long', 'sparse_to_dense_p95_per_long', 'dense_to_sparse_p95_per_long',
         'fraction_identical_vertex', 'convex_volume_dense_sparse', 'native_axis_bbox_over_short_ratio',
         'dense_auto_wide_shell_over_sparse', 'sparse_to_dense_p95_per_short', 'dense_to_sparse_p95_per_short'),
        np.quantile(all_quality, (.05, .50, .95), axis=0).T.tolist(), strict=True))
    scan_results, scan_pair, examples = scan_experiment(data, train, held, (fit_mass, mass), high_group)
    actual = data.targets[data.val, 0, None]
    rgb_result = {name: {'all_ml': float(abs(value-actual).mean()),
                         'high_gap_ml': float(abs(value[high_group]-actual[high_group]).mean()),
                         'low_gap_ml': float(abs(value[~high_group]-actual[~high_group]).mean())}
                  for name, value in raw.items()}
    final = {'lock_sha256': sha256(lock), 'native_unit_diagnostics_p05_median_p95': quality_metrics,
             'sparse_files': len(train_files)+len(files), 'dense_files': len(train_files)+len(files),
             'scan_input_diagnostics': scan_results, 'compare_sampling_density': scan_pair, 'examples': examples,
             'photo_matched_readout': rgb_result, 'development': result, 'historical_test_evaluations': 0,
             'photo_inference_count': 1, 'development_diagnostic_sha256': sha256(path)}
    atomic_json(OUTPUT/'results.json', final)
    print('Dense clouds', quality_metrics, 'RGB', result, flush=True)


if __name__ == '__main__':
    run()
