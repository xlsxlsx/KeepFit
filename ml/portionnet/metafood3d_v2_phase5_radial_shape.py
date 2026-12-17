"""Reconstruct closed radial support from one RGB and calibrate its metric volume."""

import argparse

import numpy as np
from scipy.spatial import ConvexHull

from . import metafood3d_v2_phase4_shape as points
from . import metafood3d_v2_phase5_unidepth_reference as latest
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-phase5-radial-shape-v1'
ARMS = ('direct', 'scalar-hull', 'radial-closure', 'radial-appearance')
STRENGTHS = (0., .125, .25, .5, .75, 1.)
RAYS = 162


def ray_directions():
    i = np.arange(RAYS, dtype=np.float64)
    z = 1. - 2. * ((i + .5) / RAYS)
    phi = i * np.pi * (3. - np.sqrt(5.))
    r = np.sqrt(1. - z * z)
    return np.column_stack((r * np.cos(phi), r * np.sin(phi), z))


def shape_supervision(data):
    path = data.root / 'geometry.npz'
    digest = sha256(path)
    if digest != read_json(data.root / 'dataset.json')['cache_sha256'][path.name]:
        raise ValueError('Original geometry labels changed.')
    global_ids = data.view_indices[data.train, 0] // VIEWS
    directions = ray_directions()
    with np.load(path, allow_pickle=False) as bank:
        owners, span = bank['points'][global_ids].astype(np.float64), bank['extents'][global_ids].astype(np.float64)
    n = len(data.train)
    shape = np.empty((n, RAYS))
    linear, true_hull, integral = np.empty(n), np.empty(n), np.empty(n)
    for i, (raw, physical_span) in enumerate(zip(owners, span, strict=True)):
        scale = np.median(physical_span / np.ptp(raw, axis=0))
        centered = scale * (raw - raw.mean(0))
        _, axes = np.linalg.eigh(centered.T @ centered)
        canonical = (centered @ axes)[:, ::-1]
        envelope = ConvexHull(canonical)
        longest = np.ptp(canonical[:, 0])
        linear[i] = np.log(longest)
        true_hull[i] = np.log(envelope.volume)
        ns, offsets = envelope.equations[:, :3], envelope.equations[:, 3]
        # Average equivalent sign conventions in volume space to avoid ambiguous PCA-axis signs.
        signs = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        probe = np.asarray(signs)[:, None] * directions
        project = probe.reshape(-1, 3) @ ns.T
        distances = np.divide(-offsets, project, out=np.full_like(project, np.inf), where=project > 1.e-8)
        radial = distances.min(1).reshape(len(signs), RAYS)
        radial_cube = np.mean((radial / longest) ** 3, axis=0)
        shape[i] = np.log(radial_cube.clip(1.e-8))
        integral[i] = np.log(4. * np.pi / 3. * radial_cube.mean()) + 3. * linear[i]
    approximation = np.abs(np.exp(integral - true_hull) - 1.)
    if not np.isfinite(shape).all() or np.quantile(approximation, .95) > .10:
        raise ValueError('The radial integral failed to reproduce measured training convex hulls within stated tolerance.')
    return (shape, linear, true_hull), {'cloud_sha256': digest, 'rays': RAYS, 'train_objects': n,
                                      'relative_integral_drifts_p50_p95_max': np.quantile(approximation, (.50, .95, 1.)).tolist()}


def predict(data, bank, target, fit, query):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Known cloud geometry can only label a fitting specimen.')
    rgb, outline, geo = bank
    ordinal = np.searchsorted(data.train, fit)
    radial, scale, hull = (x[ordinal] for x in target)
    volume = np.log(data.targets[fit, 0].astype(np.float64))
    visual = common.visual_kernel(rgb, fit, query)
    silhouette = common.physical_kernel(outline, fit, query)
    depth = common.physical_kernel(geo, fit, query)
    relative = common.physical_kernel(points.shape_inputs(geo), fit, query)
    fit_shape = tuple(a + .65 * b for a, b in zip(silhouette, depth, strict=True))
    combined = tuple(a + .4 * b + common.GEO_WEIGHT * c for a, b, c in zip(visual, silhouette, depth, strict=True))
    cue = tuple(a + .30 * b for a, b in zip(visual, relative, strict=True))
    physical = common.readout(*fit_shape, np.column_stack((scale, hull)))[0]
    hull_residual = common.readout(*cue, volume - hull)[0]
    direct = common.readout(*combined, volume)[0]
    all_models = {'direct': direct, 'scalar-hull': physical[:, 1] + hull_residual}
    for key, weight in (('radial-closure', 0.), ('radial-appearance', .35)):
        profile_kernel = tuple(a + weight * b for a, b in zip(relative, visual, strict=True))
        raw = common.readout(*profile_kernel, radial)[0]
        # Integrate the reconstructed watertight radial support in its predicted physical scale.
        volume_shell = 3. * physical[:, 0] + np.log(4. * np.pi / 3. * np.exp(raw.clip(-16., 2.)).mean(1))
        all_models[key] = volume_shell + hull_residual
    return {k: np.exp(v.clip(-5., 9.3)).reshape(len(query), VIEWS) for k, v in all_models.items()}


def screen(data, values, strong, exact_slots):
    truth = data.targets[data.train, 0, None]
    folds = [np.searchsorted(data.train, q) for _, q in data.folds(common.SEED)]
    idx = np.arange(len(exact_slots))[:, None], exact_slots
    choices = []
    for arm in ARMS[2:]:
        for control in ARMS[:2]:
            a, b = (values[k] for k in (control, arm))
            for w in STRENGTHS:
                refs = {'matched': (a, a, b), 'strong': (strong, a, b), 'exact': (strong[idx], a[idx], b[idx])}
                evidence = {}
                for name, (base, x, z) in refs.items():
                    new = common.transfer(base, x, z, w) if w else base
                    change = (np.abs(new - truth) - np.abs(base - truth)).mean(1)
                    by_fold = [float(change[f].mean()) for f in folds]
                    evidence[name] = {'delta': float(change.mean()), 'folds': by_fold, 'wins': sum(x < 0 for x in by_fold)}
                eligible = not w or all(r['delta'] < 0 and r['wins'] >= 4 for r in evidence.values())
                choices.append({'arm': arm, 'control': control, 'strength': w, 'eligible': eligible, 'evidence': evidence,
                                'worst': max(r['delta'] for r in evidence.values())})
    return min((x for x in choices if x['eligible']), key=lambda x: x['worst']), choices


def run(args):
    data = Development.load(common.PREPARED)
    rgb, outline, proof = common.rgb_inputs(data)
    geometry, info = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = rgb, outline, geometry
    strong, slots, _ = latest.updated_reference(data)
    targets, target_note = shape_supervision(data)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
            'source_sha256': sha256(__file__), 'anchor_sha256': sha256(latest.ANCHOR), 'geometry_targets': target_note,
            'dino_sha256': proof, 'moge_sha256': info['features_sha256'], 'outline_sha256': sha256(common.FOREGROUND)}
    protocol, lock_path, archive = (output / k for k in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    if args.stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        atomic_json(protocol, plan)
        panel = {mode: np.full((len(data.train), VIEWS), np.nan) for mode in ARMS}
        partitions = []
        for fit, held in data.folds(common.SEED):
            for k, guess in predict(data, bank, targets, fit, held).items():
                panel[k][np.searchsorted(data.train, held)] = guess
            partitions.append({'fit': fit.tolist(), 'held': held.tolist()})
            print(f'Radial shape fold {len(partitions)}/5.', flush=True)
        if not all(np.isfinite(p).all() for p in panel.values()):
            raise ValueError('Original folds did not completely score all training RGBs.')
        selected, grid = screen(data, panel, strong[..., 0], slots)
        np.savez_compressed(archive, ids=data.train, frames=data.view_indices[data.train], **panel)
        mae = {k: float(np.abs(x - data.targets[data.train, 0, None]).mean()) for k, x in panel.items()}
        atomic_json(lock_path, {'plan_sha256': sha256(protocol), 'oof_sha256': sha256(archive), 'selected': selected,
                               'grid': grid, 'folds': partitions, 'training_mae_ml': mae, 'development_evaluations': 0,
                               'test_evaluations': 0})
        print(mae, selected, flush=True)
        return

    locked = read_json(lock_path)
    if read_json(protocol) != plan or locked['plan_sha256'] != sha256(protocol) or locked['oof_sha256'] != sha256(archive):
        raise ValueError('The training-only radial shape recipe changed.')
    rule = locked['selected']
    if not rule['strength']:
        print('Training selected zero radial shape correction.', flush=True)
        return
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    forecast = predict(data, bank, targets, data.train, data.val)
    base = open_ledger(latest.ANCHOR, data)
    result = base.copy()
    result[..., 0] = common.transfer(base[..., 0], forecast[rule['control']], forecast[rule['arm']], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, result, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), result)
    stats = {'baseline': metrics(data, base, data.val), 'candidate': metrics(data, result, data.val),
             'paired': paired(data, base, result), 'ledger_sha256': sha256(ledger), 'training_lock_sha256': sha256(lock_path),
             'test_evaluations': 0, 'development_evaluations': 1}
    atomic_json(result_path, stats)
    print(f"Locked radial shape composite {stats['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'evaluate'))
    p.add_argument('--output', type=type(OUTPUT), default=OUTPUT)
    run(p.parse_args())
