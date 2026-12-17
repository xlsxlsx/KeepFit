"""Compare geometry-only and paired RGB-plus-geometry updates to virtual size support."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_seed7_mesh_virtual as virtual
from . import metafood3d_v2_seed7_moge_capacity as common
from . import metafood3d_v2_seed7_moge3_dense_compare as comparison
from . import metafood3d_v2_seed7_paired_rgb_features as extraction
from . import metafood3d_v2_seed7_strong_geometry_gate as strong
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = common.ROOT / 'metafood3d-v2-seed7-paired-rgb-compare-v1'
ANCHOR = virtual.OUTPUT / 'locked-virtual-transfer.csv'
MATCHED = 'virtual-scale'
VARIANTS = {'rgb-half': .5, 'rgb-full': 1.}
GROUPS = ('crop', 'full', 'parts')
RGB_WEIGHTS = (.5, .25, .25)
FOLD_WINS = 4


def load_movements(data, folder, ids, scales, geometry_stamp, rgb_hash):
    path = folder / 'paired-rgb.npz'
    protocol = folder / 'protocol.json'
    summary = read_json(folder / 'summary.json')
    spec = read_json(protocol)
    if (summary['sha256'] != sha256(path) or summary['protocol_sha256'] != sha256(protocol)
            or spec['dataset'] != data.fingerprint or spec['seed'] != common.SEED or spec['test_evaluations'] != 0
            or spec['original_development_images_consumed'] != 0 or spec['images_per_prediction'] != 1
            or spec['source_sha256'] != sha256(Path(extraction.__file__))
            or spec['original_embeddings_sha256'] != rgb_hash or spec['original_embeddings_protocol']['dataset'] != data.fingerprint
            or spec['checkpoint_sha256'] != extraction.original.HF_SHA
            or spec['mesh_geometry_sha256'] != geometry_stamp['archive_sha256']
            or spec['render_manifest_sha256'] != geometry_stamp['render_manifest_sha256']
            or spec['review_sha256'] != geometry_stamp['review_sha256']
            or spec['render_sha256'] != geometry_stamp['source_render_sha256']
            or not np.array_equal(spec['object_ids'], ids)):
        raise ValueError('Paired RGB and MoGe geometry must describe the same verified training RGB images.')
    with np.load(path, allow_pickle=False) as archive:
        actual = archive['scales']
        if (not np.array_equal(archive['ids'], ids) or not np.array_equal(actual[actual != 1.], scales)
                or (actual == 1.).sum() != 1 or not np.array_equal(archive['angles'], spec['angles_deg'])):
            raise ValueError('Scale or camera-angle identities differ from the geometry archive.')
        center = np.flatnonzero(actual == 1.)[0]
        movements = []
        for name in GROUPS:
            arr = archive[name]
            if arr.shape != (138, 3, 8, 1024) or not np.isfinite(arr).all():
                raise ValueError('A frozen DINOv2-L paired channel is missing in the verified dataset.')
            # Subtract the same camera angle at 1x before taking the median; never pair across angles.
            movements.append(np.median(arr[:, actual != 1.] - arr[:, center:center + 1], axis=2))
    return movements, {'manifest': spec, 'summary': summary}


def rgb_kernel(left, right):
    con = left @ right.T
    return con + np.exp(3. * (con - 1.))


def moved_visual(rgb, movements, fit, held, available, template, factor):
    gram, query = 0., 0.
    for vectors, change, weight in zip(rgb, movements, RGB_WEIGHTS, strict=True):
        center = vectors[fit].mean((0, 1))
        original = vectors[fit].mean(1) - center
        delta = change[available].reshape(len(template), -1)
        expanded = common.unit(np.concatenate((original, original[template] + factor * delta)))
        selected = common.unit(vectors[held].reshape(len(held) * VIEWS, -1) - center)
        gram += weight * rgb_kernel(expanded, expanded)
        query += weight * rgb_kernel(selected, expanded)
    return gram, query


def predict(data, rgb, outline, geometry, ids, scales, movement, rotations, fit, query, labels):
    controls, proof = virtual.predict(data, rgb, outline, geometry, ids, scales, movement, fit, query, labels)
    p = np.isin(ids, fit)
    owners = ids[p]
    if np.intersect1d(owners, query).size or not np.array_equal(fit[np.searchsorted(fit, owners)], owners):
        raise ValueError('Synthetic patches must follow their original training specimens.')
    template = np.searchsorted(fit, owners).repeat(len(scales))
    keep = np.r_[np.arange(len(fit)), template]
    outline_fit, outline_query = common.physical_kernel(outline, fit, query)
    o_fit, o_query = .4 * outline_fit[np.ix_(keep, keep)], .4 * outline_query[:, keep]
    q = np.quantile(geometry[fit].reshape(-1, geometry.shape[-1]), (.05, .50, .95), axis=0).astype(np.float32)
    spread = ((q[2] - q[0]) / 3.2897).clip(.025)

    def normalize(a):
        return ((a - q[1]) / spread).clip(-5., 5.)

    unscaled = np.median(normalize(geometry[fit]), axis=1)
    synthetic = np.median(geometry[fit], axis=1)[template] + movement[p].reshape(len(template), -1)
    synthetic[:, :2] = synthetic[:, :2].clip(0., 1.)
    synthetic[:, 2:4] = synthetic[:, 2:4].clip(.001)
    support = np.concatenate((unscaled, normalize(synthetic)), axis=0)
    held_geometry = normalize(geometry[query]).reshape(len(query) * VIEWS, -1)
    g_fit = common.GEO_WEIGHT * virtual.geometry_kernel(support, support)
    g_query = common.GEO_WEIGHT * virtual.geometry_kernel(held_geometry, support)
    target = np.log1p(np.concatenate((labels[fit], labels[fit][template] * np.tile(scales ** 3, len(owners))[:, None])))
    weights = np.r_[np.ones(len(fit)), np.full(len(template), virtual.VIRTUAL_WEIGHT)]
    results = {key: controls[key] for key in (MATCHED, 'matched-weight')}
    for name, factor in VARIANTS.items():
        train, held = moved_visual(rgb, rotations, fit, query, p, template, factor)
        results[name] = virtual.estimate((train + o_fit) + g_fit, (held + o_query) + g_query,
                                         target, weights).reshape(len(query), VIEWS, 2)
    return results, proof


def select(data, oof, strong_anchor):
    base = oof[MATCHED]
    truth = data.targets[data.train].astype(np.float64)
    refs = {'matched-geometry': base, 'strong-rgb-with-geometry': strong_anchor}
    weights = [[], []]
    anchor_diffs = {}
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    for name in VARIANTS:
        for level in common.STRENGTHS:
            records = {}
            for key, before in refs.items():
                after = common.transfer(before, base, oof[name], level)
                change = np.abs(after - truth[:, None]).mean(1) - np.abs(before - truth[:, None]).mean(1)
                by_fold = np.stack([change[part].mean(0) for part in folds])
                records[key] = {'mean_mae_change': change.mean(0).tolist(), 'fold_mae_change': by_fold.tolist(),
                                'folds_improved': (by_fold < 0.).sum(0).tolist(),
                                'penalized_change': (change.mean(0) + .4 * by_fold.std(0)).tolist()}
            tag = f'{name}:{level:g}'
            anchor_diffs[tag] = records
            for i, trial in enumerate(weights):
                eligible = level == 0. or all(v['folds_improved'][i] >= FOLD_WINS for v in records.values())
                worst_change = max(v['penalized_change'][i] for v in records.values())
                trial.append({'arm': name, 'strength': float(level), 'eligible': bool(eligible),
                              'worst_penalized_mae_change': float(worst_change), 'evidence': tag})
    chosen = [min((row for row in values if row['eligible']), key=lambda row: row['worst_penalized_mae_change']) for values in weights]
    return chosen, weights, anchor_diffs


def run(args):
    data = Development.load(common.PREPARED)
    prior_lock_path = virtual.OUTPUT / 'training-lock.json'
    prior_oof_path = virtual.OUTPUT / 'training-oof.npz'
    lock = read_json(prior_lock_path)
    results = read_json(virtual.OUTPUT / 'results.json')
    if (lock['training_oof_sha256'] != sha256(prior_oof_path) or results['dataset'] != data.fingerprint
            or results['seed'] != common.SEED or results['test_evaluations'] != 0
            or results['training_lock_sha256'] != sha256(prior_lock_path)
            or results['candidates'][ANCHOR.stem]['ledger_sha256'] != sha256(ANCHOR)):
        raise ValueError('The previous geometry-only prediction and its seed-7 OOF protocol must be frozen.')
    ids, scales, movement, geometry_stamp = virtual.load(data, virtual.mesh.OUTPUT)
    rgb, outline, rgb_hash = common.rgb_inputs(data)
    geometry, stamp = common.checked_moge(comparison.DENSE, data, comparison.WEIGHT_SHA256)
    rotations, rgb_stamp = load_movements(data, args.features, ids, scales, geometry_stamp, rgb_hash)
    if stamp != lock['real_rgb_moge'] or rgb_hash != lock['dino_sha256']:
        raise ValueError('The RGB and geometry characteristics changed since the previous matched support readout.')
    crop, full, stronger = strong.matched_rgb(data)
    labels = np.zeros((len(data.objects), 2), dtype=np.float64)
    labels[data.train] = data.targets[data.train]
    args.output.mkdir(parents=True, exist_ok=False)
    shape = (len(data.train), VIEWS, 2)
    oof = {key: np.full(shape, np.nan) for key in (MATCHED, 'matched-weight', *VARIANTS)}
    strong_anchor = np.full(shape, np.nan)
    proof = []
    for fit, held in data.folds(common.SEED):
        pred, info = predict(data, rgb, outline, geometry, ids, scales, movement, rotations, fit, held, labels)
        slots = np.searchsorted(data.train, held)
        for name, values in pred.items():
            if np.isfinite(oof[name][slots]).any():
                raise ValueError('A held training object was scored on two folds.')
            oof[name][slots] = values
        folded, recipe = strong.train_rgb(data, crop, full, fit)
        train_strength = np.asarray(lock['oof_selected_strength'])
        strong_anchor[slots] = common.transfer(folded[held], pred['matched-weight'], pred[MATCHED], train_strength)
        proof.append({**info, 'strong_anchor': recipe})
        print(f'Paired geometry plus DINO training fold {len(proof)}/5.', flush=True)
    if not all(np.isfinite(x).all() for x in (*oof.values(), strong_anchor)):
        raise ValueError('The training OOF forecasts do not cover all original specimen views.')
    with np.load(prior_oof_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(data.train, saved['ids'])
        for name in (MATCHED, 'matched-weight'):
            np.testing.assert_allclose(oof[name], saved[name], atol=.001, rtol=2.e-6)
    choice, trials, changes = select(data, oof, strong_anchor)
    out = args.output
    output_archive = out / 'training-oof.npz'
    np.savez_compressed(output_archive, ids=data.train, strong_anchor=strong_anchor, **oof)
    protocol = {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1, 'test_evaluations': 0,
                'source_sha256': sha256(Path(__file__)), 'geometry_only_protocol_sha256': sha256(prior_lock_path),
                'anchor_sha256': sha256(ANCHOR), 'mesh_geometry_sha256': geometry_stamp['archive_sha256'],
                'paired_rgb_inputs': rgb_stamp, 'moGe3_dense_sha256': stamp['features_sha256'],
                'strong_archive': stronger, 'folds': proof, 'training_oof_sha256': sha256(output_archive),
                'minimum_improved_folds_per_anchor': FOLD_WINS, 'oof_choices': choice, 'candidate_weights': trials,
                'paired_oof_effects': changes, 'rgb_movement_factors': VARIANTS,
                'oof': {name: metrics(data, p, data.train) for name, p in oof.items()},
                'strong_oof': metrics(data, strong_anchor, data.train)}
    lock_path = out / 'training-lock.json'
    atomic_json(lock_path, protocol)
    dev, _ = predict(data, rgb, outline, geometry, ids, scales, movement, rotations, data.train, data.val, labels)
    path = virtual.OUTPUT / f'{MATCHED}.csv'
    if results['candidates'][MATCHED]['ledger_sha256'] != sha256(path):
        raise ValueError('The matched geometry-only development archive changed.')
    np.testing.assert_allclose(dev[MATCHED], open_ledger(path, data), rtol=2.e-6, atol=.001)
    anchor = open_ledger(ANCHOR, data)
    adjusted = anchor.copy()
    for i, recipe in enumerate(choice):
        if recipe['strength']:
            changed = common.transfer(anchor, dev[MATCHED], dev[recipe['arm']], recipe['strength'])
            adjusted[..., i] = changed[..., i]
    candidates = {'incumbent': (anchor, anchor), 'locked-rgb-geometry': (adjusted, anchor)}
    candidates.update({name: (quantity, dev[MATCHED]) for name, quantity in dev.items()})
    records = {}
    for name, (value, reference) in candidates.items():
        file = out / f'{name}.csv'
        save_predictions(file, data, value, data.val)
        measurement = metrics(data, value, data.val)
        records[name] = {'metrics': measurement, 'ledger_sha256': sha256(file), 'paired': paired(data, reference, value)}
        print(f'{name}: {measurement["selection_score"]:.8%}', flush=True)
    atomic_json(out / 'results.json', {'dataset': data.fingerprint, 'seed': common.SEED, 'images_per_prediction': 1,
                'test_evaluations': 0, 'training_lock_sha256': sha256(lock_path), 'choices': choice, 'candidates': records})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=extraction.OUTPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
