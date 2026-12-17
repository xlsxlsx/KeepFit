"""Test UniDepth replacement using only the existing inference feature streams."""

import argparse
from pathlib import Path

import numpy as np

from . import metafood3d_v2_phase5_unidepth as teacher
from . import metafood3d_v2_phase5_unidepth_reference as incumbent
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = teacher.common.ROOT / 'metafood3d-v2-phase6-simplify-v1'
PENALTIES = (.1, 1.)
STRENGTHS = (.25, .5, 1., 2.)
TEACHER_STRENGTH = .0625


def image_kernel(fitted, held, visual):
    fit_rgb, *fit_geometry = fitted
    held_rgb, *held_geometry = held
    shape = held_geometry[0].shape[:2]
    gram = np.zeros((fit_geometry[0].shape[0] * fit_geometry[0].shape[1],) * 2)
    cross = np.zeros((shape[0] * shape[1], len(gram)))

    def descriptors(features):
        return features.reshape(-1, features.shape[-1]).astype(np.float64)

    for fit, query in zip(fit_geometry, held_geometry, strict=True):
        x, y = descriptors(fit), descriptors(query)
        low, center, high = np.quantile(x, (.05, .5, .95), axis=0)
        scale = ((high - low) / 3.2897).clip(.025)
        x, y = ((x - center) / scale).clip(-5., 5.), ((y - center) / scale).clip(-5., 5.)

        def similarity(a, b):
            dot = a @ b.T / a.shape[1]
            distance = (np.square(a).mean(1, keepdims=True) + np.square(b).mean(1) - 2 * dot).clip(0.)
            return (.25 * dot + np.exp(-.65 * distance)) / len(fit_geometry)

        gram += similarity(x, x)
        cross += similarity(y, x)
    if visual:
        for fit, query, weight in zip(fit_rgb, held_rgb, (.50, .25, .25), strict=True):
            x, y = descriptors(fit), descriptors(query)
            center = x.mean(0)
            x, y = teacher.common.unit(x - center), teacher.common.unit(y - center)
            g, c = x @ x.T, y @ x.T
            gram += weight * (g + np.exp(3. * (g - 1.)))
            cross += weight * (c + np.exp(3. * (c - 1.)))
    return gram, cross


def fit_kernel(gram, cross, target, penalty):
    center = target.mean(0)
    normal = gram.copy()
    normal.flat[::len(normal) + 1] += penalty
    return cross @ np.linalg.solve(normal, target - center) + center


def first_four(bank, objects, slots, depth):
    rgb, outline, geometry = bank
    index = objects[:, None], slots
    return [x[index] for x in rgb], outline[index], geometry[index], depth


def volume_kernels(known, query):
    rgb, *numeric = known
    held_rgb, *held_numeric = query
    gram, cross = teacher.surface.visual_kernel(rgb, held_rgb)
    for fit, held, weight in zip(numeric, held_numeric, (.4, .3, .25), strict=True):
        x, y = teacher.kernels.numeric_kernel(fit, held)
        gram, cross = gram + weight * x, cross + weight * y
    return gram, cross


def volume_shift(gram, cross, fitted, held, target):
    geo, query_geo = teacher.kernels.numeric_kernel(fitted, held)
    matched = teacher.common.readout(gram, cross, target)[0]
    enhanced = teacher.common.readout(gram + .3 * geo, cross + .3 * query_geo, target)[0]
    shift = (enhanced.clip(0., 9.3) - matched.clip(0., 9.3)).reshape(held.shape[:2]).clip(-.5, .5)
    return np.where(held[..., -1] > 0., shift, 0.)


def teaching_shifts(data, source, slots, bank, depth_cache, measured, fold_ids, fit):
    """Build student targets with a teacher refitted without the outer held specimens."""
    values = np.full((*slots.shape,), np.nan)
    for _, held_fold in fold_ids:
        held = np.intersect1d(fit, held_fold)
        if len(held) == 0:
            continue
        known = np.setdiff1d(fit, held)
        a, b = (np.searchsorted(source, ids) for ids in (known, held))
        training = first_four(bank, known, slots[a], depth_cache[a])
        query = first_four(bank, held, slots[b], depth_cache[b])
        gram, cross = volume_kernels(training, query)
        values[b] = volume_shift(gram, cross, measured[a], measured[b], np.log1p(data.targets[known, 0].astype(np.float64)))
    return values[np.searchsorted(source, fit)]


def student_arms(data, fit, known, query, measured, shift, specs):
    columns = len(teacher.FIELDS)
    targets = np.column_stack((measured.reshape(-1, columns), shift.ravel()))
    low, high = np.quantile(targets[:, :columns], (.01, .99), axis=0)
    y = np.log1p(data.targets[fit, 0].astype(np.float64))
    gram, cross = volume_kernels(known, query)
    image_grams = {visual: image_kernel(known, query, visual) for visual in {spec[1] for spec in specs}}
    shape = query[1].shape[:2]
    for kind, visual, penalty in specs:
        estimate = fit_kernel(*image_grams[visual], targets, penalty)
        if kind == 'delta':
            result = estimate[:, -1].reshape(shape).clip(-.5, .5)
        else:
            geometry = estimate[:, :columns].clip(low, high).reshape(*shape, columns)
            result = volume_shift(gram, cross, measured, geometry, y)
        yield (kind, visual, penalty), result


def adjust(base, shift, strength):
    return np.maximum(0., np.expm1(np.log1p(base) + strength * TEACHER_STRENGTH * shift))


def choose(arms, original, exact, truth, groups):
    exact_abs_error = np.abs(exact - truth)
    prior_abs_error = np.abs(original - truth)
    records = []
    for spec, shift in arms.items():
        for strength in STRENGTHS:
            predicted = adjust(original, shift, strength)
            error = np.abs(predicted - truth)
            delta = (error - prior_abs_error).mean(1)
            fold_deltas = [float(delta[g].mean()) for g in groups]
            records.append({'spec': list(spec), 'strength': strength, 'mae': float(error.mean()),
                            'against_no_unidepth_ml': float(delta.mean()), 'fold_deltas_ml': fold_deltas,
                            'wins': sum(x < 0. for x in fold_deltas),
                            'against_unidepth_ml': float((error - exact_abs_error).mean()),
                            'teacher_imitation_mae_ml': float(np.abs(predicted - exact).mean())})
    eligible = [r for r in records if r['wins'] >= 4 and r['against_unidepth_ml'] <= 0.]
    order = lambda r: (r['mae'], r['teacher_imitation_mae_ml'])
    best = min(eligible or records, key=order)
    best_imitation = min(records, key=lambda r: r['teacher_imitation_mae_ml'])
    return {'choice': best, 'passes_training_gate': bool(eligible), 'best_imitation': best_imitation, 'trials': records,
            'unidepth_mae_ml': float(exact_abs_error.mean()), 'no_unidepth_mae_ml': float(prior_abs_error.mean())}


def read_sources(data):
    raw_path = teacher.OUTPUT / 'unidepth-train.npz'
    teacher_lock = read_json(teacher.OUTPUT / 'training-lock.json')
    exact, slots, _ = incumbent.updated_reference(data)
    if sha256(raw_path) != teacher_lock['feature_sha256']:
        raise ValueError('Training UniDepth features changed.')
    selected = teacher_lock['choices'][0]
    if selected['arm'] != 'confidence' or selected['strength'] != TEACHER_STRENGTH:
        raise ValueError('Teacher volume descriptor or strength changed.')
    rows = data.train[:, None], slots
    with np.load(raw_path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['frames'], data.view_indices[rows])
        measured = archive['values']
    prior, prior_slots, _ = teacher.current.updated_reference(data)
    np.testing.assert_array_equal(prior_slots, slots)
    rgb, outline, rgb_stamp = teacher.common.rgb_inputs(data)
    moge, moge_stamp = teacher.common.checked_moge(teacher.dense.DENSE, data, teacher.dense.WEIGHT_SHA256)
    depth, depth_stamp = teacher.depthpro.read_features(data, 'train', data.train, slots)
    index = np.arange(len(data.train))[:, None], slots, 0
    evidence = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'seed': teacher.common.SEED,
                'unidepth_train_descriptor_sha256': sha256(raw_path), 'checkpoint_used_at_query': False,
                'dino_sha256': rgb_stamp, 'moge_sha256': moge_stamp['features_sha256'],
                'depthpro_train_sha256': depth_stamp['archive_sha256'], 'outline_sha256': sha256(teacher.common.FOREGROUND)}
    return slots, (rgb, outline, moge), depth, measured, prior[index], exact[index], evidence


def run(args):
    data = Development.load(teacher.common.PREPARED)
    slots, bank, depth, measured, original, exact, evidence = read_sources(data)
    folds = data.folds(teacher.common.SEED)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    plan_path, lock_path, held_path = (output / name for name in ('plan.json', 'training-lock.json', 'training-oof.npz'))
    specs = [(kind, visual, penalty) for kind in ('delta', 'descriptor') for visual in (False, True) for penalty in PENALTIES]
    plan = {**evidence, 'specs': [list(x) for x in specs], 'strengths': list(STRENGTHS),
            'selection': 'minimum training volume MAE among options with at least four wins over no UniDepth and no increase over UniDepth, else exploratory winner',
            'students': 'same-RGB geometry and optional DINO regressions to teacher descriptors or fully nested OOF log shifts',
            'training_images': int(slots.size), 'test_evaluations': 0}
    if args.stage == 'train':
        if lock_path.exists():
            raise FileExistsError(lock_path)
        atomic_json(plan_path, plan)
        arms = {spec: np.full(slots.shape, np.nan) for spec in specs}
        groups = []
        for n, (fit, held) in enumerate(folds, 1):
            a, b = (np.searchsorted(data.train, ids) for ids in (fit, held))
            groups.append(b)
            known = first_four(bank, fit, slots[a], depth[a])
            query = first_four(bank, held, slots[b], depth[b])
            shift = teaching_shifts(data, data.train, slots, bank, depth, measured, folds, fit)
            for spec, estimate in student_arms(data, fit, known, query, measured[a], shift, specs):
                arms[spec][b] = estimate
            print(f'UniDepth replacement completed training fold {n}/5.', flush=True)
        if not all(np.isfinite(values).all() for values in arms.values()):
            raise ValueError('Missing training fold outputs.')
        result = choose(arms, original, exact, data.targets[data.train, None, 0], groups)
        np.savez_compressed(held_path, ids=data.train, slots=slots, shifts=np.stack(list(arms.values())))
        atomic_json(lock_path, {**result, 'plan_sha256': sha256(plan_path), 'oof_sha256': sha256(held_path),
                                'development_evaluations': 0, 'test_evaluations': 0})
        print({k: v for k, v in result.items() if k != 'trials'}, flush=True)
        return

    lock = read_json(lock_path)
    result_path = output / 'results.json'
    if result_path.exists():
        raise FileExistsError(result_path)
    if read_json(plan_path) != plan or lock['plan_sha256'] != sha256(plan_path) or lock['oof_sha256'] != sha256(held_path):
        raise ValueError('Training plan or lock changed.')
    choice = lock['choice']
    spec = tuple(choice['spec'])
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    dev_depth, stamp = teacher.depthpro.read_features(data, 'dev', data.val, dev_slots)
    known = first_four(bank, data.train, slots, depth)
    query = first_four(bank, data.val, dev_slots, dev_depth)
    shift = teaching_shifts(data, data.train, slots, bank, depth, measured, folds, data.train)
    _, estimate = next(student_arms(data, data.train, known, query, measured, shift, [spec]))
    candidate = open_ledger(teacher.current.ANCHOR, data)
    phase4 = metrics(data, candidate, data.val)
    candidate[..., 0] = adjust(candidate[..., 0], estimate, choice['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, candidate, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), candidate)
    current = open_ledger(incumbent.ANCHOR, data)
    np.testing.assert_array_equal(current[..., 1], candidate[..., 1])
    scores = {'no_unidepth': phase4, 'unidepth': metrics(data, current, data.val),
              'student': metrics(data, candidate, data.val), 'paired': paired(data, current, candidate)}
    atomic_json(result_path, {**scores, 'training_lock_sha256': sha256(lock_path), 'ledger_sha256': sha256(ledger),
                              'depthpro_development_sha256': stamp['archive_sha256'],
                              'passes_training_gate': lock['passes_training_gate'], 'development_evaluations': 1,
                              'test_evaluations': 0, 'images_per_prediction': 1})
    print(scores, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
