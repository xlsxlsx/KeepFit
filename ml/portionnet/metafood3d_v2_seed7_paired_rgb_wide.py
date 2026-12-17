"""Extend paired RGB and geometry scale support with actual 1.32x training renders."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from . import metafood3d_v2_moge3_mesh_wide as wide
from . import metafood3d_v2_seed7_mesh_wide_volume as verified_wide
from . import metafood3d_v2_seed7_paired_rgb_compare as prior
from . import metafood3d_v2_seed7_paired_rgb_features as encoder
from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


OUTPUT = prior.common.ROOT / 'metafood3d-v2-seed7-paired-rgb-wide-all-v1'
REFERENCE = prior.OUTPUT / 'locked-rgb-geometry.csv'
CONTROL, WIDER = 'matched-118', 'actual-132'
FOLD_WINS = 4
STABILITY = .40
STRENGTHS = prior.common.STRENGTHS
TRANSFER_GRID = STRENGTHS.tolist()


def load_sources(data):
    ideal = read_json(prior.OUTPUT / 'results.json')
    prior_lock_path = prior.OUTPUT / 'training-lock.json'
    old_oof_path = prior.OUTPUT / 'training-oof.npz'
    lock = read_json(prior_lock_path)
    prior_watch = read_json(prior.OUTPUT / 'verification.json')
    if (ideal['training_lock_sha256'] != sha256(prior_lock_path) or lock['training_oof_sha256'] != sha256(old_oof_path)
            or ideal['dataset'] != data.fingerprint or ideal['seed'] != encoder.SEED or ideal['test_evaluations'] != 0
            or ideal['candidates'][REFERENCE.stem]['ledger_sha256'] != sha256(REFERENCE)
            or not prior_watch['winning_transfer_exact_replay']
            or [(x['arm'], x['strength']) for x in ideal['choices']] != [('rgb-full', .125), ('rgb-full', .125)]):
        raise ValueError('The last paired RGB experiment or its verified incumbent differs from the original.')
    units, eligible, normalized_geometry, narrowed, geo_original, geo_wide = verified_wide.source_data(data, wide.OUTPUT)
    items, manifest, input_cert = wide.checked_renders(data)
    rgb, outline, rgb_hash = prior.common.rgb_inputs(data)
    baseline_geometry, geometry_stamp = prior.common.checked_moge(prior.comparison.DENSE, data, prior.comparison.WEIGHT_SHA256)
    if (list(eligible) != [item[0] for item in items] or len(items) != 135
            or not np.allclose(normalized_geometry[verified_wide.MATCHED][0], [.82, 1.18])
            or not np.allclose(normalized_geometry[verified_wide.WIDER][0], [.82, 1.32])
            or lock['moGe3_dense_sha256'] != geometry_stamp['features_sha256'] or geometry_stamp['tokens'] != 1225):
        raise ValueError('The exact same 135 accepted training owners and 1225-token geometry are required.')
    shifts, rgb_cert = prior.load_movements(data, encoder.OUTPUT, units, normalized_geometry[verified_wide.MATCHED][0],
                                           geo_original, rgb_hash)
    source = {'reference_sha256': sha256(REFERENCE), 'previous_training_lock_sha256': sha256(prior_lock_path),
              'previous_oof_sha256': sha256(old_oof_path), 'previous_verification_sha256': sha256(prior.OUTPUT / 'verification.json'),
              'paired_geometry_sha256': geo_original['archive_sha256'], 'wide_geometry_sha256': geo_wide['archive_sha256'],
              'paired_rgb_sha256': rgb_cert['summary']['sha256'], 'dino_original_sha256': rgb_hash,
              'real_moge3_sha256': geometry_stamp['features_sha256'], 'outline_sha256': sha256(prior.common.FOREGROUND),
              'source_renders_sha256': [item[2] for item in items], **input_cert}
    return {'ids': units, 'eligible': eligible, 'rgb': rgb, 'outline': outline, 'geometry': baseline_geometry,
            'matched_scales': normalized_geometry[verified_wide.MATCHED][0],
            'wider_scales': normalized_geometry[verified_wide.WIDER][0], 'geo_matched': narrowed,
            'geo_wider': normalized_geometry[verified_wide.WIDER][1], 'older_shifts': shifts,
            'items': items, 'manifest': manifest, 'source': source}


def prospective(data, sources):
    return {'dataset': data.fingerprint, 'seed': encoder.SEED, 'inference_images_per_prediction': 1,
            'test_evaluations': 0, 'train_only_render_source': True, 'development_fit': False,
            'source_sha256': sha256(Path(__file__)), 'reused_rgb_encoder_sha256': sha256(Path(encoder.__file__)),
            'reused_krr_sha256': sha256(Path(prior.__file__)), 'geometry_source_sha256': sha256(Path(verified_wide.__file__)),
            'checkpoint_sha256': encoder.original.HF_SHA, 'input_sources': sources['source'],
            'original_scales': [.82, 1.18], 'wider_scales': [.82, 1.32], 'same_eligible_ids': sources['eligible'].tolist(),
            'same_angles': sources['manifest']['angles'], 'fixed_example_weight': prior.virtual.VIRTUAL_WEIGHT,
            'change': 'replace positive-scale geometry and DINO full/crop/parts movements using actual 1.32x pixels; change labels by the cubic scale factor',
            'held_constant': 'common 135 owners and cameras, unchanged 0.82x geometry and all RGB movements, original outline, KRR weights, locked development energy',
            'selection': 'volume only; require at least 4 out of 5 positive folds on both matched and stronger archived training OOF; minimize worst MAE change + 0.4 fold SD',
            'volume_strength_grid': TRANSFER_GRID}


@torch.inference_mode()
def extract(data, sources, plan, output, device, batch):
    torch.set_num_threads(3)
    seed_everything(encoder.SEED)
    precision = torch.bfloat16
    encoder_source = encoder.original.DEPENDENCIES / 'src' / f'MoGe-{encoder.original.MOGE_REVISION}'
    cache, details = encoder.encoder_protocol(data, encoder.WEIGHTS, encoder_source, precision)
    model = encoder.original.load_model(encoder.WEIGHTS, encoder_source, device, precision)
    center = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    spread = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    replay = encoder.replay_train(data, cache, model, device, center, spread, precision)
    values = {key: [] for key in encoder.FEATURES}
    for offset in range(0, len(sources['items']), 8):
        items = sources['items'][offset:offset + 8]
        stack = []
        for _, file, _ in items:
            with np.load(file, allow_pickle=False) as record:
                frame = record['rgb']
            if frame.shape != (8, 224, 224, 3) or frame.dtype != np.uint8:
                raise ValueError('An actual 1.32x render lacks the expected eight original camera angles.')
            stack.append(frame)
        pixels = np.concatenate(stack)
        crops = np.stack([encoder.native_crop(Image.fromarray(image)) for image in pixels])
        for group, stream in (('crop', crops), ('full', pixels)):
            vals = [encoder.features(model, stream[i:i + batch], group, device, center, spread, precision)
                    for i in range(0, len(stream), batch)]
            for name in vals[0]:
                values[name].append(np.concatenate([piece[name] for piece in vals]).reshape(len(items), 8, 1024))
        if offset % 32 == 0 or offset + len(items) == len(sources['items']):
            print(f'Actual 1.32x full/crop/parts DINO: {offset + len(items)}/{len(sources["items"])} training objects.', flush=True)
    value = {name: np.concatenate(chunks) for name, chunks in values.items()}
    if any(not np.isfinite(channel).all() for channel in value.values()):
        raise ValueError('A larger-scale RGB embedding is not finite.')
    target = output / 'wide-rgb-embeddings.npz'
    np.savez(target, ids=sources['eligible'], angles=np.asarray(plan['same_angles'], np.int16), **value)
    atomic_json(output / 'wide-rgb-embeddings.json', {'plan_sha256': sha256(output / 'experiment-plan.json'), 'sha256': sha256(target),
                'real_training_rgb_replay_max': replay, 'shapes': {name: list(array.shape) for name, array in value.items()}, 'seed': encoder.SEED,
                'checkpoint_sha256': details['checkpoint_sha256'], 'images_allowed': len(sources['items']) * 8})


def prepare_movements(data, sources, output, plan_sha):
    file = output / 'wide-rgb-embeddings.npz'
    stamp = read_json(output / 'wide-rgb-embeddings.json')
    if stamp['sha256'] != sha256(file) or stamp['plan_sha256'] != plan_sha or stamp['seed'] != encoder.SEED:
        raise ValueError('The 1.32x embedding cache is not signed by the prospective experiment.')
    parents = {int(key): idx for idx, key in enumerate(sources['ids'])}
    positions = [parents[int(key)] for key in sources['eligible']]
    base = [values[positions].copy() for values in sources['older_shifts']]
    shifted = [item.copy() for item in base]
    with np.load(encoder.OUTPUT / 'paired-rgb.npz', allow_pickle=False) as first, np.load(file, allow_pickle=False) as second:
        idx = np.flatnonzero(first['scales'] == 1.)[0]
        if (not np.array_equal(first['ids'][positions], second['ids']) or not np.array_equal(second['ids'], sources['eligible'])
                or not np.array_equal(first['angles'], second['angles']) or any(second[name].shape != (135, 8, 1024) for name in prior.GROUPS)):
            raise ValueError('A 1.32x render must match the original DINO owner and camera angle.')
        # Keep all 0.82x channels. Every positive movement uses the same-angle original 1x embedding.
        for i, name in enumerate(prior.GROUPS):
            shifted[i][:, 1] = np.median(second[name] - first[name][positions, idx], axis=1)
    return base, shifted, stamp


def predict(data, sources, base, changed, fit, query, label):
    if np.intersect1d(fit, query).size or not np.isin(fit, data.train).all():
        raise ValueError('Geometry, RGB and true scaling targets may only fit original training objects.')
    owners = sources['eligible']
    present = np.isin(owners, fit)
    template = np.searchsorted(fit, owners[present]).repeat(2)
    if np.intersect1d(owners[present], query).size or not np.array_equal(fit[template[::2]], owners[present]):
        raise ValueError('A virtual mesh must stay in its real object’s training fold.')
    keep = np.r_[np.arange(len(fit)), template]
    f_outline, q_outline = prior.common.physical_kernel(sources['outline'], fit, query)
    f_outline, q_outline = .4 * f_outline[np.ix_(keep, keep)], .4 * q_outline[:, keep]
    geometry = sources['geometry']
    fitted = geometry[fit]
    q = np.quantile(fitted.reshape(-1, fitted.shape[-1]), (.05, .5, .95), axis=0).astype(np.float32)
    spread = ((q[2] - q[0]) / 3.2897).clip(.025)

    def normalize(x):
        return ((x - q[1]) / spread).clip(-5., 5.)

    genuine = np.median(normalize(fitted), axis=1)
    raw_median = np.median(fitted, axis=1)
    query_geometry = normalize(geometry[query]).reshape(len(query) * VIEWS, -1)
    result = {}
    for name, rgb, geo, scales in ((CONTROL, base, sources['geo_matched'], sources['matched_scales']),
                                   (WIDER, changed, sources['geo_wider'], sources['wider_scales'])):
        f_rgb, q_rgb = prior.moved_visual(sources['rgb'], rgb, fit, query, present, template, 1.)
        rows = raw_median[template] + geo[present].reshape(len(template), -1)
        rows[:, :2] = rows[:, :2].clip(0., 1.)
        rows[:, 2:4] = rows[:, 2:4].clip(.001)
        support = np.concatenate((genuine, normalize(rows)))
        f_geo = prior.common.GEO_WEIGHT * prior.virtual.geometry_kernel(support, support)
        q_geo = prior.common.GEO_WEIGHT * prior.virtual.geometry_kernel(query_geometry, support)
        weights = np.r_[np.ones(len(fit)), np.full(len(template), prior.virtual.VIRTUAL_WEIGHT)]
        true_volume = np.log1p(np.r_[label[fit], label[fit][template] * np.tile(scales ** 3, present.sum())])
        result[name] = prior.virtual.estimate(f_rgb + f_outline + f_geo, q_rgb + q_outline + q_geo,
                                               true_volume[:, None], weights).reshape(len(query), VIEWS)
    return result, owners[present].tolist()


def select(data, oof, strong):
    truth = data.targets[data.train, None, 0]
    gap = (np.log1p(oof[WIDER]) - np.log1p(oof[CONTROL])).clip(-.5, .5)
    folds = [np.searchsorted(data.train, held) for _, held in data.folds(encoder.SEED)]
    trials = []
    for strength in STRENGTHS:
        outcomes = {}
        for name, original in ((CONTROL, oof[CONTROL]), ('strong-archive-with-narrow-rgb-shift', strong)):
            y = np.expm1(np.log1p(original) + strength * gap).clip(0.)
            delta = (np.abs(y - truth) - np.abs(original - truth)).mean(1)
            by_fold = np.array([delta[x].mean() for x in folds])
            outcomes[name] = {'mean_mae_change': float(delta.mean()), 'fold_mae_change': by_fold.tolist(),
                              'improved_folds': int((by_fold < 0.).sum()), 'change_with_stability': float(delta.mean() + STABILITY * by_fold.std())}
        allowed = strength == 0. or all(x['improved_folds'] >= FOLD_WINS for x in outcomes.values())
        trials.append({'strength': float(strength), 'eligible': bool(allowed), 'outcomes': outcomes,
                       'worst_change_with_penalty': max(x['change_with_stability'] for x in outcomes.values())})
    return min((a for a in trials if a['eligible']), key=lambda x: x['worst_change_with_penalty']), trials


def score(data, sources, output, plan_sha):
    base, changed, stamp = prepare_movements(data, sources, output, plan_sha)
    y = np.zeros(len(data.objects))
    y[data.train] = data.targets[data.train, 0]
    old = prior.OUTPUT / 'training-oof.npz'
    with np.load(old, allow_pickle=False) as p:
        if not np.array_equal(p['ids'], data.train):
            raise ValueError('Observed volume must align with the strong source training rows.')
        old_proxy = prior.common.transfer(p['strong_anchor'], p[prior.MATCHED], p['rgb-full'], .125)[..., 0]
    obj = {key: np.full((len(data.train), VIEWS), np.nan) for key in (CONTROL, WIDER)}
    folds = []
    for fit, held in data.folds(encoder.SEED):
        vals, owners = predict(data, sources, base, changed, fit, held, y)
        place = np.searchsorted(data.train, held)
        for key, value in vals.items():
            if np.isfinite(obj[key][place]).any():
                raise ValueError('A training object was predicted in two calibration folds.')
            obj[key][place] = value
        folds.append({'fit_ids': fit.tolist(), 'held_ids': held.tolist(), 'eligible_rgb_render_owners': owners})
        print(f'Prospective 1.32x volume OOF fold {len(folds)}/5', flush=True)
    if any(not np.isfinite(x).all() for x in obj.values()):
        raise ValueError('Missing original training-fold RGB predictions.')
    selected, grid = select(data, obj, old_proxy)
    archive = output / 'training-oof.npz'
    np.savez(archive, ids=data.train, strong_anchor=old_proxy, **obj)
    lock = output / 'training-lock.json'
    atomic_json(lock, {'dataset': data.fingerprint, 'seed': encoder.SEED, 'plan_sha256': plan_sha, 'test_evaluations': 0,
                'volume_oof_sha256': sha256(archive), 'wide_rgb_embedding_sha256': stamp['sha256'],
                'folds': folds, 'selected': selected, 'grid': grid, 'energy_delta': 0., 'images_per_prediction': 1})
    predictions, _ = predict(data, sources, base, changed, data.train, data.val, y)
    anchor = open_ledger(REFERENCE, data)
    delta = (np.log1p(predictions[WIDER]) - np.log1p(predictions[CONTROL])).clip(-.5, .5)
    adjusted = anchor.copy()
    if selected['strength']:
        adjusted[..., 0] = np.expm1(np.log1p(anchor[..., 0]) + selected['strength'] * delta).clip(0.)
    options = {'incumbent': anchor, 'locked-wide-rgb-volume': adjusted,
               **{name: np.stack((v, anchor[..., 1]), axis=-1) for name, v in predictions.items()}}
    results = {}
    for name, values in options.items():
        path = output / f'{name}.csv'
        save_predictions(path, data, values, data.val)
        quality = metrics(data, values, data.val)
        results[name] = {'ledger_sha256': sha256(path), 'metrics': quality, 'paired': paired(data, anchor, values)}
        print(f'{name}: {quality["selection_score"]:.8%}', flush=True)
    atomic_json(output / 'results.json', {'seed': encoder.SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1,
                'test_evaluations': 0, 'training_lock_sha256': sha256(lock), 'selected': selected, 'candidates': results,
                'energy_arrays_exact': bool(np.array_equal(adjusted[..., 1], anchor[..., 1])),
                'matched_to_wider_volume_only': paired(data, options[CONTROL], options[WIDER])})


def run(args):
    data = Development.load(prior.common.PREPARED)
    sources = load_sources(data)
    proposal = prospective(data, sources)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    plan = out / 'experiment-plan.json'
    if args.stage == 'register':
        if plan.exists() and read_json(plan) != proposal:
            raise ValueError('A different experiment is already prospectively signed at this path.')
        atomic_json(plan, proposal)
        print(f'Prospective paired-scale scope locked {sha256(plan)}', flush=True)
        return
    if read_json(plan) != proposal:
        raise ValueError('The prospective plan and its source digests must be unchanged.')
    if args.stage == 'extract':
        extract(data, sources, proposal, out, torch.device('cuda'), args.batch)
    else:
        score(data, sources, out, sha256(plan))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('register', 'extract', 'score'), required=True)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=32)
    run(parser.parse_args())
