"""Compare the pinned UniDepth V2 single-RGB model against matched depth controls."""

import argparse
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from . import metafood3d_v2_phase3_patch_distribution as kernels
from . import metafood3d_v2_phase4_geo_mass_reference as current
from . import metafood3d_v2_phase4_shape_surface as surface
from . import metafood3d_v2_seed7_depthpro_compare as depthpro
from . import metafood3d_v2_seed7_moge3_dense_compare as dense
from . import metafood3d_v2_seed7_moge_capacity as common
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, VIEWS, metrics, save_predictions


CACHE = Path('.cache/unidepth-v2-research')
OUTPUT = common.ROOT / 'metafood3d-v2-phase5-unidepth-v1'
REVISION = '8d8cfe4c7ee15297099983607febf0d4f32eb3d6'
MODEL_SHA = '93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648'
CONFIG_SHA = 'ecc1f898690debe387d10329cca5d9d66a0a447ce83c3a2a7ae3673c7ce43cfe'
SOURCE_SHA = '13c18be74e92fbca16df63d7456471939e8748f1960b60e881d756bd912e854f'
ARMS = ('matched', 'relative', 'metric', 'confidence', 'shuffled')
STRENGTHS = (0., .0625, .125, .25, .5, .75, 1.)
FIELDS = ('log_focal_x_px', 'log_focal_y_px', 'log_distance', 'relative_iqr', 'log_projected_area',
          'log_footprint_x', 'log_footprint_y', 'log_relief', 'log_relief_proxy', 'log_planar_isotropy',
          'depth_gradient', 'confidence_median', 'confidence_iqr', 'valid_coverage')


def init_model():
    dependencies = (CACHE / 'deps', CACHE / 'source' / f'UniDepth-{REVISION}', Path('.cache/apple-depthpro-research/deps'))
    sys.path[:0] = [str(p.resolve()) for p in dependencies]
    try:
        import wandb  # noqa: F401
    except ModuleNotFoundError as err:
        if err.name != 'wandb':
            raise
        # The official package imports training visualization eagerly. Its inference never invokes logging.
        sys.modules['wandb'] = ModuleType('wandb')
    from safetensors.torch import load_file
    from unidepth.models import UniDepthV2

    model = UniDepthV2(read_json(CACHE / 'config.json'))
    model.load_state_dict(load_file(CACHE / 'model.safetensors'), strict=True)
    model.resolution_level = 0
    return model.to('cuda').eval()


def describe(pixels, depth, points, intrinsics, confidence):
    mask = (pixels.max(-1) > 2) & np.isfinite(depth) & (depth > 0.) & np.isfinite(points).all(-1)
    if mask.sum() < 12:
        return np.zeros(len(FIELDS))
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    if min(fx, fy) <= 0.:
        raise ValueError('Depth network returned invalid focal length.')
    z = depth[mask].astype(np.float64)
    xyz = points[mask].astype(np.float64)[::max(1, len(z) // 2048)]
    median = np.median(z)
    q05, q25, q75, q95 = np.quantile(z, (.05, .25, .75, .95))
    relief = max(q95 - q05, 1.e-6)
    area = np.square(z).sum() / (fx * fy)
    xdiff, ydiff, _ = np.ptp(np.quantile(xyz, (.05, .95), axis=0), axis=0).clip(1.e-6)
    local = np.hypot(depth[1:, 1:] - depth[1:, :-1], depth[1:, 1:] - depth[:-1, 1:])
    common_mask = mask[1:, 1:] & mask[1:, :-1] & mask[:-1, 1:]
    dz = float(np.median(local[common_mask])) if common_mask.any() else 0.
    a, b, c = np.quantile(confidence[mask], (.25, .5, .75))
    values = [np.log(fx), np.log(fy), np.log(median), (q75 - q25) / median, np.log(area), np.log(xdiff),
              np.log(ydiff), np.log(relief), np.log(max(area * relief, 1.e-12)), abs(np.log(xdiff / ydiff)),
              dz / median, b, c - a, mask.sum() / (pixels.max(-1) > 2).sum()]
    return np.asarray(values)


@torch.inference_mode()
def extract(data, frames, batch):
    model = init_model()
    raw = data.rgb_cache()
    features = []
    rows = frames.ravel()
    for start in range(0, len(rows), batch):
        rgb = raw[rows[start:start + batch]]
        pixels = torch.from_numpy(rgb).cuda().permute(0, 3, 1, 2)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            estimate = model.infer(pixels)
        source = [estimate['depth'][:, 0], estimate['points'].permute(0, 2, 3, 1), estimate['intrinsics'],
                  estimate['confidence'][:, 0]]
        arrays = [p.float().cpu().numpy() for p in source]
        features.extend(describe(*row) for row in zip(rgb, *arrays, strict=True))
        stop = min(start + batch, len(rows))
        if stop % 256 == 0 or stop == len(rows):
            print(f'UniDepth V2 geometry mapped {stop}/{len(rows)} RGBs.', flush=True)
    bank = np.asarray(features, dtype=np.float64).reshape(*frames.shape, len(FIELDS))
    if not np.isfinite(bank).all():
        raise ValueError('Nonfinite UniDepth descriptor.')
    return bank


def gather(bank, objects, slots, dp, uni):
    index = objects[:, None], slots
    rgb, outline, geometry = bank
    return [p[index] for p in rgb], outline[index], geometry[index], dp, uni


def forecast(data, fit, held, known, query):
    if not np.isin(fit, data.train).all() or np.intersect1d(fit, held).size:
        raise ValueError('A forecast cannot train on its held specimen.')
    iv, outline, moge, dp, new = known
    jv, query_outline, query_moge, query_dp, query_new = query
    a, b = surface.visual_kernel(iv, jv)
    for fitted, fixed, weight in ((outline, query_outline, .4), (moge, query_moge, .3), (dp, query_dp, .25)):
        x, y = kernels.numeric_kernel(fitted, fixed)
        a, b = a + weight * x, b + weight * y
    target = np.log1p(data.targets[fit].astype(np.float64))
    guesses = {}
    rel = (3, 9, 10, 13)
    metric = tuple(range(11)) + (13,)
    for arm, slots in zip(ARMS, ((), rel, metric, tuple(range(len(FIELDS))), metric), strict=True):
        if slots:
            fitted = new[np.random.default_rng(common.SEED).permutation(len(fit))] if arm == 'shuffled' else new
            x, y = kernels.numeric_kernel(fitted[..., slots], query_new[..., slots])
            gf, gh = a + .3 * x, b + .3 * y
        else:
            gf, gh = a, b
        guess = common.readout(gf, gh, target)[0]
        guesses[arm] = np.expm1(guess.clip(0., 9.3)).reshape(len(held), query_new.shape[1], 2)
    invalid = query_new[..., -1] <= 0.
    for arm in ARMS[1:]:
        guesses[arm][invalid] = guesses['matched'][invalid]
    return guesses


def select(data, panels, strong, energy):
    groups = [np.searchsorted(data.train, held) for _, held in data.folds(common.SEED)]
    truth = data.targets[data.train, None].astype(np.float64)
    chosen, all_trials = [], []
    for j in (0, 1):
        grid = []
        for arm in ('relative', 'metric', 'confidence'):
            control, candidate = panels['matched'][..., j], panels[arm][..., j]
            for w in STRENGTHS:
                refs = {'matched': control, 'strong': strong[..., j]}
                if j == 1:
                    refs['strong_exact_energy'] = energy
                evidence = {}
                for key, base in refs.items():
                    result = common.transfer(base, control, candidate, w) if w else base
                    change = (np.abs(result - truth[..., j]) - np.abs(base - truth[..., j])).mean(1)
                    folds = [float(change[held].mean()) for held in groups]
                    evidence[key] = {'mae_change': float(change.mean()), 'fold_changes': folds,
                                     'wins': sum(d < 0. for d in folds)}
                eligible = w == 0. or all(item['wins'] >= 4 and item['mae_change'] < 0 for item in evidence.values())
                grid.append({'arm': arm, 'strength': w, 'eligible': eligible, 'evidence': evidence,
                             'worst': max(row['mae_change'] for row in evidence.values())})
        chosen.append(min((r for r in grid if r['eligible']), key=lambda r: r['worst']))
        all_trials.append(grid)
    return chosen, all_trials


def run(args):
    torch.set_num_threads(4)
    data = Development.load(common.PREPARED)
    bank_rgb, outline, dino_sha = common.rgb_inputs(data)
    geometry, moge = common.checked_moge(dense.DENSE, data, dense.WEIGHT_SHA256)
    bank = bank_rgb, outline, geometry
    strong, slots, exact_energy = current.updated_reference(data)
    depth, train_stamp = depthpro.read_features(data, 'train', data.train, slots)
    exact_strong = strong[np.arange(len(data.train))[:, None], slots]
    frames = data.view_indices[data.train[:, None], slots]
    for filename, wanted in (('model.safetensors', MODEL_SHA), ('config.json', CONFIG_SHA), ('source.zip', SOURCE_SHA)):
        if sha256(CACHE / filename) != wanted:
            raise ValueError(f'Official UniDepth artifact changed: {filename}')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    contract = {'dataset': data.fingerprint, 'seed': common.SEED, 'test_evaluations': 0, 'images_per_prediction': 1,
                'source_sha256': sha256(__file__), 'source_commit': REVISION, 'source_archive_sha256': SOURCE_SHA,
                'weights_sha256': MODEL_SHA, 'config_sha256': CONFIG_SHA, 'anchor_sha256': sha256(current.ANCHOR),
                'dino_sha256': dino_sha, 'moge_sha256': moge['features_sha256'],
                'outline_sha256': sha256(common.FOREGROUND), 'depthpro_sha256': train_stamp['archive_sha256'],
                'train_frames': frames.tolist(), 'features': list(FIELDS), 'resolution_level': 0,
                'precision': 'CUDA bfloat16 autocast with float32 geometry', 'batch': args.batch}
    spec, cache, held, lock = (output / name for name in ('plan.json', 'unidepth-train.npz', 'training-oof.npz', 'training-lock.json'))
    if args.stage == 'train':
        if lock.exists() or (cache.exists() and read_json(spec) != contract):
            raise ValueError('Output already contains a different experiment or signed lock.')
        atomic_json(spec, contract)
        if not cache.exists():
            measured = extract(data, frames, args.batch)
            np.savez_compressed(cache, frames=frames, values=measured)
    else:
        if read_json(spec) != contract:
            raise ValueError('The signed extraction protocol changed.')
        prior = read_json(lock)
        if (prior['plan_sha256'] != sha256(spec) or prior['feature_sha256'] != sha256(cache)
                or prior['oof_sha256'] != sha256(held)):
            raise ValueError('A signed UniDepth artifact changed.')
        if not any(r['strength'] for r in prior['choices']):
            print('No UniDepth transfer passed training. Development scoring skipped.', flush=True)
            return
    with np.load(cache, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['frames'], frames)
        measured = arrays['values']
    if args.stage == 'train':
        bank_oof = {key: np.full((*slots.shape, 2), np.nan) for key in ARMS}
        folds = []
        for i, (fit, query) in enumerate(data.folds(common.SEED), 1):
            a, b = (np.searchsorted(data.train, group) for group in (fit, query))
            probes = (gather(bank, group, slots[idx], depth[idx], measured[idx]) for group, idx in ((fit, a), (query, b)))
            guesses = forecast(data, fit, query, *probes)
            for arm, values in guesses.items():
                bank_oof[arm][b] = values
            folds.append({'fit': fit.tolist(), 'held': query.tolist()})
            print(f'UniDepth V2 grouped training fold {i}/5.', flush=True)
        if not all(np.isfinite(x).all() for x in bank_oof.values()):
            raise ValueError('Incomplete grouped RGB prediction archive.')
        chosen, grid = select(data, bank_oof, exact_strong, exact_energy)
        np.savez_compressed(held, ids=data.train, frames=frames, slots=slots, **bank_oof)
        stats = {arm: np.abs(p - data.targets[data.train, None]).mean((0, 1)).tolist() for arm, p in bank_oof.items()}
        atomic_json(lock, {'plan_sha256': sha256(spec), 'feature_sha256': sha256(cache), 'oof_sha256': sha256(held),
                          'choices': chosen, 'trials': grid, 'folds': folds, 'training_mae_ml_kcal': stats,
                          'valid_geometry': int((measured[..., -1] > 0.).sum()), 'development_evaluations': 0, 'test_evaluations': 0})
        print(stats, [(row['arm'], row['strength']) for row in chosen], flush=True)
        return
    if (output / 'results.json').exists():
        raise FileExistsError('This candidate was already evaluated.')
    dev_slots = np.tile(np.arange(VIEWS), (len(data.val), 1))
    dev_frames = data.view_indices[data.val]
    dev_dp, dev_stamp = depthpro.read_features(data, 'dev', data.val, dev_slots)
    new = extract(data, dev_frames, args.batch)
    features = gather(bank, data.train, slots, depth, measured), gather(bank, data.val, dev_slots, dev_dp, new)
    results = forecast(data, data.train, data.val, *features)
    baseline = open_ledger(current.ANCHOR, data)
    prediction = baseline.copy()
    for j, rule in enumerate(prior['choices']):
        if rule['strength']:
            prediction[..., j] = common.transfer(baseline[..., j], results['matched'][..., j],
                                                  results[rule['arm']][..., j], rule['strength'])
    ledger = output / 'locked-predictions.csv'
    save_predictions(ledger, data, prediction, data.val)
    np.testing.assert_array_equal(open_ledger(ledger, data), prediction)
    proof = {'baseline': metrics(data, baseline, data.val), 'candidate': metrics(data, prediction, data.val),
             'paired': paired(data, baseline, prediction), 'ledger_sha256': sha256(ledger),
             'training_lock_sha256': sha256(lock), 'depthpro_sha256': dev_stamp['archive_sha256'],
             'valid_geometry': int((new[..., -1] > 0.).sum()), 'development_evaluations': 1, 'test_evaluations': 0}
    atomic_json(output / 'results.json', proof)
    print(f"Locked UniDepth V2 score {proof['candidate']['selection_score']:.8%}.", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'evaluate'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--batch', type=int, default=16)
    run(parser.parse_args())
