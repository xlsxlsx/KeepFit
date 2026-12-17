"""Extract reproducible, split-specific Apple Depth Pro features for one supplied RGB per row."""

import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch

from . import metafood3d_v2_seed7_depthpro_pilot as pilot
from .common import atomic_json, read_json, seed_everything, sha256
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = pilot.common.ROOT / 'metafood3d-v2-seed7-depthpro-features-v1'
SEED = pilot.SEED
VIEWS_PER_TRAIN_OBJECT = 3
CHECK_ITEMS = 8
BATCHES = (1, 2, 4, 8)
MAX_LOG_DRIFT = .005
MAX_VALID_DRIFT = 1.e-6
MIN_RUNTIME_FACTOR = .90


def identities(data, split):
    if split == 'train':
        objects = data.train
        rng = np.random.default_rng(SEED)
        slots = np.stack([np.sort(rng.choice(VIEWS, VIEWS_PER_TRAIN_OBJECT, replace=False)) for _ in objects])
    else:
        objects = data.val
        slots = np.tile(np.arange(VIEWS), (len(objects), 1))
    frames = data.view_indices[objects[:, None], slots]
    if len(np.unique(frames)) != frames.size:
        raise ValueError('The experiment must predict each original RGB identity at most once.')
    return objects, slots, frames


def plan(data, split, objects, slots, frames, gate_path=None):
    original = read_json(data.root / 'dataset.json')
    pilot_meta = read_json(pilot.OUTPUT / 'geometry.json')
    pilot_result = read_json(pilot.OUTPUT / 'results.json')
    if (pilot_meta['archive_sha256'] != sha256(pilot.OUTPUT / 'geometry.npz') or not pilot_result['promote']
            or pilot_meta['weight_sha256'] != pilot.WEIGHT_SHA or pilot_result['seed'] != SEED):
        raise ValueError('The expanded extraction requires the accepted original research pilot.')
    info = {'dataset': data.fingerprint, 'seed': SEED, 'split': split, 'images_per_prediction': 1, 'test_evaluations': 0,
            'object_ids': objects.tolist(), 'view_slots': slots.tolist(), 'source_frame_ids': frames.tolist(),
            'fields': pilot.DESC, 'rows': int(frames.size), 'source_sha256': sha256(Path(__file__)),
            'original_rgb_sha256': original['cache_sha256']['rgb.npy'], 'pilot_sha256': sha256(pilot.OUTPUT / 'results.json'),
            'checkpoint_sha256': pilot.WEIGHT_SHA, 'checkpoint_size': pilot.WEIGHT_BYTES,
            'official_source_commit': pilot.SOURCE_COMMIT, 'author_source_zip_sha256': sha256(pilot.SUPPORT / 'apple-source-9e65e4db.zip'),
            'feature_source_sha256': sha256(Path(pilot.__file__)), 'selection_uses_labels': False,
            'isolated_research_only_model': True, 'normalized_image_size': 1536,
            'precision': 'torch.float16', 'compared_batches': list(BATCHES),
            'batch_log_descriptor_abs_tolerance': MAX_LOG_DRIFT, 'batch_valid_fraction_abs_tolerance': MAX_VALID_DRIFT,
            'minimum_batch_speed_ratio': MIN_RUNTIME_FACTOR}
    if split == 'dev':
        if gate_path is None:
            raise ValueError('Development extraction requires the accepted training comparison record.')
        info['training_gate_path'] = str(gate_path)
        info['training_gate_sha256'] = sha256(gate_path)
    return info


@torch.inference_mode()
def geometry(model, image, device):
    if len(image) == 1:
        # Preserve the identical strides and internal unsqueeze used in the signed official pilot.
        pixels = torch.from_numpy(np.array(image[0], copy=True)).to(device=device).permute(2, 0, 1)
    else:
        pixels = torch.from_numpy(np.array(image, copy=True)).to(device=device).permute(0, 3, 1, 2)
    transformed = ((pixels.float() / 255. - .5) / .5).half()
    result = model.infer(transformed)
    depths = result['depth'].float().cpu().numpy().reshape(image.shape[:3])
    focal = result['focallength_px'].float().cpu().numpy().reshape(len(image))
    return np.stack([pilot.analyze_frame(rgb, depth, float(f)) for rgb, depth, f in zip(image, depths, focal, strict=True)])


def benchmark(data, model, device, bank, frames, output):
    with np.load(pilot.OUTPUT / 'geometry.npz', allow_pickle=False) as reference:
        mapped = data.view_indices[reference['real_ids'], reference['real_views']]
        hits = np.flatnonzero(np.isin(mapped, frames.ravel()))[:CHECK_ITEMS]
        if len(hits) != CHECK_ITEMS:
            raise ValueError('Insufficient shared original training RGB to replay the official pilot.')
        samples = bank[mapped[hits]]
        frozen = reference['real'][hits]
    warm = geometry(model, samples[:1], device)
    if not np.isfinite(warm).all():
        raise ValueError('Apple pilot replay was nonfinite.')
    result = []
    for batch in BATCHES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        try:
            estimate = np.concatenate([geometry(model, samples[i:i + batch], device) for i in range(0, len(samples), batch)])
            drift = np.abs(estimate - frozen).max(0)
            acceptable = bool(drift[:-1].max() <= MAX_LOG_DRIFT and drift[-1] <= MAX_VALID_DRIFT)
            result.append({'batch': batch, 'accepted': acceptable, 'seconds_per_image': (time.perf_counter() - started) / len(samples),
                           'peak_mib': torch.cuda.max_memory_allocated(device) / (1024 ** 2), 'descriptor_abs_drift': drift.tolist()})
        except torch.OutOfMemoryError:
            result.append({'batch': batch, 'accepted': False, 'failure': 'out of memory'})
            gc.collect()
            torch.cuda.empty_cache()
    baseline = result[0]
    if not baseline['accepted']:
        raise ValueError('One-image Depth Pro output no longer reproduces the signed pilot.')
    candidates = [r for r in result[1:] if r['accepted'] and r['seconds_per_image'] < baseline['seconds_per_image'] * MIN_RUNTIME_FACTOR]
    selected = min(candidates, key=lambda row: row['seconds_per_image']) if candidates else baseline
    meta = {'sample_source_frame_ids': mapped[hits].tolist(), 'batch_trials': result,
            'selected_batch': selected['batch'], 'source_sha256': sha256(Path(__file__))}
    atomic_json(output, meta)
    print(f'Apple Depth Pro batch benchmark selected {selected["batch"]}: {selected["seconds_per_image"]:.3f} s/image.', flush=True)
    return meta


@torch.inference_mode()
def extract(data, output, spec, objects, slots, frames):
    torch.set_num_threads(4)
    seed_everything(SEED)
    split = spec['split']
    archive = output / f'{split}-features.npz'
    stamp = output / f'{split}-features.json'
    signed_plan = output / f'{split}-plan.json'
    if archive.exists() and stamp.exists():
        established = read_json(stamp)
        if established['archive_sha256'] != sha256(archive) or established['plan_sha256'] != sha256(signed_plan):
            raise ValueError('The completed cache has a different archive or prospective plan.')
        return
    started = time.perf_counter()
    device = torch.device('cuda')
    model, loaded = pilot.load_model(device)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    bank = data.rgb_cache()
    timing = output / 'train-benchmark.json'
    if timing.exists():
        tested = read_json(timing)
        if tested['source_sha256'] != spec['source_sha256']:
            raise ValueError('The benchmark belongs to another extraction procedure.')
    elif split == 'train':
        tested = benchmark(data, model, device, bank, frames, timing)
    else:
        raise ValueError('The train-only batch decision must exist before development extraction.')
    batch = tested['selected_batch']
    started = time.perf_counter()
    progress_path = output / f'{split}-progress.json'
    partial = output / f'{split}-partial.npy'
    partial_times = output / f'{split}-timings.npy'
    complete = read_json(progress_path) if progress_path.exists() else {'rows': 0, 'plan_sha256': sha256(signed_plan)}
    if complete['plan_sha256'] != sha256(signed_plan) or not 0 <= complete['rows'] <= frames.size:
        raise ValueError('The resume checkpoint has different RGB view ordering.')
    index = frames.ravel()
    if complete['rows'] and not (partial.exists() and partial_times.exists()):
        raise ValueError('Resume staging values are missing.')
    records = np.lib.format.open_memmap(partial, mode='r+' if partial.exists() else 'w+', dtype=np.float64,
                                        shape=(len(index), len(pilot.DESC)))
    seconds = np.lib.format.open_memmap(partial_times, mode='r+' if partial_times.exists() else 'w+', dtype=np.float64, shape=(len(index),))
    if records.shape != (len(index), len(pilot.DESC)) or seconds.shape != (len(index),):
        raise ValueError('The stable resume cache has a different row shape.')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    since = complete['rows']
    for i in range(since, len(index), batch):
        stop = min(i + batch, len(index))
        when = time.perf_counter()
        records[i:stop] = geometry(model, bank[index[i:stop]], device)
        seconds[i:stop] = (time.perf_counter() - when) / (stop - i)
        if stop - since >= 24 or stop == len(index):
            records.flush()
            seconds.flush()
            atomic_json(progress_path, {'rows': stop, 'plan_sha256': complete['plan_sha256']})
            since = stop
            print(f'Apple Depth Pro {split}: {stop}/{len(index)} original RGB; {seconds[:stop].mean():.3f}s/image.', flush=True)
    if not np.isfinite(records).all() or not np.isfinite(seconds).all():
        raise ValueError('The full image stream contains nonfinite values.')
    stage = archive.with_suffix('.tmp.npz')
    np.savez(stage, object_ids=objects, view_slots=slots, source_frame_ids=frames, features=records.reshape(*frames.shape, len(pilot.DESC)))
    stage.replace(archive)
    atomic_json(stamp, {'dataset': spec['dataset'], 'seed': SEED, 'split': split, 'images_per_prediction': 1,
                'test_evaluations': 0, 'archive_sha256': sha256(archive), 'fields': pilot.DESC,
                'checkpoint_sha256': pilot.WEIGHT_SHA, 'source_sha256': spec['source_sha256'], 'plan_sha256': complete['plan_sha256'],
                'rgb_input_sha256': spec['original_rgb_sha256'], 'benchmark_sha256': sha256(timing), 'batch': batch,
                'object_count': len(objects), 'view_count': slots.shape[1], 'rows': frames.size, 'loaded_weight_entries': loaded,
                'model_load_seconds': load_seconds, 'stage_seconds': time.perf_counter() - started,
                'mean_seconds_per_image': float(seconds.mean()), 'elapsed_p50_p95_seconds_per_image': np.quantile(seconds, (.50, .95)).tolist(),
                'peak_mib': torch.cuda.max_memory_allocated(device) / (1024 ** 2)})


def run(args):
    data = Development.load(pilot.common.PREPARED)
    owners, slots, indices = identities(data, args.split)
    details = plan(data, args.split, owners, slots, indices, args.training_gate)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    file = output / f'{args.split}-plan.json'
    if file.exists() and read_json(file) != details:
        raise ValueError('The exact split and RGB view slots were already locked in a different protocol.')
    if not file.exists():
        atomic_json(file, details)
    print(f'Depth Pro {args.split} image identities are locked {sha256(file)}.', flush=True)
    if not args.register:
        extract(data, output, details, owners, slots, indices)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('train', 'dev'), default='train')
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--training-gate', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(parser.parse_args())
