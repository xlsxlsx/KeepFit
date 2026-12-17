"""Compare sums of 1/2/4/8 visible-area slices with one full-image estimate."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_phase8_occlusion as cut
from . import metafood3d_v2_phase9_occlusion_consistency as tuned
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development, foreground_features


OUTPUT = Path('research/portionnet/metafood3d-v2-phase10-digital-parts-v1')
SLOTS = np.array((0, 5, 10, 15))
COUNTS = (1, 2, 4, 8)
MODES = ('canvas', 'reframe')


def pieces(pixels, n):
    foreground = pixels.max(-1) > 2
    y, x = np.nonzero(foreground)
    if len(x) < n:
        raise ValueError('Too little original visible foreground to split.')
    order = np.lexsort((y, x))
    points = np.arange(n + 1) * len(order) // n
    masks = np.zeros((n, *pixels.shape), dtype=pixels.dtype)
    for i in range(n):
        rows = order[points[i]:points[i + 1]]
        masks[i, y[rows], x[rows]] = pixels[y[rows], x[rows]]
    np.testing.assert_array_equal(masks.sum(0), np.where(foreground[..., None], pixels, 0))
    return masks, np.diff(points)


@torch.inference_mode()
def extract(data, batch):
    sys.path.extend(str(Path(p).resolve()) for p in ('.cache/foreground-deps', '.cache/official-moge2/deps'))
    torch.set_num_threads(2)
    if sha256(cut.dino_paths.CHECKPOINT) != cut.dino.HF_SHA or sha256(cut.uni.CACHE / 'model.safetensors') != cut.uni.MODEL_SHA:
        raise ValueError('Pinned image models changed.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame_ids = data.view_indices[data.val[:, None], SLOTS]
    raw = data.rgb_cache()
    gpu = torch.device('cuda')
    rgb_model = cut.dino.load_model(cut.dino_paths.CHECKPOINT, cut.dino_paths.SOURCE, gpu, torch.bfloat16)
    depth_model = cut.uni.init_model()
    mean = torch.tensor([.485, .456, .406], device=gpu)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=gpu)[None, :, None, None]
    for n in COUNTS[2:]:
        path = OUTPUT / f'pieces-{n}.npz'
        if path.exists():
            raise FileExistsError(path)
        section = {'rgb': [], 'depth': [], 'outline': [], 'counts': []}
        frames = frame_ids.ravel()
        originals_per_batch = max(1, batch // (2 * n))
        for start in range(0, frames.size, originals_per_batch):
            stop = min(start + originals_per_batch, frames.size)
            imgs = []
            for pixels in raw[frames[start:stop]]:
                fixed, counts = pieces(pixels, n)
                imgs.extend(fixed)
                imgs.extend(cut.reframe(piece) for piece in fixed)
                section['counts'].append(counts)
            imgs = np.stack(imgs)
            cpu_count = (stop - start, len(MODES), n)
            img_tensor = torch.from_numpy(imgs).to(gpu).permute(0, 3, 1, 2)
            rgb = ((img_tensor.float() / 255 - mean) / std).to(torch.bfloat16)
            out = rgb_model.forward_features(rgb)['x_norm_clstoken'].float().cpu().numpy()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                geometry = depth_model.infer(img_tensor)
            geom = [geometry['depth'][:, 0], geometry['points'].permute(0, 2, 3, 1), geometry['intrinsics'], geometry['confidence'][:, 0]]
            features = [x.float().cpu().numpy() for x in geom]
            section['rgb'].append(out.reshape(*cpu_count, -1))
            section['depth'].append(np.stack([cut.uni.describe(*row) for row in zip(imgs, *features, strict=True)]).reshape(*cpu_count, -1))
            section['outline'].append(np.stack([foreground_features(pic) for pic in imgs]).reshape(*cpu_count, -1))
            if stop % 24 == 0 or stop == frames.size:
                print(f'{n} pieces with paired framing: {stop}/{frames.size} original RGBs.', flush=True)
        values = {key: np.concatenate(section[key]).reshape(*frame_ids.shape, len(MODES), n, -1)
                  for key in ('rgb', 'depth', 'outline')}
        np.savez_compressed(path, frames=frame_ids, counts=np.array(section['counts']).reshape(*frame_ids.shape, n), **values)
        atomic_json(path.with_suffix('.json'), {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                    'archive_sha256': sha256(path), 'weight_sha256': [cut.dino.HF_SHA, cut.uni.MODEL_SHA],
                    'n': n, 'frames': frame_ids.size, 'dev_views': SLOTS.tolist(), 'test_evaluations': 0})


def query_for(data, original, transformed):
    queries = {'canvas': {1: [{key: arr[:, SLOTS] for key, arr in original.items()}],
                          2: [{key: arr[:, SLOTS] for key, arr in parts.items()} for parts in transformed[:2]]},
               'reframe': {1: [{key: arr[:, SLOTS] for key, arr in transformed[4].items()}],
                           2: [{key: arr[:, SLOTS] for key, arr in parts.items()} for parts in transformed[2:4]]}}
    for n in COUNTS[2:]:
        path = OUTPUT / f'pieces-{n}.npz'
        stamp = read_json(path.with_suffix('.json'))
        if stamp['dataset'] != data.fingerprint or stamp['archive_sha256'] != sha256(path) or stamp['source_sha256'] != sha256(__file__):
            raise ValueError('Cut inputs do not match their extraction receipt.')
        with np.load(path, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(arrays['frames'], data.view_indices[data.val[:, None], SLOTS])
            if np.ptp(arrays['counts'], axis=-1).max() > 1:
                raise ValueError('The digital parts are not area matched.')
            bank = {k: arrays[k] for k in ('rgb', 'outline', 'depth')}
        for j, mode in enumerate(MODES):
            queries[mode][n] = [{k: v[:, :, j, i] for k, v in bank.items()} for i in range(n)]
    return queries


def predict(queries, known, labels, config):
    banks = [bank for mode in MODES for n in COUNTS for bank in queries[mode][n]]
    # Existing consistency readout expects three input batches. Pack all pieces as
    # additional query slots, preserving single-piece independent encoding.
    joined = tuned.aug.combine(banks, axis=1)
    base = cut.fit_predict(known[0], joined, labels, .3)
    refined = tuned.fit_forecast(known, [joined] * 3, labels, [config])[tuned.model_name(config)][0]
    return {'original': base.reshape(base.shape[0], len(banks), len(SLOTS), 2),
            'occlusion-tuned': refined.reshape(refined.shape[0], len(banks), len(SLOTS), 2)}


def compare(part, intact, truth, scale, draw):
    delta = np.abs(part - truth) - np.abs(intact - truth)
    point = np.abs(part - truth).mean((0, 1))
    increase = (delta / scale).mean((1, 2)) * 100
    return {'mae_ml_kcal': point.tolist(), 'composite_pct': float((point / scale).mean() * 100),
            'mean_sum_to_same_frame_full_ratio': np.mean(part / intact.clip(.001), axis=(0, 1)).tolist(),
            'median_sum_to_same_frame_full_ratio': np.median(part / intact.clip(.001), axis=(0, 1)).tolist(),
            'paired_composite_delta_pp': float(increase.mean()),
            'paired_composite_delta_ci95_pp': np.quantile(increase[draw].mean(1), (.025, .975)).tolist(),
            'improved_frames_per_endpoint': (delta < 0).sum((0, 1)).tolist()}


def evaluate(data):
    full_train, full_dev, frames, sources = cut.full_banks(data)
    train_halves, _, train_stamp = cut.read_transformed(data, 'training', frames, cut.FORMS[:2])
    cuts, visible, dev_stamp = cut.read_transformed(data, 'development', data.view_indices[data.val], cut.FORMS)
    for n in COUNTS[2:]:
        with np.load(OUTPUT / f'pieces-{n}.npz', allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['counts'].sum(-1), visible[:, SLOTS, 0])
    queries = query_for(data, full_dev, cuts)
    lock_file = tuned.OUTPUT / 'training-lock.json'
    lock = read_json(lock_file)
    if lock['source_sha256'] != sha256(tuned.__file__) or lock['train_cut_features_sha256'] != train_stamp['archive_sha256']:
        raise ValueError('Phase 9 selected model or training feature archive changed.')
    labels, truth = (data.targets[ids].astype(np.float64) for ids in (data.train, data.val))
    scale = labels.mean(0)
    values = predict(queries, [full_train, *train_halves], labels, tuple(lock['selected']['configuration']))
    draw = np.random.default_rng(7).integers(len(truth), size=(5000, len(truth)))
    report, ledger = {}, []
    for method, array in values.items():
        ix = 0
        panels = {}
        for mode in MODES:
            combos = {}
            intact = array[:, ix]
            for n in COUNTS:
                summed = array[:, ix:ix + n].sum(1)
                combos[str(n)] = compare(summed, intact, truth[:, None], scale, draw)
                for i, id_ in enumerate(data.val):
                    obj = data.objects[id_]
                    for j, slot in enumerate(SLOTS):
                        for k, (volume, energy) in enumerate(array[i, ix:ix + n, j], 1):
                            ledger.append({'method': method, 'framing': mode, 'parts': n, 'piece': k,
                                           'object_id': obj['object_id'], 'rgb_member': obj['views'][slot],
                                           'pred_volume_ml': float(volume), 'pred_energy_kcal': float(energy),
                                           'whole_true_volume_ml': float(truth[i, 0]), 'whole_true_energy_kcal': float(truth[i, 1])})
                ix += n
            panels[mode] = combos
        report[method] = panels
    path = OUTPUT / 'piece-predictions.csv'
    save_csv(path, ledger)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'slots': SLOTS.tolist(), 'objects': len(data.val),
                'original_images_per_condition': len(data.val) * len(SLOTS), 'inference_calls_per_frame': list(COUNTS),
                'single_part_input': True, 'historical_evaluations': 0, 'phase9_lock_sha256': sha256(lock_file),
                'phase8_dev_features_sha256': dev_stamp['archive_sha256'], 'original_features': sources,
                'ledger_sha256': sha256(path), 'results': report})
    print({m: {f: {n: a['composite_pct'] for n, a in v.items()} for f, v in p.items()} for m, p in report.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('extract', 'evaluate'))
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()
    cohort = Development.load(cut.uni.common.PREPARED)
    extract(cohort, args.batch) if args.stage == 'extract' else evaluate(cohort)
