"""Quantify model drift when exactly half the visible food pixels are removed."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from . import metafood3d_v2_dino_large as dino
from . import metafood3d_v2_phase3_patch_distribution as kernels
from . import metafood3d_v2_phase4_shape_surface as surface
from . import metafood3d_v2_phase5_unidepth as uni
from . import metafood3d_v2_phase7_depth_consensus as depth_cache
from . import metafood3d_v2_seed7_native_dino_features as dino_paths
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development, VIEWS, foreground_features


OUTPUT = Path('research/portionnet/metafood3d-v2-phase8-occlusion-v1')
FORMS = ('left', 'right', 'left-reframed', 'right-reframed', 'full-reframed')
CONFIGS = {'rgb-outline': 0., 'rgb-outline-depth': .3}


def matched_halves(pixels):
    foreground = pixels.max(-1) > 2
    y, x = np.nonzero(foreground)
    if len(x) < 24:
        raise ValueError('Too little visible foreground for the paired cut.')
    order = np.lexsort((y, x))
    result = []
    for indices in (order[:len(x) // 2], order[len(x) // 2:]):
        kept = np.zeros_like(pixels)
        kept[y[indices], x[indices]] = pixels[y[indices], x[indices]]
        result.append(kept)
    reconstructed = result[0].astype(np.uint16) + result[1]
    np.testing.assert_array_equal(reconstructed, np.where(foreground[..., None], pixels, 0))
    return result, (len(x), len(x) // 2, len(x) - len(x) // 2)


def reframe(pixels):
    y, x = np.nonzero(pixels.max(-1) > 2)
    height, width = pixels.shape[:2]
    # Use the same fitted framing for full and partial inputs, keeping aspect ratio.
    scale = max((np.ptp(x) + 1) / width, (np.ptp(y) + 1) / height) / .85
    cx, cy = .5 * (x.min() + x.max() + 1), .5 * (y.min() + y.max() + 1)
    matrix = (scale, 0., cx - .5 * width * scale, 0., scale, cy - .5 * height * scale)
    return np.asarray(Image.fromarray(pixels).transform((width, height), Image.Transform.AFFINE, matrix,
                                                        resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0)))


def augment(pixels, forms):
    halves, counts = matched_halves(pixels)
    parts = dict(zip(FORMS[:2], halves, strict=True))
    originals = {'left-reframed': halves[0], 'right-reframed': halves[1], 'full-reframed': pixels}
    parts.update({name: reframe(originals[name]) for name in forms if name in originals})
    return np.stack([parts[name] for name in forms]), counts


def train_indices(data):
    path = uni.OUTPUT / 'unidepth-train.npz'
    if sha256(path) != read_json(uni.OUTPUT / 'training-lock.json')['feature_sha256']:
        raise ValueError('The original depth cache is not signed.')
    slots = uni.depthpro.train_view_slots(data)
    frames = data.view_indices[data.train[:, None], slots]
    u = depth_cache.load_uni(path, frames)
    return slots, frames, u


@torch.inference_mode()
def extract(data, split, frames, forms, batch):
    sys.path.extend(str(Path(p).resolve()) for p in ('.cache/foreground-deps', '.cache/official-moge2/deps'))
    torch.set_num_threads(3)
    if sha256(dino_paths.CHECKPOINT) != dino.HF_SHA:
        raise ValueError('The pinned DINOv2 checkpoint changed.')
    for name, hash_value in (('model.safetensors', uni.MODEL_SHA), ('config.json', uni.CONFIG_SHA), ('source.zip', uni.SOURCE_SHA)):
        if sha256(uni.CACHE / name) != hash_value:
            raise ValueError(f'The pinned UniDepth artifact changed: {name}.')
    rgb_file = data.rgb_cache()
    device = torch.device('cuda')
    vision = dino.load_model(dino_paths.CHECKPOINT, dino_paths.SOURCE, device, torch.bfloat16)
    depth = uni.init_model()
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    raw_frames = frames.ravel()
    rgb_features = np.empty((len(forms), len(raw_frames), dino.DIMENSION), dtype=np.float32)
    outline_features = []
    depth_features = np.empty((len(forms), len(raw_frames), len(uni.FIELDS)), dtype=np.float64)
    visible = []
    torch.cuda.reset_peak_memory_stats()
    step = max(batch // len(forms), 1)
    for start in range(0, len(raw_frames), step):
        end = min(start + step, len(raw_frames))
        packed = [augment(pixels, forms) for pixels in rgb_file[raw_frames[start:end]]]
        transformed = np.stack([x[0] for x in packed])
        visible.extend(x[1] for x in packed)
        flat = transformed.reshape(-1, *transformed.shape[-3:])
        pixels = torch.from_numpy(flat).to(device).permute(0, 3, 1, 2)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            records = depth.infer(pixels)
        fields = [records['depth'][:, 0], records['points'].permute(0, 2, 3, 1), records['intrinsics'], records['confidence'][:, 0]]
        fields = [x.float().cpu().numpy() for x in fields]
        measured = np.stack([uni.describe(*row) for row in zip(flat, *fields, strict=True)])
        depth_features[:, start:end] = measured.reshape(end - start, len(forms), -1).transpose(1, 0, 2)
        tokens = vision.forward_features(((pixels.float() / 255 - mean) / std).to(torch.bfloat16))['x_norm_clstoken']
        rgb_features[:, start:end] = tokens.float().cpu().numpy().reshape(end - start, len(forms), -1).transpose(1, 0, 2)
        outline_features.extend(np.stack([foreground_features(x) for x in row]) for row in transformed)
        if end % (step * 50) == 0 or end == len(raw_frames):
            print(f'[{split}] {end}/{len(raw_frames)} original views × {len(forms)} single-image conditions.', flush=True)
    values = {'rgb': rgb_features, 'depth': depth_features, 'outline': np.stack(outline_features).transpose(1, 0, 2)}
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ValueError('Transformed features contain invalid values.')
    path = OUTPUT / f'{split}-cut-features.npz'
    np.savez_compressed(path, frames=frames, forms=forms, visible=np.array(visible).reshape(*frames.shape, 3),
                        **{k: v.reshape(len(forms), *frames.shape, -1) for k, v in values.items()})
    atomic_json(path.with_suffix('.json'), {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                'archive_sha256': sha256(path), 'dino_sha256': dino.HF_SHA, 'depth_sha256': uni.MODEL_SHA,
                'forms': list(forms), 'gib_peak': torch.cuda.max_memory_allocated() / 2**30,
                'original_views': len(raw_frames), 'images_per_prediction': 1, 'test_evaluations': 0})


def read_transformed(data, split, frames, forms):
    path = OUTPUT / f'{split}-cut-features.npz'
    sign = read_json(path.with_suffix('.json'))
    if (sign['archive_sha256'] != sha256(path) or sign['dataset'] != data.fingerprint or sign['source_sha256'] != sha256(__file__)
            or sign['forms'] != list(forms) or sign['test_evaluations'] != 0):
        raise ValueError('The cut features have a different source, split, or content.')
    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['frames'], frames)
        np.testing.assert_array_equal(archive['forms'], forms)
        bank = {k: archive[k] for k in ('rgb', 'outline', 'depth')}
        visible = archive['visible']
    np.testing.assert_array_equal(visible[..., 1] + visible[..., 2], visible[..., 0])
    np.testing.assert_array_equal(visible[..., 1], visible[..., 0] // 2)
    if any(x.shape[:3] != (len(forms), *frames.shape) for x in bank.values()):
        raise ValueError('The transformed inputs are incomplete.')
    return [{key: x[j] for key, x in bank.items()} for j in range(len(forms))], visible, sign


def full_banks(data):
    slots, frames, u = train_indices(data)
    d = depth_cache.load_uni(depth_cache.OUTPUT / 'unidepth-dev.npz', data.view_indices[data.val])
    stamp = read_json(depth_cache.OUTPUT / 'unidepth-dev.json')
    if stamp['feature_sha256'] != sha256(depth_cache.OUTPUT / 'unidepth-dev.npz') or stamp['test_evaluations'] != 0:
        raise ValueError('The signed full-image UniDepth development cache changed.')
    rgb, outline, rgb_hash = uni.common.rgb_inputs(data)
    i = data.train[:, None], slots
    return ({'rgb': rgb[1][i], 'outline': outline[i], 'depth': u},
            {'rgb': rgb[1][data.val], 'outline': outline[data.val], 'depth': d}, frames,
            {'dino_full_sha256': rgb_hash, 'outline_sha256': sha256(uni.common.FOREGROUND),
             'unidepth_development_sha256': stamp['feature_sha256']})


def fit_predict(fit, query, labels, geometry_weight):
    # All three repeated views of the feature below are the same full-image CLS input.
    # The existing visual kernel's weights therefore sum to the one full-image feature.
    left, right = surface.visual_kernel([fit['rgb']] * 3, [query['rgb']] * 3)
    for key, w in (('outline', .4), ('depth', geometry_weight)):
        if w:
            kl, kr = kernels.numeric_kernel(fit[key], query[key])
            left, right = left + w * kl, right + w * kr
    value, _ = uni.common.readout(left, right, np.log1p(labels.astype(np.float64)))
    return np.expm1(value.clip(0., 9.3)).reshape(*query['rgb'].shape[:2], 2)


def summarize(pred, original, truth):
    relative = pred / original.clip(.001)
    return {'mae_same_object_ml_kcal': np.abs(pred - truth).mean((0, 1)).tolist(),
            'mae_hypothetical_half_ml_kcal': np.abs(pred - .5 * truth).mean((0, 1)).tolist(),
            'bias_same_object_ml_kcal': (pred - truth).mean((0, 1)).tolist(),
            'bias_hypothetical_half_ml_kcal': (pred - .5 * truth).mean((0, 1)).tolist(),
            'mean_abs_drift_vs_original_ml_kcal': np.abs(pred - original).mean((0, 1)).tolist(),
            'relative_to_original_p25_median_p75': np.quantile(relative, (.25, .5, .75), axis=(0, 1)).tolist()}


def pairs(left, right, original, truth):
    total = left + right
    drift = np.abs(.5 * (left + right) - original).mean((0, 1))
    return {'two_halves_sum_relative_to_uncut_prediction_median': np.median(total / original.clip(.001), axis=(0, 1)).tolist(),
            'two_halves_sum_mae_vs_full_truth_ml_kcal': np.abs(total - truth).mean((0, 1)).tolist(),
            'mean_abs_left_right_disagreement_ml_kcal': np.abs(left - right).mean((0, 1)).tolist(),
            'mean_drift_of_average_vs_uncut_ml_kcal': drift.tolist()}


def evaluate(data):
    original_train, original_dev, train_frames, sources = full_banks(data)
    bank, visible, signed = read_transformed(data, 'development', data.view_indices[data.val], FORMS)
    labels = data.targets[data.train]
    truth = data.targets[data.val, None].astype(np.float64)
    details = {}
    ledger = []
    for config, weight in CONFIGS.items():
        uncropped = fit_predict(original_train, original_dev, labels, weight)
        forecasts = {'full': uncropped, **{name: fit_predict(original_train, values, labels, weight)
                                           for name, values in zip(FORMS, bank, strict=True)}}
        details[config] = {'condition': {name: summarize(prediction, uncropped, truth) for name, prediction in forecasts.items()},
                           'pair_without_framing': pairs(forecasts['left'], forecasts['right'], uncropped, truth),
                           'pair_with_framing': pairs(forecasts['left-reframed'], forecasts['right-reframed'], uncropped, truth)}
        for name, prediction in forecasts.items():
            for row, identity in enumerate(data.val):
                for j, view in enumerate(data.objects[identity]['views']):
                    volume, energy = prediction[row, j]
                    ledger.append({'model': config, 'condition': name, 'object_id': data.objects[identity]['object_id'],
                                   'rgb_member': view, 'volume_ml': float(volume), 'energy_kcal': float(energy),
                                   'truth_ml': float(truth[row, 0, 0]), 'truth_kcal': float(truth[row, 0, 1]),
                                   'foreground_full_pixels': int(visible[row, j, 0]),
                                   'foreground_left_pixels': int(visible[row, j, 1]),
                                   'foreground_right_pixels': int(visible[row, j, 2])})
    path = OUTPUT / 'paired-cut-predictions.csv'
    save_csv(path, ledger)
    atomic_json(OUTPUT / 'results.json', {'dataset': data.fingerprint, 'source_sha256': sha256(__file__),
                'fitted_from_full_original_training_images': train_frames.size, 'train_objects': len(data.train),
                'original_development_images': len(data.val) * VIEWS, 'development_objects': len(data.val),
                'predictions_per_condition': len(data.val) * VIEWS, 'images_per_prediction': 1, 'test_evaluations': 0,
                'ledger_sha256': sha256(path), 'visible_fraction_max_delta_from_half': float(np.max(np.abs(visible[..., 1] / visible[..., 0] - .5))),
                'unmodified_features': sources, 'development_features_sha256': signed['archive_sha256'], 'results': details})
    print({name: {'same_object': result['condition']['left']['mae_same_object_ml_kcal'],
                  'hypothetical_half': result['condition']['left']['mae_hypothetical_half_ml_kcal'],
                  'relative_sum': result['pair_without_framing']['two_halves_sum_relative_to_uncut_prediction_median']}
           for name, result in details.items()}, flush=True)


def run(stage, batch):
    data = Development.load(uni.common.PREPARED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if stage == 'evaluate':
        evaluate(data)
        return
    split = 'training' if stage == 'extract-train' else 'development'
    path = OUTPUT / f'{split}-cut-features.npz'
    if path.exists():
        raise FileExistsError(path)
    frames, forms = (train_indices(data)[1], FORMS[:2]) if split == 'training' else (data.view_indices[data.val], FORMS)
    extract(data, split, frames, forms, batch)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('extract-dev', 'extract-train', 'evaluate'))
    cli.add_argument('--batch', type=int, default=24)
    args = cli.parse_args()
    run(args.stage, args.batch)
