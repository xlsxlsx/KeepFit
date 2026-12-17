"""Check whether image-only focal length and depth cancel a real digital zoom operation."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import metafood3d_v2_moge_features as geometry
from . import metafood3d_v2_phase8_resize_features as raster
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = Path('research/portionnet/portionnet-camera-stability-metric-v1')
VARIANTS = ('original', 'zoom-out080', 'zoom-in125')
FEATURES = geometry.FEATURE_NAMES
DESIGNS = {
    'pixel': (23, 26, 27),
    'predicted-camera': (23, 28, 6, 26, 27),
    'metric-geometry': (18, 19, 20, 21, 15, 16, 17, 26, 27),
}
PENALTIES = (0., .5, 2., 8.)


@torch.inference_mode()
def extract(data, batch_size):
    torch.set_num_threads(2)
    device = torch.device('cuda')
    if not device.type == 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('This measurement needs the existing CUDA geometry runtime.')
    lock = {'dataset': data.fingerprint, 'source_sha256': sha256(__file__), 'weights_sha256': sha256(geometry.WEIGHT),
            'transform_sha256': sha256(raster.__file__), 'tokens': 400, 'batch_size': batch_size,
            'train_policy': 'first of three signed slots for each training item', 'dev_policy': 'fixed slot 3',
            'variants': list(VARIANTS), 'historical_test_evaluations': 0}
    cache = OUTPUT / 'zoom-metric-features.npz'
    certificate = OUTPUT / 'features.json'
    if cache.exists() and certificate.exists():
        if read_json(certificate) != {**lock, 'archive_sha256': sha256(cache)}:
            raise ValueError('The extracted geometry provenance changed.')
        return
    assert lock['weights_sha256'] == geometry.WEIGHT_HASH
    train, slots = raster.index(data, 'train')
    all_ids = np.r_[train, data.val]
    chosen = np.r_[slots[:, 0], np.full(len(data.val), 3)]
    frame = data.view_indices[all_ids, chosen]
    rgb = data.rgb_cache()
    model = geometry.load_model(geometry.WEIGHT, geometry.DEPENDENCIES, device)
    detections = np.zeros((len(VARIANTS), len(frame), len(FEATURES)), np.float32)
    outline = np.zeros((len(VARIANTS), len(frame), 4), np.float32)
    effective_zoom = np.ones((len(VARIANTS), len(frame)), np.float32)
    for condition, name in enumerate(VARIANTS):
        for start in range(0, len(frame), batch_size):
            rows = slice(start, min(start + batch_size, len(frame)))
            images = torch.from_numpy(np.array(rgb[frame[rows]], copy=True)).to(device).permute(0, 3, 1, 2).float().div_(255)
            images, scales = raster.transform(images, name)
            _, silhouette = raster.silhouette(images)
            block = model.infer(images, num_tokens=400, apply_mask=False, use_fp16=True)
            pixels = images.permute(0, 2, 3, 1).mul(255).round().byte().cpu().numpy()
            arrays = {k: value.cpu().numpy() for k, value in block.items()}
            detections[condition, rows] = np.stack([geometry.measure(im, arrays, i) for i, im in enumerate(pixels)])
            outline[condition, rows] = silhouette.cpu().numpy()
            effective_zoom[condition, rows] = scales.cpu().numpy()
        print(f'MoGe2 {name}: {len(frame)} single images.', flush=True)
    if np.any(detections[..., 0] < .90) or np.any(detections[..., 2:4] <= 0.):
        raise ValueError('A zoom variant failed to return metric geometry coverage.')
    np.savez_compressed(cache, ids=all_ids, frames=frame, slots=chosen, features=detections,
                        outline=outline, effective_zoom=effective_zoom)
    atomic_json(certificate, {**lock, 'archive_sha256': sha256(cache)})


def camera_statistics(cues, silhouette, scale):
    log_f = .5 * np.log(cues[..., 2] * cues[..., 3])
    log_d = cues[..., 6]
    log_p = .5 * silhouette[..., 0]
    expected = np.log(scale)
    output = {}
    for i, name in enumerate(VARIANTS[1:], 1):
        active = np.abs(expected[i]) >= np.log(1.08)
        estimates = {'digital_zoom': expected[i], 'pixel_length': log_p[i] - log_p[0],
                     'focal': log_f[i] - log_f[0], 'distance': log_d[i] - log_d[0]}
        estimates['area_length'] = estimates['pixel_length'] + estimates['distance'] - estimates['focal']
        estimates['bbox_volume'] = cues[i, :, 18] - cues[0, :, 18]
        estimates['projected_area_volume'] = 1.5 * (cues[i, :, 19] - cues[0, :, 19])
        estimates['relief_volume'] = cues[i, :, 20] - cues[0, :, 20]
        output[name] = {'strongest_supported_zoom_objects': int(active.sum()),
                        'fractional_response_midpoint_pct': {k: float(100 * np.expm1(np.median(v[active]))) for k, v in estimates.items()},
                        'median_absolute_drift_pct': {k: float(100 * np.median(np.abs(np.expm1(v[active])))) for k, v in estimates.items()}}
    return output


def predict(known, held, targets, penalty):
    x = known[0]
    low, center, high = np.quantile(x, (.05, .5, .95), axis=0)
    spread = ((high - low) / 3.2897).clip(.03)
    a, b = [((v - center) / spread).clip(-6., 6.) for v in (known, held)]
    delta = (a[1:] - a[:1]).reshape(-1, a.shape[-1])
    base = a[0]
    label = np.log1p(targets)
    intercept = label.mean()
    avg = base.mean(axis=0)
    centered = base - avg
    gram = (centered.T @ centered) / len(base) + penalty * (delta.T @ delta) / len(delta)
    ridge = np.eye(base.shape[-1]) * .025
    w = np.linalg.solve(gram + ridge, centered.T @ (label - intercept) / len(base))
    return np.expm1(((b - avg) @ w + intercept).clip(0., 9.3))


def score(p, y):
    errors = np.abs(p - y[None])
    return {'mae_ml': errors.mean(1).tolist(), 'original_mape_pct': float(100 * (errors[0] / y).mean()),
            'zoom_drift_ml': float(np.abs(p[1:] - p[:1]).mean())}


def evaluate(data):
    cache = OUTPUT / 'zoom-metric-features.npz'
    certificate = OUTPUT / 'features.json'
    stamp = read_json(certificate)
    if stamp['archive_sha256'] != sha256(cache) or stamp['dataset'] != data.fingerprint:
        raise ValueError('Geometry archive receipt is missing or mismatched.')
    nt = len(data.train)
    with np.load(cache, allow_pickle=False) as pack:
        ids, frames, slots = (pack[k] for k in ('ids', 'frames', 'slots'))
        cue, silhouette, zoom = (pack[k].astype(np.float64) for k in ('features', 'outline', 'effective_zoom'))
    np.testing.assert_array_equal(ids, np.r_[data.train, data.val])
    np.testing.assert_array_equal(frames, data.view_indices[ids, slots])
    aspect = silhouette[..., 1:2] - silhouette[..., 2:3]
    features = np.concatenate((cue, silhouette, aspect, np.log(cue[..., 2:4]).mean(-1, keepdims=True)), axis=-1)
    train, dev = data.targets[ids, 0].astype(np.float64)[:nt], data.targets[ids, 0].astype(np.float64)[nt:]
    oof, table, valid = {}, {}, {}
    folds = [tuple(np.searchsorted(data.train, a) for a in row) for row in data.folds(7)]
    for label, columns in DESIGNS.items():
        fit, held = features[:, :nt, columns], features[:, nt:, columns]
        raw = np.full_like(fit[..., 0], np.nan)
        for weight in PENALTIES:
            p = raw.copy()
            for x, y in folds:
                p[:, y] = predict(fit[:, x], fit[:, y], train[x], weight)
            name = f'{label}-zoom-penalty-{weight:g}'
            oof[name] = p
            table[name] = score(p, train)
            if weight == 0.:
                baseline = p
            else:
                improve = np.abs(p[0] - train) - np.abs(baseline[0] - train)
                safe = (sum(improve[y].mean() < 0. for _, y in folds) >= 4 and improve.mean() < 0.
                        and table[name]['original_mape_pct'] <= table[f'{label}-zoom-penalty-0']['original_mape_pct'])
                if safe:
                    valid[name] = (label, weight)
    selection = min(valid, key=lambda k: table[k]['zoom_drift_ml'], default=None)
    lock = OUTPUT / 'training-lock.json'
    atomic_json(lock, {'feature_receipt_sha256': sha256(certificate), 'source_sha256': sha256(__file__),
                       'train_objects': nt, 'folds': 5, 'designs': DESIGNS, 'training_metrics': table,
                       'selected_candidate': selection, 'historical_test_evaluations': 0})
    forecasts = {}
    for label, columns in DESIGNS.items():
        fit, held = features[:, :nt, columns], features[:, nt:, columns]
        for weight in PENALTIES:
            forecasts[f'{label}-zoom-penalty-{weight:g}'] = predict(fit, held, train, weight)
    replay = OUTPUT / 'predictions.npz'
    np.savez_compressed(replay, development_ids=ids[nt:], frames=frames[nt:], **forecasts)
    summary = {'training_lock_sha256': sha256(lock), 'prediction_sha256': sha256(replay), 'checked_dev_objects': len(dev),
               'training_camera_response': camera_statistics(cue[:, :nt], silhouette[:, :nt], zoom[:, :nt]),
               'dev_camera_response': camera_statistics(cue[:, nt:], silhouette[:, nt:], zoom[:, nt:]),
               'dev_readouts': {name: score(p, dev) for name, p in forecasts.items()}, 'historical_test_evaluations': 0}
    atomic_json(OUTPUT / 'results.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('extract', 'evaluate'))
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dataset = Development.load(PREPARED)
    if args.stage == 'extract':
        extract(dataset, args.batch)
    else:
        evaluate(dataset)
