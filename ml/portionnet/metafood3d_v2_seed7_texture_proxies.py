"""Measure masked repetition and component-size proxies in original one-image crops."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_crop_detail import PIXELS, native_pixels
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_seed7_density_gate import SEED
from .metafood3d_v2_under30 import Development, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-seed7-texture-proxy-v1')
CV_ENV = Path('.cache/official-moge2/deps')
CALIBERS = (224, 336)
PYRAMID = (.8, 1.6, 3.2, 6.4, 12.8)
LAGS = (3, 5, 8, 12, 18, 27)
LOBES = (8., 16., 28.)


def autocorrelation(cv, texture, mask):
    value = cv.resize(texture, (112, 112), interpolation=cv.INTER_AREA)
    valid = cv.resize(mask.astype(np.uint8), (112, 112), interpolation=cv.INTER_NEAREST) > 0
    rows = []
    for lag in LAGS:
        diagonal = max(1, round(lag / np.sqrt(2.)))
        results = []
        for dy, dx in ((0, lag), (lag, 0), (diagonal, diagonal), (diagonal, -diagonal)):
            y = slice(dy, 112)
            y_ = slice(0, 112 - dy)
            x = slice(max(0, dx), 112 + min(0, dx))
            x_ = slice(max(0, -dx), 112 - max(0, dx))
            shared = valid[y, x] & valid[y_, x_]
            first, second = value[y, x][shared], value[y_, x_][shared]
            if len(first) < 32:
                results.append(0.)
                continue
            first, second = first - first.mean(), second - second.mean()
            denominator = float((np.linalg.norm(first) * np.linalg.norm(second)).clip(1.e-6))
            results.append(float(np.dot(first, second)) / denominator)
        rows.extend((max(results), np.mean(results), np.std(results)))
    return rows


def describe(cv, frame, kernels, base_mask):
    foreground = base_mask
    distance = cv.distanceTransform(foreground.astype(np.uint8), cv.DIST_L2, 3)
    area = int(foreground.sum())
    interior = distance > 5.
    if interior.sum() < 30:
        interior = foreground
    luminance = cv.cvtColor(frame, cv.COLOR_RGB2GRAY).astype(np.float32) / 255
    gaussian = [cv.GaussianBlur(luminance, (0, 0), sigma) for sigma in PYRAMID]
    values = [np.log1p(area), np.log1p(np.percentile(distance[foreground], [25., 50., 90.])).tolist()]
    lobes = []
    for cutoff, kernel in zip(LOBES, kernels['lobe'], strict=True):
        local = distance >= cv.dilate(distance, kernel) - 1.e-4
        local &= distance >= cutoff
        # Collapse plateaus to one maximum to keep flat narrow regions from inflating the count.
        n, _, stats, _ = cv.connectedComponentsWithStats(local.astype(np.uint8), connectivity=8)
        components = int(cv.connectedComponents((distance >= cutoff).astype(np.uint8))[0] - 1)
        lobes.extend((np.log1p(n - 1), np.log1p(components), np.log1p(int(stats[1:, -1].sum()))))
    spatial = []
    for first, second, sigma, kernel in zip(gaussian[:-1], gaussian[1:], PYRAMID[:-1], kernels['texture'], strict=True):
        band = first - second
        usable = distance > max(2., 2. * sigma)
        if usable.sum() < 30:
            usable = interior
        subset = band[usable]
        rms = np.sqrt(np.mean(subset ** 2))
        floor = max(.006, 1.4 * float(rms))
        positive = (band >= cv.dilate(band, kernel) - 1.e-5) & (band >= floor) & usable
        negative = (band <= cv.erode(band, kernel) + 1.e-5) & (band <= -floor) & usable
        parts = [int(cv.connectedComponents(candidate.astype(np.uint8))[0] - 1) for candidate in (positive, negative)]
        spatial.extend((float(rms), float(np.mean(np.abs(subset) > floor)), *np.log1p(parts),
                        np.log1p(sum(parts) * (10000. / area))))
    repeat = autocorrelation(cv, gaussian[1] - gaussian[3], interior)
    return [values[0], *values[1], *lobes, *spatial, *repeat]


def run(data, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    source, source_sha = native_pixels(data, 336, PIXELS)
    frames = np.load(source, mmap_mode='r', allow_pickle=False)
    if frames.shape != (len(data.objects) * VIEWS, 336, 336, 3) or frames.dtype != np.uint8:
        raise ValueError('Expected 10,140 aligned one-image native crops.')
    sys.path.append(str(CV_ENV.resolve()))
    import cv2 as cv

    cv.setNumThreads(1)
    kernels = {'lobe': [cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n)) for n in (9, 17, 31)],
               'texture': [cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n)) for n in (3, 5, 9, 15)]}

    def compute(index):
        frame = np.asarray(frames[index])
        mask = frame.max(-1) > 2
        if not mask.any():
            raise ValueError(f'An original crop is empty at row {index}.')
        small = cv.resize(frame, (224, 224), interpolation=cv.INTER_AREA)
        matched = cv.resize(small, (336, 336), interpolation=cv.INTER_LINEAR)
        # Keep silhouette geometry identical and only remove high spatial frequencies in the control.
        return [describe(cv, image, kernels, mask) for image in (matched, frame)]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = []
        for index, values in enumerate(pool.map(compute, range(len(frames)), buffersize=96), 1):
            records.append(values)
            if index % 1024 == 0 or index == len(frames):
                print(f'Extracted native and matched-bandwidth texture proxies {index}/{len(frames)}.', flush=True)
    descriptors = np.asarray(records, dtype=np.float32)
    if not np.isfinite(descriptors).all():
        raise ValueError('Invalid RGB texture proxies.')
    path = output / 'descriptors.npz'
    np.savez(path, values=descriptors.reshape(len(data.objects), VIEWS, 2, -1), indices=data.view_indices,
             train_ids=data.train, dev_ids=data.val, pair_pixels=CALIBERS)
    atomic_json(output / 'descriptors.json', {'seed': SEED, 'dataset': data.fingerprint, 'images_per_prediction': 1,
                'test_evaluations': 0, 'source_sha256': sha256(Path(__file__)), 'crop_sha256': source_sha,
                'sha256': sha256(path), 'opencv': cv.__version__, 'descriptors': ['foreground and distance scales',
                'silhouette lobes and high-distance components', 'interior multiscale signed peaks',
                'interior orientation-averaged texture autocorrelation'], 'shape': list(descriptors.shape),
                'control': 'same native crop reduced to 224 pixels and restored on the same silhouette support'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(Development.load(PREPARED), args.output, args.workers)
