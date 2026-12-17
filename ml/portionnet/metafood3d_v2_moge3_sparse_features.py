"""Evaluate official MoGe-3 sparse refinement with a workspace-local runtime."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

from . import metafood3d_v2_moge_features as shared
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_moge3_dense_features import OFFICIAL_REVISION, WEIGHTS, WEIGHT_SHA256
from .metafood3d_v2_under30 import Development, VIEWS


RUNTIME = Path('.cache/moge3-runtime-inputs')
OUTPUT = Path('research/portionnet/metafood3d-v2-moge3-sparse-v1')
REFERENCE = Path('research/portionnet/metafood3d-v2-moge3-dense-v1')
SOURCE_REV = '74fbce054ebed49800de42d0ad0e83495065719a'
FLEX_REV = 'b2fadb29d41846c7981ade6801ffc689fae119cf'
UTILS_REV = '62f09d58509485564e24d5d9f6aac9ee9ebc0c37'


def runtime_source(root, dependencies, vendor):
    support = [dependencies / 'deps', dependencies / 'hub-deps', vendor]
    source = root / 'source'
    support += [source / f'MoGe-{SOURCE_REV}', source / f'FlexGEMM-{FLEX_REV}', source / f'utils3d-moge-{UTILS_REV}']
    for item in support:
        if not item.is_dir():
            raise FileNotFoundError(item)
        sys.path.insert(0, str(item.resolve()))
    work = root / f'triton-{vendor.name}'
    temporary = work / 'temporary'
    temporary.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(temporary.resolve())
    os.environ.setdefault('CC', str((vendor / 'triton/runtime/tcc/tcc.exe').resolve()))
    os.environ.setdefault('CUDA_PATH', str((vendor / 'triton/backends/nvidia').resolve()))
    os.environ.setdefault('TRITON_CACHE_DIR', str((work / 'kernel-cache').resolve()))
    os.environ.setdefault('FLEX_GEMM_AUTOTUNE_CACHE_PATH', str((work / 'flex-autotune.json').resolve()))
    os.environ.setdefault('FLEX_GEMM_AUTOTUNE_MODE', 'never')
    import triton
    from moge.model import v3

    if Path(v3.__file__).resolve().parents[2] != (source / f'MoGe-{SOURCE_REV}').resolve():
        raise ValueError('MoGe-3 source import is not from its pinned checkout.')
    return v3, triton.__version__


def load_sparse(args, device):
    backend, triton = runtime_source(args.runtime, args.dependencies, args.vendor)
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True, mmap=True)
    if len(checkpoint['model']) != 607 or not checkpoint['model_config'].get('refiner'):
        raise ValueError('Expected the full official MoGe-3 model, including the sparse refiner.')
    model = backend.MoGeModel(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model'], strict=True, assign=True)
    model = model.to(device).eval()
    model.infer = partial(model.infer, refine_steps=args.steps)
    meta = {'source_revision': SOURCE_REV, 'flexgemm_revision': FLEX_REV, 'utils_revision': UTILS_REV,
            'weights_release_revision': OFFICIAL_REVISION, 'weights_sha256': WEIGHT_SHA256,
            'source_hashes': {name: sha256(args.runtime / name) for name in ('moge.zip', 'flex-gemm.zip', 'utils3d-moge.zip')},
            'triton': triton, 'steps': args.steps, 'num_tokens': args.tokens, 'images_per_prediction': 1,
            'source_sha256': sha256(Path(__file__))}
    return model, meta


@torch.inference_mode()
def pilot(args, model, meta):
    data = Development.load(args.prepared)
    rgb = data.rgb_cache()
    rnd = np.random.default_rng(7)
    train = rnd.choice(data.train, size=min(args.objects, len(data.train)), replace=False)
    views = np.stack([rnd.choice(VIEWS, size=args.views, replace=False) for _ in train])
    rows = train[:, None] * VIEWS + views
    flat = data.view_indices[train[:, None], views].flatten()
    rgb_batches = np.split(flat, np.arange(args.batch, len(flat), args.batch))
    values = []
    elapsed = []
    for ids in rgb_batches:
        frames = np.array(rgb[ids], copy=True)
        tensors = torch.from_numpy(frames).to('cuda').permute(0, 3, 1, 2).float().div_(255.)
        start = time.perf_counter()
        pred = model.infer(tensors, num_tokens=args.tokens, apply_mask=False, use_fp16=True)
        out = {name: array.cpu().numpy() for name, array in pred.items()}
        values.extend(shared.measure(image, out, i) for i, image in enumerate(frames))
        elapsed.append((time.perf_counter() - start) / len(frames))
        print(f'Sparse training pilot {len(values)}/{len(flat)} views, {elapsed[-1]:.3f} s/image.', flush=True)
    features = np.asarray(values, dtype=np.float32).reshape(len(train), args.views, -1)
    if not np.isfinite(features).all() or (features[..., 0] <= 0).all():
        raise ValueError('Sparse model failed to predict finite foreground geometry.')
    reference = np.load(REFERENCE / 'moge-features.npy', allow_pickle=False)[rows]
    fields = [shared.FEATURE_NAMES.index(x) for x in ('axis_log_width', 'pca_log_box_ml', 'log_projected_area_m2', 'log_relief_volume_ml')]
    truth = np.log(data.targets[train, 0].clip(1.e-5))
    correlations = {}
    if len(train) >= 3:
        for tag, vector in (('sparse', features), ('dense', reference)):
            summary = np.median(vector[..., fields], 1)
            correlations[tag] = {shared.FEATURE_NAMES[field]: float(np.corrcoef(summary[:, i], truth)[0, 1])
                                 for i, field in enumerate(fields)}
    np.savez(args.output / 'pilot.npz', sparse=features, dense=reference, train_ids=train, view_numbers=views)
    atomic_json(args.output / 'pilot.json', {**meta, 'seed': 7, 'training_objects': len(train), 'train_rows': len(flat),
                'test_evaluations': 0, 'development_evaluations': 0, 'seconds_per_image': elapsed,
                'dataset': data.fingerprint, 'geometry_volume_log_correlations': correlations,
                'archive_sha256': sha256(args.output / 'pilot.npz'), 'gpu_peak_mib': torch.cuda.max_memory_allocated() / 2**20})


def run(args):
    torch.set_num_threads(4)
    if sha256(args.weights) != WEIGHT_SHA256:
        raise ValueError('Official MoGe-3 weights do not match the published hash.')
    args.output.mkdir(parents=True, exist_ok=True)
    model, info = load_sparse(args, torch.device('cuda'))
    if args.mode == 'pilot':
        pilot(args, model, info)
        return
    contract = args.output / 'sparse-extraction.json'
    if contract.exists() and read_json(contract) != info:
        raise ValueError('Sparse feature extraction specifies a different source or refinement count.')
    atomic_json(contract, info)
    archived = shared.WEIGHT_HASH, shared.load_model
    try:
        shared.WEIGHT_HASH = WEIGHT_SHA256
        shared.load_model = lambda *_: model
        shared.run(args)
    finally:
        shared.WEIGHT_HASH, shared.load_model = archived


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--runtime', type=Path, default=RUNTIME)
    cli.add_argument('--vendor', type=Path, default=RUNTIME / 'vendor')
    cli.add_argument('--prepared', type=Path, default=shared.PREPARED)
    cli.add_argument('--dependencies', type=Path, default=shared.DEPENDENCIES)
    cli.add_argument('--weights', type=Path, default=WEIGHTS)
    cli.add_argument('--output', type=Path, default=OUTPUT)
    cli.add_argument('--steps', type=int, choices=(1, 3), default=3)
    cli.add_argument('--tokens', type=int, default=1225)
    cli.add_argument('--batch', type=int, default=2)
    cli.add_argument('--mode', choices=('pilot', 'full'), default='pilot')
    cli.add_argument('--objects', type=int, default=16)
    cli.add_argument('--views', type=int, choices=range(1, 6), default=3)
    cli.add_argument('--device', default='cuda')
    cli.add_argument('--limit', type=int)
    run(cli.parse_args())
