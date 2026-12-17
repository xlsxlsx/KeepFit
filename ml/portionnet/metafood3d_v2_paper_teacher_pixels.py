"""Rerun the matched point-cloud contrasts with trainable image encoders."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_paper_teacher import BATCH, ACCUM, BatchData, train_arm
from .metafood3d_v2_paper_teacher_data import initial_backbone
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/portionnet-deep-teacher-pixels-v1')
ARMS = ('dual-no-distill', 'dual-correct', 'dual-wrong')
VIEW_SLOTS = (1, 4, 7, 11, 14, 17)


def run(args):
    args.use_pixels, args.arms = True, ARMS
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = Development.load(PREPARED)
    batches = BatchData(data, device, None, True)
    batches.train = (data.train[:, None] * VIEWS + np.array(VIEW_SLOTS)).ravel()
    weights = initial_backbone()
    protocol = {'dataset': data.fingerprint, 'source_sha256': sha256(Path(__file__)),
                'train_source_sha256': sha256(Path(__file__).with_name('metafood3d_v2_paper_teacher.py')),
                'training_objects': len(data.train), 'development_objects': len(data.val),
                'training_views': len(batches.train), 'development_views': len(batches.dev),
                'training_original_view_slots': list(VIEW_SLOTS), 'epochs_fixed_before_development': args.epochs,
                'batch': BATCH, 'accumulation': ACCUM, 'backbone_trainable': True,
                'rgb_backbone': 'ImageNet ViT-B/16 and ResNet18, both fully trainable',
                'distillation_policy': 'detached training-only PointNet targets, wrong within-class permutation',
                'distillation_weight': .5, 'pointcloud_batches_per_10': 7,
                'arm_order': list(ARMS), 'seeds': list(args.seeds), 'historical_test_evaluations': 0}
    path = args.output / 'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('The pixel replay must match its registered protocol.')
    atomic_json(path, protocol)
    atomic_json(args.output / 'wrong-donors.json', batches.donor_audit)
    for seed in args.seeds:
        for arm in ARMS:
            train_arm(args, batches, seed, arm, protocol, weights)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seeds', type=int, nargs='+', default=(7,))
    opts = parser.parse_args()
    if opts.epochs < 1:
        parser.error('The number of epochs must be positive.')
    run(opts)
