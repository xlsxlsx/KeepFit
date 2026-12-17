"""Read RGB and training-only geometry for the joint nutrition study."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .common import read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_direct_geometry_labels import load_geometry
from .metafood3d_v2_joint_geometry_nutrition_model import BOX_TO_ML, SHAPE_FEATURES
from .metafood3d_v2_mesh_scale_data import OUTPUT as SCALE_STUDY, archive_weights, partition, verify_archive
from .metafood3d_v2_under25 import SCRATCH
from .metafood3d_v2_under25_macros import workbook_macros
from .metafood3d_v2_under30 import Development, OUTPUT as RGB_STUDY, VIEWS, foreground_cache, foreground_features
from .metafood3d_v2_under30_rgb import ASSETS, native_crop


OUTPUT = Path('research/portionnet/metafood3d-v2-joint-geometry-nutrition-v1')
PARENT = RGB_STUDY / 'runs/spatial_crop_full_tune/best.pt'


class Inputs:
    def __init__(self, prepared, assets, split_source):
        self.data = data = Development.load(prepared)
        self.index = read_json(prepared / 'dataset.json')
        self.archive = verify_archive(self.index)
        with ZipFile(self.archive) as archive:
            self.weights = archive_weights(archive, self.index)
        self.split = partition(self.index, self.weights)
        if self.split != read_json(split_source):
            raise ValueError('Expected the original development split and recorded large-specimen benchmark')
        identities = [row['object_id'] for row in data.objects]
        for local, global_key in ((data.train, 'train'), (data.val, 'development')):
            if [identities[i] for i in local] != [self.index['objects'][i]['object_id'] for i in self.split[global_key]]:
                raise ValueError('Native crops do not match the locked specimen order')
        self.raw = data.rgb_cache()
        crop_file = assets / 'native-crops.npy'
        record = read_json(crop_file.with_suffix('.json'))
        if record['dataset_fingerprint'] != data.fingerprint or sha256(crop_file) != record['sha256']:
            raise ValueError('The original single-view RGB crop cache changed')
        self.crop_sha256 = record['sha256']
        self.crops = np.load(crop_file, mmap_mode='r', allow_pickle=False)
        if self.crops.shape != (len(data.objects) * VIEWS, 224, 224, 3):
            raise ValueError('Expect twenty image crops per development object')
        self.outline = foreground_cache(data, RGB_STUDY)[..., :SHAPE_FEATURES]

    def original_frames(self, indices):
        crop_ids = (np.asarray(indices)[:, None] * VIEWS + np.arange(VIEWS)).ravel()
        return (np.asarray(self.raw[self.data.view_indices[indices].ravel()]), np.asarray(self.crops[crop_ids]),
                self.outline[indices].reshape(-1, SHAPE_FEATURES))

    def holdout_frames(self):
        held = self.split['large_holdout']
        rows = [self.index['objects'][i] for i in held]
        images = self.raw[(np.array([row['first_view'] for row in rows])[:, None] + np.arange(VIEWS)).ravel()]
        paths = [(view, crc) for row in rows for view, crc in zip(row['views'], row['view_crc32'], strict=True)]
        with ZipFile(self.archive) as archive, ThreadPoolExecutor(max_workers=6) as pool:
            def decode(item):
                member, crc = item
                if f'{archive.getinfo(member).CRC:08x}' != crc:
                    raise ValueError(f'A holdout RGB view changed: {member}')
                with Image.open(BytesIO(archive.read(member))) as image:
                    return native_crop(image)
            crops = np.stack(list(pool.map(decode, paths, buffersize=24)))
        outlines = np.stack([foreground_features(frame)[:SHAPE_FEATURES] for frame in images])
        return images, crops, outlines

    def amounts(self, indices, *, heldout=False):
        data = self.data
        if heldout:
            rows = self.index['objects']
            requested = SimpleNamespace(root=data.root, objects=rows, train=indices)
            volumes = np.asarray([rows[i]['targets'] for i in indices], dtype=np.float32)
            weights = self.weights[indices].astype(np.float32)
        else:
            requested = replace(data, train=indices)
            volumes = data.targets[indices]
            indices_global = self.data.view_indices[indices, 0] // VIEWS
            weights = self.weights[indices_global].astype(np.float32)
        nutrients, fingerprint = workbook_macros(SimpleNamespace(data=requested))
        if (not np.isfinite(weights).all() or (weights <= 0).any()
                or np.any(nutrients.sum(1) > (weights + .015))):
            raise ValueError('Inconsistent original weight or macro labels')
        return np.column_stack((volumes[:, 0], weights, volumes[:, 1], nutrients)), fingerprint


def training_tensors(inputs, device, depth_root=SCRATCH):
    data = inputs.data
    frames = tuple(torch.from_numpy(x).to(device) for x in inputs.original_frames(data.train))
    amount, workbook_hash = inputs.amounts(data.train)
    amount = torch.as_tensor(amount, dtype=torch.float32, device=device)
    labels = torch.as_tensor(data.classes[data.train], dtype=torch.long, device=device)
    depth_inputs = SimpleNamespace(data=data, tensor=lambda x: torch.as_tensor(x, dtype=torch.float32, device=device))
    dims, depth, support, provenance = load_geometry(depth_inputs, depth_root)
    mean = (depth * support).sum() / support.sum()
    spread = (((depth - mean).square() * support).sum() / support.sum()).sqrt().clamp_min(.01)
    depth = (depth - mean) / spread
    mask = []
    for batch in frames[0].split(256):
        support_rgb = F.avg_pool2d((batch.amax(-1) > 2).float().unsqueeze(1), 8)[:, 0]
        mask.append(support_rgb >= .55)
    mask = torch.cat(mask)
    iou = (mask & support.bool()).sum() / (mask | support.bool()).sum().clamp_min(1)
    outline = frames[-1]
    share = amount[:, 3:] / amount[:, 1:2]
    share = torch.cat((share, 1 - share.sum(1, keepdim=True)), dim=1).clamp_min(.001)
    share = share / share.sum(1, keepdim=True)
    by_class = F.one_hot(labels, len(data.labels)).float().T
    density = (amount[:, 1] / amount[:, 0]).clamp(.03, 9.).log()
    prior_target = torch.column_stack((density, share))
    prior = (by_class @ prior_target + .7 * prior_target.mean(0)) / (by_class.sum(1, keepdim=True) + .7)
    # These shared initialization terms come from portions and RGB alone.
    start_length = (amount[:, 0].median() / (.55 * BOX_TO_ML)).log() / 3.
    setup = {'shape_mean': outline.mean(0).cpu(), 'shape_std': outline.std(0, unbiased=False).clamp_min(.025).cpu(),
             'length_offset': start_length.cpu(), 'category_prior': prior.cpu()}
    geometric_fit = amount[:, 0] / (BOX_TO_ML * dims.sum(1).exp())
    evidence = {**provenance, 'workbook_sha256': workbook_hash, 'native_crops_sha256': inputs.crop_sha256,
                'depth_mean': float(mean), 'depth_std': float(spread), 'raw_rgb_depth_support_iou': float(iou),
                'labeled_point_clouds': len(dims), 'labeled_depth_frames': len(depth),
                'training_fraction_beyond_1_of_box': float((geometric_fit > 1.).float().mean()),
                'median_training_fill_fraction': float(geometric_fit.median())}
    return frames, (amount, labels, dims, depth, support), setup, evidence


def checkpoint_backbone(path):
    source = sha256(path)
    if source != read_json(path.with_name('summary.json'))['best_checkpoint_sha256']:
        raise ValueError('Warm RGB encoder checkpoint changed')
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if saved['config']['seed'] != 7:
        raise ValueError('Expected the seed-7 RGB encoder checkpoint')
    weights = {name.removeprefix('resnet.'): value.clone() for name, value in saved['encoder'].items()
               if name.startswith('resnet.')}
    return weights, source
