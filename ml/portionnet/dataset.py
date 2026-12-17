"""Object-paired images and normalized clouds with preserved metric scale."""
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import ColorJitter, functional as image_ops

from .common import fingerprint, read_json, sha256


def image_tensor(image, training=False):
    image = ImageOps.exif_transpose(image).convert('RGB')
    image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR, color=(0, 0, 0))
    if training:
        if random.random() < 0.5:
            image = ImageOps.mirror(image)
        image = ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1)(image)
    tensor = image_ops.to_tensor(image)
    return image_ops.normalize(tensor, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def load_dataset(path, verify_files=True):
    root = Path(path).resolve()
    data = read_json(root / 'dataset.json')
    expected = data['fingerprint']
    if fingerprint({key: value for key, value in data.items() if key != 'fingerprint'}) != expected:
        raise ValueError('Dataset metadata fingerprint mismatch.')
    groups, checked = {}, set()
    for row in data['rows']:
        group = row['group_id']
        if group in groups and groups[group] != row['split']:
            raise ValueError('Object-group leakage detected.')
        groups[group] = row['split']
        if not verify_files:
            continue
        for path, key in [(Path(row['rgb_path']), 'rgb_sha256'), (root / row['pointcloud_path'], 'pointcloud_sha256')]:
            identity = (str(path), row[key])
            if identity not in checked and sha256(path) != row[key]:
                raise ValueError(f'Data changed after preparation: {path}')
            checked.add(identity)
    return data


class FoodPairs(Dataset):
    def __init__(self, root, data, split, seed=42, epoch=0, augment=True):
        self.root = Path(root)
        self.rows = [row for row in data['rows'] if row['split'] == split]
        self.training = split == 'train' and augment
        self.seed, self.epoch = seed, epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row['rgb_path']) as image:
            rgb = image_tensor(image, self.training)
        points = np.load(self.root / row['pointcloud_path'], allow_pickle=False)
        salt = f"{row['sample_id']}:{self.seed if self.training else 0}:{self.epoch if self.training else 0}"
        seed = int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(seed)
        choice = rng.choice(len(points), 1024, replace=len(points) < 1024)
        return {
            'image': rgb, 'points': torch.from_numpy(points[choice].copy()),
            'scale': torch.tensor(row['scale_xyz_m'], dtype=torch.float32),
            'label': row['label'],
            'targets': torch.tensor([row['volume_ml'], row['energy_kcal']], dtype=torch.float32),
            'sample_id': row['sample_id'], 'group_id': row['group_id'],
        }


class MergedBatchSampler(Sampler):
    """Avoid a one-item BatchNorm batch without dropping any training samples."""
    def __init__(self, size, batch_size, seed):
        if size < 2 or batch_size < 2:
            raise ValueError('Training needs at least two samples and batch_size >= 2.')
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(size, generator=generator).tolist()
        self.batches = [order[start:start + batch_size] for start in range(0, size, batch_size)]
        if len(self.batches[-1]) == 1 and len(self.batches) > 1:
            self.batches[-2].extend(self.batches.pop())

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        return iter(self.batches)
