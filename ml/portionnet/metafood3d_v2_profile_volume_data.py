"""Single-image silhouette measurements and immutable RGB inputs for volume fitting."""

from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_joint_geometry_nutrition_data import Inputs
from .metafood3d_v2_train import BACKBONES
from .metafood3d_v2_under30_fit import unit_chunks
from .metafood3d_v2_under30_nutrient import CropEncoder
from .metafood3d_v2_under30_rgb import ASSETS, WEIGHTS
from .metafood3d_v2_volume_fusion_data import HOLDOUT_SOURCE, OUTPUT as REFERENCE, PREPARED, VIEWS


OUTPUT = Path('research/portionnet/metafood3d-v2-profile-volume-v1')
CACHE = Path('.cache/metafood3d-v2-profile-volume-v1')
ANGLES = np.arange(8) * (np.pi / 8)
COS, SIN = np.cos(ANGLES), np.sin(ANGLES)
QUANTILES = (.0, .25, .50, .75, 1.)
PROFILE_DIM = 4 * len(QUANTILES)
OUTLINE_DIM = 15
BOX_TO_ML = 1_000_000.
PUBLIC_BACKBONES = {name: WEIGHTS / Path(model.url).name for name, model in BACKBONES.items()}


def outline_profile(frame):
    """Aggregate occupied widths and enclosing widths along eight in-plane axes."""
    y, x = np.nonzero(frame.max(axis=-1) > 2)
    area = len(x)
    if area < 1:
        raise ValueError('An input render has no foreground for a silhouette profile')
    x = x - x.mean()
    y = y - y.mean()
    root = np.sqrt(area)
    sections = []
    for co, si in zip(COS, SIN, strict=True):
        band = np.rint(y * co + x * si).astype(np.int32)
        band -= band.min()
        across = x * co - y * si
        counts = np.bincount(band)
        present = counts > 0
        low = np.full(len(counts), np.inf)
        high = np.full(len(counts), -np.inf)
        np.minimum.at(low, band, across)
        np.maximum.at(high, band, across)
        envelope = high[present] - low[present] + 1.
        sections.append([np.square(counts).sum() / (area * root),
                         np.square(envelope).sum() / (area * root),
                         counts.max() / root, present.sum() / root])
    return np.quantile(np.log(sections), QUANTILES, axis=0).ravel().astype(np.float32)


def profile_cache(inputs, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / 'profiles.npy'
    tag = path.with_suffix('.json')
    stamp = {'dataset': inputs.data.fingerprint, 'source_sha256': sha256(Path(__file__)),
             'angles': len(ANGLES), 'dimensions': PROFILE_DIM, 'rgb_sha256': inputs.index['cache_sha256']['rgb.npy']}
    if tag.exists() and path.exists():
        record = read_json(tag)
        if record['source'] == stamp and record['output_sha256'] == sha256(path):
            return np.load(path, allow_pickle=False), record
    n = len(inputs.data.objects)
    out = np.empty((n * VIEWS, PROFILE_DIM), dtype=np.float32)
    for j, views in enumerate(inputs.data.view_indices):
        out[j * VIEWS:(j + 1) * VIEWS] = np.stack([outline_profile(frame) for frame in inputs.raw[views]])
        if (j + 1) % 100 == 0:
            print(f'Computed original-scale silhouette profiles for {j+1}/{n} objects.', flush=True)
    part = path.with_suffix('.tmp.npy')
    np.save(part, out.reshape(n, VIEWS, PROFILE_DIM), allow_pickle=False)
    part.replace(path)
    record = {'source': stamp, 'output_sha256': sha256(path)}
    atomic_json(tag, record)
    return np.load(path, allow_pickle=False), record


def arrays(inputs, assets, cache, device):
    frozen, sources = [], {}
    backbone_sha = {name: sha256(path) for name, path in PUBLIC_BACKBONES.items()}
    shape = (len(inputs.data.objects), VIEWS, 1280)
    for name in ('crop', 'full'):
        path = assets / f'imagenet-{name}.npy'
        stamp = read_json(path.with_suffix('.json'))
        if stamp['dataset_fingerprint'] != inputs.data.fingerprint or stamp['checkpoints'] != backbone_sha:
            raise ValueError('Public cached embedding provenance does not match the data')
        value = np.load(path, allow_pickle=False)
        if value.shape != shape:
            raise ValueError('The public image embeddings do not match the original frames')
        frozen.append(torch.as_tensor(value, device=device))
        sources[name] = sha256(path)
    profiles, record = profile_cache(inputs, cache)
    embedding = unit_chunks(torch.cat(frozen, dim=-1))
    outline = torch.as_tensor(inputs.outline[..., :OUTLINE_DIM], dtype=torch.float32, device=device)
    contour = torch.as_tensor(profiles, dtype=torch.float32, device=device)
    return (embedding, outline, contour), {'profiles': record, 'fixed_image_embeddings': sources,
                                           'public_backbones': backbone_sha}


def geometry_labels(inputs, device):
    data = inputs.data
    path = data.root / 'geometry.npz'
    digest = sha256(path)
    if digest != inputs.index['cache_sha256']['geometry.npz']:
        raise ValueError('Training-only original point cloud archive changed')
    original_train = np.asarray(inputs.split['train'])
    with np.load(path, allow_pickle=False) as exact:
        sides = np.sort(exact['extents'][original_train], axis=1)
    if sides.shape != (len(original_train), 3) or not np.isfinite(sides).all() or sides.min() <= 0:
        raise ValueError('Training point-cloud box dimensions are invalid')
    fill = data.targets[data.train, 0] / (BOX_TO_ML * sides.prod(1))
    targets = np.column_stack((np.log(sides), np.log(fill.clip(.02, .999))))
    # Only populate original training objects; inference has no geometric labels.
    result = np.full((len(data.objects), 4), np.nan, dtype=np.float32)
    result[data.train] = targets
    return torch.as_tensor(result, device=device), {'geometry_sha256': digest,
            'labeled_training_point_clouds': len(original_train), 'fill_max_observed': float(fill.max()),
            'fill_below_02': int(np.sum(fill < .02)), 'geometry_targets_from_holdout': 0}


@torch.inference_mode()
def heldout_inputs(inputs, device):
    raw, crop, shape = inputs.holdout_frames()
    encoder = CropEncoder(PUBLIC_BACKBONES).to(device).eval()
    visual = []
    for i in range(0, len(raw), 48):
        a, b = (encoder(torch.from_numpy(np.ascontiguousarray(x[i:i+48])).to(device)) for x in (crop, raw))
        visual.append(unit_chunks(torch.cat((a, b), dim=1)))
    contour = np.stack([outline_profile(frame) for frame in raw])
    count = len(inputs.split['large_holdout'])
    return (torch.cat(visual).reshape(count, VIEWS, -1),
            torch.as_tensor(shape, device=device).reshape(count, VIEWS, OUTLINE_DIM),
            torch.as_tensor(contour, device=device).reshape(count, VIEWS, PROFILE_DIM))


def inputs_from_args(args):
    return Inputs(args.prepared, args.assets, HOLDOUT_SOURCE / 'locked-split.json')
