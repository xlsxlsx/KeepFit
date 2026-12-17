"""Pool food footprints on frozen, unrecropped full-image feature grids."""

import argparse
import os
import tempfile
from collections import defaultdict
from math import hypot
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .common import atomic_json, fingerprint, read_json, sha256
from .compare_frozen_students import load_backbones
from .dataset import image_tensor
from .generalization_controls import SmallHeadNet
from .nutrition5k_item_context_external import ENCODER_FILES, WEIGHTS
from .nutrition5k_item_region_ablation import MANIFEST, load_cohort


OUT = Path('research/portionnet/item-native-roi-v1')
ARCHIVE = OUT / 'spatial-features.npz'
SOURCE_SIZE = (640, 480)
FRAME = 224
BAND_TOP = 28
BAND_HEIGHT = 168
WIDTH = 1280


def cell_intersections(source_length, grid, padded_start, padded_length):
    boundaries = (np.linspace(0., FRAME, grid + 1) - padded_start) * source_length / padded_length
    pixels = np.arange(source_length, dtype=np.float64)
    return np.maximum(
        0., np.minimum(boundaries[1:, None], pixels[None, :] + 1.)
        - np.maximum(boundaries[:-1, None], pixels[None, :]),
    )


def grid_mask_weights(mask, grid):
    assert mask.shape == SOURCE_SIZE[::-1] and mask.any()
    vertical = cell_intersections(mask.shape[0], grid, BAND_TOP, BAND_HEIGHT)
    horizontal = cell_intersections(mask.shape[1], grid, 0, FRAME)
    cell_area = vertical @ mask @ horizontal.T
    pixels = int(mask.sum())
    assert np.isclose(cell_area.sum(), pixels, rtol=1e-12, atol=1e-9)
    return (cell_area / pixels).astype(np.float32)


def overlaps_by_position(source, crop):
    """Count exact overlap at each top-left placement of crop inside source."""
    height, width = source.shape
    crop_height, crop_width = crop.shape
    source_fft = np.fft.rfft2(source)
    crop_fft = np.fft.rfft2(crop, s=source.shape, axes=(0, 1))
    circular = np.fft.irfft2(source_fft * crop_fft.conj(), s=source.shape, axes=(0, 1))
    valid = circular[:height - crop_height + 1, :width - crop_width + 1]
    return np.rint(valid).astype(np.int32)


def shifted_mask(mask, plate=None):
    """Move the same footprint without rescaling, clipping, or using target grams."""
    ys, xs = np.nonzero(mask)
    top, bottom = int(ys.min()), int(ys.max()) + 1
    left, right = int(xs.min()), int(xs.max()) + 1
    crop = mask[top:bottom, left:right]
    pixels = int(crop.sum())
    overlap = overlaps_by_position(mask, crop)
    assert overlap[top, left] == pixels and not np.any(overlap > pixels)
    if plate is not None:
        true_on_plate = int(np.count_nonzero(plate & mask))
        plate_overlap = overlaps_by_position(plate, crop)
        difference = np.abs(plate_overlap - true_on_plate)
    else:
        true_on_plate = None
        plate_overlap = None
        difference = np.zeros_like(overlap)

    y, x = np.indices(overlap.shape)
    distance_sq = (y - top) ** 2 + (x - left) ** 2
    if not distance_sq.any():
        return mask.copy(), {
            'shift_dx': 0, 'shift_dy': 0, 'shift_distance_px': 0., 'true_mask_overlap_fraction': 1.,
            'true_on_plate_fraction': true_on_plate / pixels if plate is not None else None,
            'shifted_on_plate_fraction': true_on_plate / pixels if plate is not None else None,
            'location_control_has_displacement': False, 'minimum_plate_delta_bound': None,
        }

    # Prefer a low-overlap placement on a similar proportion of the estimated plate.
    # If spatial constraints prevent the joint condition, keep the item and document the relaxation.
    moved = distance_sq > 0
    low_overlap = overlap <= .30 * pixels
    chosen_bound = None
    candidates = moved
    for bound in (.05, .10, .20, 1.):
        proposed = moved & low_overlap & (difference <= bound * pixels)
        if proposed.any():
            candidates = proposed
            chosen_bound = bound
            break
    candidate_y, candidate_x = np.where(candidates)
    area_error = difference[candidates]
    overlap_error = overlap[candidates]
    distance = distance_sq[candidates]
    # Indices are the final deterministic tie-break. Greater displacement only breaks ties.
    best = np.lexsort((candidate_x, candidate_y, -distance, area_error, overlap_error))[0]
    new_y, new_x = int(candidate_y[best]), int(candidate_x[best])
    shifted = np.zeros_like(mask)
    crop_height, crop_width = crop.shape
    shifted[new_y:new_y + crop_height, new_x:new_x + crop_width] = crop
    shared = int(np.count_nonzero(mask & shifted))
    assert shifted.sum() == pixels and shared == overlap[new_y, new_x]
    if plate is not None:
        shifted_on_plate = int(np.count_nonzero(shifted & plate))
        assert shifted_on_plate == plate_overlap[new_y, new_x]
    return shifted, {
        'shift_dx': new_x - left, 'shift_dy': new_y - top,
        'shift_distance_px': hypot(new_x - left, new_y - top),
        'true_mask_overlap_fraction': shared / pixels,
        'true_on_plate_fraction': true_on_plate / pixels if plate is not None else None,
        'shifted_on_plate_fraction': shifted_on_plate / pixels if plate is not None else None,
        'location_control_has_displacement': True, 'minimum_plate_delta_bound': chosen_bound,
    }


def load_frozen_encoder(device):
    weights, digests = {}, {}
    for key, (filename, expected_prefix) in ENCODER_FILES.items():
        path = WEIGHTS / filename
        digest = sha256(path)
        if not digest.startswith(expected_prefix):
            raise ValueError(f'Unexpected local backbone checkpoint: {path}')
        weights[key] = torch.load(path, map_location='cpu', weights_only=True)
        digests[filename] = digest
    model = SmallHeadNet(92).eval().requires_grad_(False)
    load_backbones(model, weights)
    return model.to(device), digests


def spatial_maps(model, images):
    vit = model.vit
    patches = vit._process_input(images)
    cls = vit.class_token.expand(images.shape[0], -1, -1)
    tokens = vit.encoder(torch.cat((cls, patches), dim=1))
    vit_map = tokens[:, 1:].transpose(1, 2).reshape(-1, 768, 14, 14)

    resnet = model.resnet
    stem = resnet.maxpool(resnet.relu(resnet.bn1(resnet.conv1(images))))
    resnet_map = resnet.layer4(resnet.layer3(resnet.layer2(resnet.layer1(stem))))
    assert resnet_map.shape == (len(images), 512, 7, 7)
    global_features = torch.cat((tokens[:, 0], resnet.avgpool(resnet_map).flatten(1)), dim=1)
    return global_features, vit_map, resnet_map


def read_mask(path):
    with Image.open(path) as image:
        if image.size != SOURCE_SIZE:
            raise ValueError(f'Expected source-sized mask: {path}')
        mask = np.asarray(image.convert('L'))
    values = set(np.unique(mask).tolist())
    assert values <= {0, 1} or values <= {0, 255}, (path, values)
    return mask > 0


def open_verified(row, field, allow_missing=False):
    raw_path = row.get(f'{field}_path')
    if raw_path is None and allow_missing:
        return None, None
    path = Path(raw_path)
    digest = sha256(path)
    if row.get(f'{field}_sha256', digest) != digest:
        raise ValueError(f'Source content disagrees with manifest: {path}')
    return path, digest


def extract_spatial_features(rows, device, batch_size=8):
    if not rows or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Spatial features require nonempty, unique item sample IDs.')
    if batch_size < 1:
        raise ValueError('Batch size must be positive.')
    model, checkpoints = load_frozen_encoder(device)
    arrays = {key: np.empty((len(rows), WIDTH), dtype=np.float32) for key in ('whole', 'native', 'shuffled')}
    area = np.empty(len(rows), dtype=np.float64)
    by_dish, frames = defaultdict(list), {}
    details, coefficients = [], []
    for index, row in enumerate(rows):
        dish = row['dish_id']
        rgb_file, rgb_hash = open_verified(row, 'rgb')
        assert frames.setdefault(dish, (rgb_file, rgb_hash)) == (rgb_file, rgb_hash)
        mask_file, mask_hash = open_verified(row, 'mask')
        plate_file, plate_hash = open_verified(row, 'plate_mask', allow_missing=True)
        mask = read_mask(mask_file)
        plate = read_mask(plate_file) if plate_file is not None else None
        if not mask.any() or (plate is not None and not plate.any()):
            raise ValueError(f'Empty food or plate footprint: {row["sample_id"]}')
        if 'mask_pixels' in row:
            assert int(mask.sum()) == row['mask_pixels'], row['sample_id']
        area[index] = np.count_nonzero(mask) / mask.size
        null, movement = shifted_mask(mask, plate)
        coefficients.append(tuple(
            torch.from_numpy(np.stack([grid_mask_weights(current, grid) for current in (mask, null)]))
            for grid in (14, 7)
        ))
        by_dish[dish].append(index)
        details.append({
            'sample_id': row['sample_id'], 'dish_id': dish, 'rgb_sha256': rgb_hash, 'mask_sha256': mask_hash,
            'plate_mask_sha256': plate_hash, 'mask_pixels': int(mask.sum()), 'native_area': area[index], **movement,
        })

    whole_forward_check = None
    dish_ids = sorted(frames)
    with torch.inference_mode():
        for start in range(0, len(dish_ids), batch_size):
            chunk = dish_ids[start:start + batch_size]
            tensors = []
            for dish in chunk:
                with Image.open(frames[dish][0]) as image:
                    if image.size != SOURCE_SIZE or image.getexif().get(274, 1) != 1:
                        raise ValueError(f'Expected native unoriented 640x480 RGB: {frames[dish][0]}')
                    tensors.append(image_tensor(image))
            images = torch.stack(tensors).to(device)
            whole, vit_map, resnet_map = spatial_maps(model, images)
            if whole_forward_check is None:
                before = model.encode(images)
                torch.testing.assert_close(whole, before)
                whole_forward_check = float((whole - before).abs().max().cpu())
            for batch_index, dish in enumerate(chunk):
                for item_index in by_dish[dish]:
                    vit_weights, resnet_weights = [values.to(device) for values in coefficients[item_index]]
                    vectors = torch.cat((
                        torch.einsum('cxy,nxy->nc', vit_map[batch_index], vit_weights),
                        torch.einsum('cxy,nxy->nc', resnet_map[batch_index], resnet_weights),
                    ), dim=1).cpu().numpy()
                    arrays['native'][item_index], arrays['shuffled'][item_index] = vectors
                    arrays['whole'][item_index] = whole[batch_index].cpu().numpy()
    assert all(np.isfinite(values).all() for values in arrays.values())
    arrays.update(sample_ids=np.array([row['sample_id'] for row in rows]), native_area=area)
    return arrays, {
        'n_items': len(rows), 'n_images': len(dish_ids), 'device': str(device), 'checkpoint_sha256': checkpoints,
        'same_batch_whole_forward_max_abs_difference': whole_forward_check,
        'letterbox': 'Source RGB 640x480 → 224x168 with 28 px black top and bottom; masks use exact cell-area intersection.',
        'backbone_order': 'Final ViT-B/16 patch tokens (768x14x14), then ResNet18 layer4 (512x7x7).',
        'pooling': 'Area-weighted channel means over eligible full-image cells; native_area is separate image fraction.',
        'shift': 'Keep shape and area, search all in-frame translations; seek <=30% overlap and 5/10/20/100pp plate-containment difference, then minimize overlap, plate difference, and prefer a longer shift.',
        'inputs': details,
    }


def audit_path(output):
    stem = 'spatial-feature' if output.name == ARCHIVE.name else output.stem
    return output.with_name(f'{stem}-audit.json')


def write_archive(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--items', type=Path, default=MANIFEST)
    parser.add_argument('--output', type=Path, default=ARCHIVE)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.items.resolve() == MANIFEST.resolve():
        rows, _, _ = load_cohort(args.items)
    else:
        source = read_json(args.items)
        if 'fingerprint' in source:
            assert fingerprint({k: v for k, v in source.items() if k != 'fingerprint'}) == source['fingerprint']
        rows = source['rows']
    arrays, audit = extract_spatial_features(rows, torch.device(args.device), args.batch_size)
    write_archive(args.output, arrays)
    atomic_json(audit_path(args.output), {
        'source_manifest_sha256': sha256(args.items), 'implementation_sha256': sha256(Path(__file__)),
        'output_sha256': sha256(args.output), **audit,
    })
    print(f'Encoded {audit["n_items"]} item regions from {audit["n_images"]} full RGB images', flush=True)


if __name__ == '__main__':
    main()
