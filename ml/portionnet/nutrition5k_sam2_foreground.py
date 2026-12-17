"""Generate local SAM 2.1 mask proposals on the fixed Nutrition5k pilot."""

import argparse
from contextlib import nullcontext
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

from .common import atomic_json, fingerprint, sha256
from .nutrition5k_sam2_assets import ASSETS


RUN = Path('models/portionnet/diagnostics/nutrition5k-weight-foreground-v1')
DATASET = Path('data/prepared/nutrition5k-pilot-v1/dataset.json')
RGB_ROOT = Path('data/raw/nutrition5k-pilot/imagery')
PLATE_ROOT = Path('models/portionnet/diagnostics/nutrition5k-auto-foreground-v1/plate-masks')
CONFIG = 'configs/sam2.1/sam2.1_hiera_t.yaml'
RULES = {
    'grid_side': 14,
    'points_per_batch': 16,
    'minimum_predicted_iou': 0.72,
    'minimum_stability': 0.82,
    'minimum_area_pixels': 96,
    'maximum_plate_fraction': 0.38,
    'minimum_inside_plate_fraction': 0.97,
    'color_or_texture_contrast': 'Lab median difference >= 8 or internal-vs-nearby-ring L deviation >= 4',
    'maximum_reported_union_plate_fraction': 0.85,
    'minimum_reported_union_plate_fraction': 0.005,
}


def dependencies():
    for directory in (ASSETS / 'source', Path('.cache/nutrition5k-sam2-deps'), Path('.cache/foreground-deps')):
        sys.path.insert(0, str(directory.resolve()))
    import cv2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    return cv2, SAM2ImagePredictor(build_sam2(CONFIG, str(ASSETS / 'sam2.1_hiera_tiny.pt'),
                                             device='cuda' if torch.cuda.is_available() else 'cpu',
                                             apply_postprocessing=False))


def point_grid(plate):
    y, x = np.nonzero(plate)
    if not len(y):
        return np.empty((0, 2), np.int32)
    offsets = (np.arange(RULES['grid_side']) + 0.5) / RULES['grid_side']
    px = np.rint(x.min() + offsets * (x.max() - x.min())).astype(int)
    py = np.rint(y.min() + offsets * (y.max() - y.min())).astype(int)
    grid = np.array([(a, b) for b in py for a in px if plate[b, a]], dtype=np.int32)
    return grid.reshape(-1, 2)


def appearance_contrast(candidate, plate, lab, cv2):
    y, x = np.nonzero(candidate)
    y0, y1 = max(0, y.min() - 9), min(candidate.shape[0], y.max() + 10)
    x0, x1 = max(0, x.min() - 9), min(candidate.shape[1], x.max() + 10)
    region = np.s_[y0:y1, x0:x1]
    selected = candidate[region]
    outer = cv2.dilate(selected.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    ring = outer & ~selected & plate[region]
    if ring.sum() < 25:
        return False
    foreground = lab[region][selected][::4]
    background = lab[region][ring][::4]
    distance = np.linalg.norm(np.median(foreground, axis=0) - np.median(background, axis=0))
    texture = np.std(foreground[:, 0]) - np.std(background[:, 0])
    return bool(distance >= 8 or texture >= 4)


def propose(rgb, plate, predictor, cv2):
    points = point_grid(plate)
    union = np.zeros(plate.shape, dtype=bool)
    if not len(points):
        return union, {'prompts': 0, 'accepted_prompt_count': 0}
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    plate_pixels = int(plate.sum())
    accepted = 0
    predictor.set_image(rgb)
    for first in range(0, len(points), RULES['points_per_batch']):
        batch = points[first:first + RULES['points_per_batch']]
        masks, scores, logits = predictor.predict(batch[:, None, :], np.ones((len(batch), 1), dtype=np.int32),
                                                   multimask_output=True)
        for (x, y), candidates, quality, logit in zip(batch, masks.reshape(len(batch), 3, *plate.shape),
                                                       scores.reshape(len(batch), 3), logits.reshape(len(batch), 3, 256, 256)):
            for j in np.argsort(-quality):
                if quality[j] < RULES['minimum_predicted_iou']:
                    break
                logits_area = np.count_nonzero(logit[j] > -1)
                stability = np.count_nonzero(logit[j] > 1) / max(1, logits_area)
                if stability < RULES['minimum_stability']:
                    continue
                mask = candidates[j].astype(bool)
                pixels = int(mask.sum())
                if pixels < RULES['minimum_area_pixels'] or pixels > RULES['maximum_plate_fraction'] * plate_pixels:
                    continue
                inside = mask & plate
                if not mask[y, x] or inside.sum() < RULES['minimum_inside_plate_fraction'] * pixels:
                    continue
                if not appearance_contrast(inside, plate, lab, cv2):
                    continue
                union |= inside
                accepted += 1
                break
    return union, {'prompts': len(points), 'accepted_prompt_count': accepted}


def run(limit=None):
    torch.set_num_threads(6)
    RUN.mkdir(parents=True, exist_ok=True)
    output = RUN / ('model-masks' if limit is None else 'sam2-smoke-masks')
    output.mkdir(exist_ok=True)
    asset_sources = json.loads((ASSETS / 'sources.json').read_text(encoding='utf-8'))
    assert sha256(ASSETS / 'sam2.1_hiera_tiny.pt') == asset_sources['checkpoint_sha256']
    data = json.loads(DATASET.read_text(encoding='utf-8'))
    rows = data['rows'] if limit is None else data['rows'][:limit]
    assert len({row['dish_id'] for row in rows}) == len(rows)
    assert all(row['official_split'] == 'depth_train' for row in rows)
    cv2, predictor = dependencies()
    device = predictor.device.type
    bfloat = device == 'cuda' and torch.cuda.is_bf16_supported()
    sources = []
    for row in rows:
        dish_id = row['dish_id']
        sources.append({'dish_id': dish_id, 'rgb_sha256': sha256(RGB_ROOT / dish_id / 'rgb.png'),
                        'plate_prompt_sha256': sha256(PLATE_ROOT / f'{dish_id}.png')})
    protocol = {'method': 'Meta SAM 2.1 Tiny object candidates with original deterministic plate-proposal grid',
                'dataset_fingerprint': data['fingerprint'], 'assets': asset_sources, 'configuration': CONFIG,
                'rules_locked_before_inference': RULES, 'runtime': {'torch': torch.__version__, 'opencv': cv2.__version__,
                    'device': device, 'bfloat16': bfloat, 'hydra_core': importlib.metadata.version('hydra-core')},
                'source_sha256': sha256(Path(__file__)), 'uses_pixels_only': True, 'uses_depth': False,
                'uses_manual_annotations': False, 'uses_weight_or_nutrition': False,
                'spatial_translation': False, 'sources': sources}
    protocol['fingerprint'] = fingerprint(protocol)
    suffix = '' if limit is None else '-smoke'
    path = RUN / f'model-protocol{suffix}.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != protocol:
        raise ValueError(f'Existing protocol differs. Use a new output directory instead of overwriting masks: {path}')
    atomic_json(path, protocol)
    measurements = []
    started = time.perf_counter()
    with torch.inference_mode(), (torch.autocast('cuda', dtype=torch.bfloat16) if bfloat else nullcontext()):
        for idx, (row, input_files) in enumerate(zip(rows, sources), 1):
            dish_id = row['dish_id']
            rgb_file = RGB_ROOT / dish_id / 'rgb.png'
            plate_file = PLATE_ROOT / f'{dish_id}.png'
            with Image.open(rgb_file) as image:
                rgb = np.asarray(image.convert('RGB')).copy()
            with Image.open(plate_file) as image:
                plate = np.asarray(image.convert('L')) > 0
            if plate.shape != rgb.shape[:2]:
                raise ValueError(f'{dish_id}: RGB and plate prior size mismatch')
            image_started = time.perf_counter()
            union, counts = propose(rgb, plate, predictor, cv2)
            mask_file = output / f'{dish_id}.png'
            temp = mask_file.with_suffix('.tmp')
            Image.fromarray(union.astype(np.uint8) * 255).save(temp, format='PNG')
            temp.replace(mask_file)
            ratio = float(union.sum() / max(int(plate.sum()), 1))
            flagged = not RULES['minimum_reported_union_plate_fraction'] <= ratio <= RULES['maximum_reported_union_plate_fraction']
            measurements.append({**input_files, **counts, 'split': row['split'], 'date_group': row['date_group'],
                                 'mask': mask_file.relative_to(RUN).as_posix(), 'mask_sha256': sha256(mask_file),
                                 'food_pixel_fraction': float(union.mean()), 'food_fraction_of_plate_prior': ratio,
                                 'extreme_area_flag': flagged, 'runtime_s': time.perf_counter() - image_started})
            if idx % 10 == 0 or idx == len(rows):
                print(f'SAM 2.1 {idx}/{len(rows)} in {time.perf_counter() - started:.1f}s', flush=True)
    atomic_json(RUN / f'model-manifest{suffix}.json', {'status': 'completed_proposals', 'protocol_fingerprint': protocol['fingerprint'],
        'objects': len(rows), 'extreme_area_flags': sum(row['extreme_area_flag'] for row in measurements),
        'rule_or_weight_fitting': False, 'optimizer_steps': 0, 'elapsed_s': time.perf_counter() - started, 'rows': measurements})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-count', type=int)
    run(parser.parse_args().smoke_count)
