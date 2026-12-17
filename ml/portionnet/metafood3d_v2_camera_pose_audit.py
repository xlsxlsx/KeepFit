"""Recover the original render viewpoints from outlines, checking on separate foods and depth."""

import csv
import json
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
import torch

from .common import atomic_json, sha256
from .metafood3d_v2_under30 import PREPARED


OUT = Path('research/portionnet/portionnet-camera-pose-audit-v1')
ANGLES = np.arange(24) * (2 * np.pi / 24)
DIRECTIONS = np.array([np.cos(ANGLES), np.sin(ANGLES)], dtype=np.float32)
# Subtract translation and express differences as a fraction of the projected radius.
TRANSLATION = np.eye(len(ANGLES), dtype=np.float32) - DIRECTIONS.T @ DIRECTIONS / (len(ANGLES) / 2)


def descriptor(support):
    centered = support @ TRANSLATION
    return centered / centered.mean(-1, keepdims=True)


def image_hull(rgb):
    ys, xs = np.nonzero(rgb.max(-1) > 2)
    xy = np.column_stack((xs, -ys)).astype(np.float32)
    return xy[ConvexHull(xy).vertices]


def choose_ids(rows):
    # Choose different classes in each half where possible, with no nutrition outcomes.
    rng = np.random.default_rng(263)
    classes = sorted({r['class_name'] for r in rows if r['split'] == 'train'})
    chosen = []
    for name in rng.permutation(classes)[:64]:
        candidates = [i for i, r in enumerate(rows) if r['split'] == 'train' and r['class_name'] == name]
        chosen.append(int(rng.choice(candidates)))
    return np.asarray(chosen)


def outline_inputs(ids, rows, cloud, rgb):
    observed, hulls = [], []
    for idx in ids:
        r = rows[idx]
        pictures = rgb[r['first_view']:r['first_view'] + 20]
        observed.append([descriptor((image_hull(p) @ DIRECTIONS).max(0)) for p in pictures])
        points = cloud[idx]
        hulls.append(points[ConvexHull(points).vertices])
    capacity = max(map(len, hulls))
    hulls = np.stack([np.pad(hull, ((0, capacity - len(hull)), (0, 0)), mode='edge') for hull in hulls])
    return hulls.astype(np.float32), np.asarray(observed)


def coarse(hulls, observed):
    # Every candidate is shared by all fit specimens. Coarse search uses no depth or table orientation.
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    points = torch.from_numpy(hulls).to(dev)
    wanted = torch.from_numpy(observed).to(dev)
    dirs = torch.from_numpy(DIRECTIONS).to(dev)
    subtract = torch.from_numpy(TRANSLATION).to(dev)
    rotations = Rotation.random(6144, random_state=263).as_matrix().astype('f')
    scores = []
    for block in np.array_split(rotations, 96):
        rot = torch.from_numpy(block).to(dev)
        rays = rot[:, :, :2] @ dirs
        support = (points[:, None] @ rays[None]).amax(2)
        centered = support @ subtract
        shape = centered / centered.mean(-1, keepdims=True)
        scores.append(((shape[:, :, None] - wanted[:, None]) ** 2).mean((0, 3)).cpu().numpy())
    return rotations, np.concatenate(scores)


def predictions(hulls, rotation, parallax):
    camera = hulls @ rotation
    screen = camera[:, :, :2] / (1 - parallax * camera[:, :, 2:3])
    return descriptor((screen @ DIRECTIONS).max(1))


def refine(hulls, observed, seed):
    def evaluate(params):
        rotation = seed @ Rotation.from_rotvec(params[:3]).as_matrix()
        difference = predictions(hulls, rotation, params[3]) - observed
        return np.mean(difference ** 2)
    solved = minimize(evaluate, [0., 0., 0., .08], method='Powell',
                      bounds=[(-.65, .65)] * 3 + [(0., .50)], options={'xtol':.001, 'ftol':.0001})
    return seed @ Rotation.from_rotvec(solved.x[:3]).as_matrix(), float(solved.x[3])


def pose_curve(hulls, obs):
    raw, errs = coarse(hulls, obs)
    poses, parallax = [], []
    for slot, grid_score in enumerate(errs.T):
        rotation, strength = refine(hulls, obs[:, slot], raw[np.argmin(grid_score)])
        poses.append(rotation)
        parallax.append(strength)
    return np.asarray(poses), np.asarray(parallax)


def depth_control(archive, row, points, slot, rotation, parallax):
    frame = PurePosixPath(row['views'][slot])
    member = frame.parent.parent / 'Depth' / (frame.stem + '_depth0001.png')
    im = np.asarray(Image.open(BytesIO(archive.read(str(member)))).resize((224, 224), Image.Resampling.NEAREST))
    ys, xs = np.nonzero(im < 255)
    planar = np.column_stack((xs, -ys))
    camera = points @ rotation
    screen = camera[:, :2] / (1 - parallax * camera[:, 2:3])
    # Match center and size with the true foreground, never fit the depth values or their sign.
    diameter = np.ptp(screen, axis=0)
    scale = (diameter @ np.ptp(planar, axis=0)) / (diameter @ diameter)
    location = (planar.min(0) + planar.max(0)) / 2 - scale * (screen.min(0) + screen.max(0)) / 2
    xy = scale * screen + location
    distance, near = cKDTree(xy).query(planar[::8], k=12)
    good = distance[:, 0] < 3
    depth = np.where(distance <= np.maximum(3.5, distance[:, :1] + 1), camera[near, 2], -np.inf).max(1)
    if good.sum() < 12:
        return np.nan
    # Brighter values are farther from the Blender camera; positive camera z is closer.
    return float(spearmanr(depth[good], -im[ys[::8][good], xs[::8][good]].astype(float)).statistic)


def screen_metrics(rows, poses, scores):
    folder = OUT.parent / 'portionnet-single-caption-addon-v1'
    ledger = folder / 'locked-predictions.csv'
    with ledger.open(encoding='utf8', newline='') as f:
        led = list(csv.DictReader(f))
    assert sha256(ledger) == json.loads((folder / 'results.json').read_text())['results']['locked']['ledger_sha256']
    val = [r for r in rows if r['split'] == 'val']
    assert [r['rgb_member'] for r in led] == [f for r in val for f in r['views']]
    normalized = np.mean([r['targets'] for r in rows if r['split'] == 'train'], axis=0)
    error = np.array([[abs(float(r['true_volume_ml']) - float(r['volume_ml'])),
                       abs(float(r['true_energy_kcal']) - float(r['energy_kcal']))] for r in led]).reshape(len(val), 20, 2)
    objective = (100 * error / normalized).mean(2)
    degrees = np.degrees(np.arcsin(poses[:, 2, 2].clip(-1, 1)))
    valid = np.flatnonzero(degrees > 0)
    matched = np.array([i for i in valid if i != 13])
    symmetric = int(matched[np.argmin(abs(degrees[matched] - degrees[13]))])
    bands = {'all': np.arange(20), 'above': valid, 'slot13': [13], 'opposite_nearest_height': [symmetric],
             'same_height_either_side': [13, symmetric], 'within_10_deg': np.flatnonzero(abs(degrees-degrees[13]) <= 10),
             'within_20_deg': np.flatnonzero(abs(degrees-degrees[13]) <= 20)}
    draws = np.random.default_rng(263).integers(0, len(val), (10000, len(val)))
    for key, slots in bands.items():
        per_food = objective[:, slots].mean(1)
        diff = per_food - objective.mean(1)
        versus_above = per_food - objective[:, valid].mean(1)
        scores[key] = {'slots': list(map(int, slots)), 'mae_ml_kcal': error[:, slots].mean((0, 1)).tolist(),
                       'score': float(per_food.mean()), 'ci95_delta_vs_all_pp': np.quantile(diff[draws].mean(1), [.025, .975]).tolist(),
                       'delta_vs_above_pp': float(versus_above.mean()),
                       'ci95_delta_vs_above_pp': np.quantile(versus_above[draws].mean(1), [.025,.975]).tolist()}
    return sha256(ledger)


def example_panel(rows, rgb):
    order = (0, 2, 4, 6, 8, 10, 12, 13, 16, 18)
    labels = ('Almond(bowl)', 'Banana', 'Burrito', 'Pancake', 'Tortilla')
    sheet = Image.new('RGB', (80 * len(order), 106 * len(labels)))
    draw = ImageDraw.Draw(sheet)
    for y, label in enumerate(labels):
        row = next(r for r in rows if r['class_name'] == label and r['split'] == 'train')
        for x, slot in enumerate(order):
            thumb = Image.fromarray(rgb[row['first_view'] + slot]).resize((80,80))
            sheet.paste(thumb, (80*x, 106*y))
            draw.text((80*x, 106*y+82), f'{slot} {label}', fill='white')
    sheet.save(OUT/'sequence-examples.png')


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads((PREPARED/'dataset.json').read_text())
    rows = meta['objects']
    rgb = np.load(PREPARED/'rgb.npy', mmap_mode='r')
    with np.load(PREPARED/'geometry.npz') as cache:
        cloud = cache['points']
    ids = choose_ids(rows)
    hulls, observed = outline_inputs(ids, rows, cloud, rgb)
    poses, parallax = pose_curve(hulls[:32], observed[:32])
    holdout = np.stack([predictions(hulls[32:], r, p) for r, p in zip(poses, parallax)], axis=1)
    out_error = np.sqrt(((holdout - observed[32:]) ** 2).mean(2))
    wrong_pairs = np.sqrt(((holdout - np.roll(observed[32:], 5, axis=1)) ** 2).mean(2))
    scores = {}
    signed_ledger = screen_metrics(rows, poses, scores)
    depth_scores = []
    with ZipFile('data/raw/archive.zip') as z:
        for idx in ids[32:]:
            results = [[depth_control(z, rows[idx], cloud[idx], s, poses[(s+offset) % 20], parallax[(s+offset) % 20])
                        for offset in (0, 5)] for s in (0, 4, 7, 10, 13, 16)]
            depth_scores.append(results)
    depth_scores = np.asarray(depth_scores)
    shape_only_control = 100*np.median(np.sqrt(((holdout - np.roll(observed[32:], 1, axis=0))**2).mean(2)))
    degrees = np.degrees(np.arcsin(poses[:, 2, 2].clip(-1, 1)))
    azimuth = np.degrees(np.arctan2(poses[:, 1, 2], poses[:, 0, 2]))
    roll = np.degrees(np.arctan2(poses[:, 2, 0], poses[:, 2, 1]))
    food_fit_check = {}
    for slot in (7,13):
        estimates = []
        # Same precomputed initialization, independent food groups refine the local pose.
        for at in np.array_split(np.arange(len(ids)), 8):
            rotation, p = refine(hulls[at], observed[at, slot], poses[slot])
            estimates.append(float(np.degrees(np.arcsin(rotation[2, 2]))))
        food_fit_check[str(slot)] = estimates
    example_panel(rows, rgb)
    held = { 'median_outline_rmse_pct_radius': float(100*np.median(out_error)),
             'wrong_view_median_outline_rmse_pct_radius': float(100*np.median(wrong_pairs)),
             'wrong_food_median_outline_rmse_pct_radius': float(shape_only_control),
             'median_spearman_visible_depth': np.nanmedian(depth_scores, axis=(0, 1)).tolist(),
             'depth_comparisons_per_arm': np.isfinite(depth_scores).sum(axis=(0, 1)).tolist(),
             'depth_slotwise': {str(s): v.tolist() for s,v in zip((0,4,7,10,13,16), np.nanmedian(depth_scores, axis=0))}}
    atomic_json(OUT/'results.json', {'dataset': meta['fingerprint'], 'source': sha256(__file__), 'fit_ids': [rows[i]['object_id'] for i in ids[:32]],
                'held_geometry_ids': [rows[i]['object_id'] for i in ids[32:]], 'above_source_XY_plane_deg': degrees.tolist(),
                'source_XY_azimuth_deg': azimuth.tolist(), 'projected_source_Z_tilt_from_image_up_deg':roll.tolist(),
                'local_refit_elevation_in_eight_disjoint_food_groups':food_fit_check,
                'rotation_columns_right_up_near': poses.tolist(), 'parallax':parallax.tolist(),
                'held_geometry': held, 'mae_view_bands': scores, 'ledger_sha256': signed_ledger, 'historical_test_evaluations': 0})
    print('Elevation', np.round(degrees, 1), 'held geometry', held, 'bands', scores, flush=True)


if __name__ == '__main__':
    run()
