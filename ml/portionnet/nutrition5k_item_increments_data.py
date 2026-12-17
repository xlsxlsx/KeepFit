"""Freeze and download exact-ingredient Nutrition5k increase candidates for visual review."""

import argparse
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_access import BASE, fetch
from .nutrition5k_external_context import capture_date
from .nutrition5k_item_weight import CLASSES
from .nutrition5k_unchanged_pairs import DATASET, RAW, SOURCE, source_snapshots, timestamp


OUT = Path('research/portionnet/item-real-increments-v1')
IMAGE_ROOT = Path('data/raw/nutrition5k-real-increments-v1/imagery')
SELECTION = OUT / 'frozen-selection.json'
MANIFEST = OUT / 'manifest.json'
REVIEWED = OUT / 'reviewed-manifest.json'
TRAIN = RAW / 'depth_train_ids.txt'
TESTS = (RAW / 'depth_test_ids.txt', RAW / 'rgb_test_ids.txt')
ADJACENT_SECONDS = 90
OTHER_SECONDS = 180
MIN_DELTA = Decimal('5')
TOLERANCE = Decimal('0.01')
CLASS_IDS = {f'ingr_{i:010d}': key for key, _, ids in CLASSES for i in ids}
IMAGE_LIMIT = 48


def candidates():
    train = set(TRAIN.read_text().split())
    tests = set().union(*(set(path.read_text().split()) for path in TESTS))
    with SOURCE.open(encoding='utf-8', newline='') as stream:
        available = {row[0] for row in csv.reader(stream) if row[0] in train and row[0] not in tests}
    chronological, records = source_snapshots(available)
    dates = {r['date_group'] for r in read_json(DATASET)['rows']}
    pairs = []
    for i, before in enumerate(chronological):
        if before not in records:
            continue
        w0, old = records[before]
        for j in range(i + 1, len(chronological)):
            after = chronological[j]
            seconds = timestamp(after) - timestamp(before)
            if seconds > OTHER_SECONDS:
                break
            current_date = capture_date(before)
            if after not in records or capture_date(after) != current_date or seconds <= 0:
                continue
            adjacent = j == i + 1 and seconds <= ADJACENT_SECONDS
            w1, new = records[after]
            if old.keys() != new.keys() or not old or w1 <= w0:
                continue
            distinct = [key for key in old if abs(new[key][1] - old[key][1]) > TOLERANCE]
            if len(distinct) != 1:
                continue
            target = distinct[0]
            name0, grams0 = old[target]
            name1, grams1 = new[target]
            delta = grams1 - grams0
            if not (name0 == name1 and grams0 > 0 and delta >= MIN_DELTA):
                continue
            if abs(delta - (w1 - w0)) > TOLERANCE:
                continue
            if not adjacent and (grams0 < 30 or delta < 10):
                continue
            pairs.append({
                'pair_id': f'{before}/{after}/{target}', 'image_pair_id': f'{before}/{after}',
                'before_dish_id': before, 'after_dish_id': after,
                'before_weight_g': float(grams0), 'after_weight_g': float(grams1), 'delta_g': float(delta),
                'target_ingredient_id': target, 'target_ingredient_name': name0,
                'class_key': CLASS_IDS.get(target), 'date_group': current_date,
                'tier': 'adjacent' if adjacent else 'nonadjacent_diagnostic',
                'elapsed_seconds': seconds, 'source_row_steps': j - i,
                'before_total_g': float(w0), 'after_total_g': float(w1),
                'unchanged_ingredients': len(old) - 1,
                'unchanged_app_classes': [
                    CLASS_IDS[key] for key in sorted(old.keys() & CLASS_IDS.keys()) if key != target
                    and CLASS_IDS[key] != CLASS_IDS.get(target) and old[key][1] >= 30
                ],
                'pilot_date_seen': current_date in dates,
            })
    return pairs, len(available)


def freeze():
    rows, source_count = candidates()
    assets = {r[f'{side}_dish_id'] for r in rows for side in ('before', 'after')}
    if len(assets) > IMAGE_LIMIT:
        raise ValueError('Candidate cohort exceeded declared RGB budget')
    plan = {
        'scope': 'Exact ingredient increase candidates; visual evidence is required for same-plate identity.',
        'sources_sha256': {p.as_posix(): sha256(p) for p in (SOURCE, DATASET, TRAIN, *TESTS)},
        'preflight': {
            'source_count': source_count, 'adjacent_seconds': ADJACENT_SECONDS, 'all_seconds': OTHER_SECONDS,
            'adjacent_min_delta_g': float(MIN_DELTA), 'diagnostic_min_before_g': 30, 'diagnostic_min_delta_g': 10,
            'other_ingredients_tolerance_g': float(TOLERANCE), 'plate_delta_tolerance_g': float(TOLERANCE),
            'pairs': dict(Counter(r['tier'] for r in rows)), 'images': len(assets),
        },
        'rows': rows,
    }
    plan['fingerprint'] = fingerprint(plan)
    if SELECTION.exists():
        if read_json(SELECTION) != plan:
            raise ValueError('Frozen candidates changed.')
    else:
        atomic_json(SELECTION, plan)
    return plan


def source_images():
    # Use earlier public files where locally available. Prefer the canonical pilot copy.
    available = {}
    for directory in sorted(RAW.parent.glob('nutrition5k*/imagery')):
        if directory == IMAGE_ROOT:
            continue
        for rgb in sorted(directory.glob('dish_*/rgb.png')):
            available.setdefault(rgb.parent.name, rgb)
    if (RAW / 'imagery').is_dir():
        available.update({rgb.parent.name: rgb for rgb in (RAW / 'imagery').glob('dish_*/rgb.png')})
    return available


def prepare_rgb(dish, existing, download):
    path = existing.get(dish, IMAGE_ROOT / dish / 'rgb.png')
    if not path.is_file():
        if not download:
            raise FileNotFoundError(path)
        url = f'{BASE}nutrition5k_dataset/imagery/realsense_overhead/{dish}/rgb.png'
        fetch(url, path, limit=2_000_000)
    with Image.open(path) as image:
        if image.format != 'PNG' or image.size != (640, 480):
            raise ValueError(f'Unexpected RGB image format: {path}')
        image.verify()
    return dish, {'rgb_path': path.as_posix(), 'rgb_sha256': sha256(path)}


def review_cards(rows):
    for start in range(0, len(rows), 3):
        group = rows[start:start + 3]
        canvas = Image.new('RGB', (672, len(group) * 270), '#f4f4f4')
        pen = ImageDraw.Draw(canvas)
        for i, row in enumerate(group):
            index, y = start + i + 1, 270 * i
            # Stable left/right alternation; reviewer checks same arrangement and visibility blind to weights.
            sides = ('after', 'before') if index % 2 else ('before', 'after')
            for x, side in zip((7, 343), sides, strict=True):
                with Image.open(row[f'{side}_rgb_path']) as image:
                    canvas.paste(image.convert('RGB').resize((320, 240), Image.Resampling.LANCZOS), (x, y + 22))
                pen.text((x, y + 3), f"{index:02d} {row[f'{side}_dish_id']} | {row['target_ingredient_name']}",
                         fill='#252525')
        directory = OUT / 'contacts'
        directory.mkdir(parents=True, exist_ok=True)
        canvas.save(directory / f'pair-{start // 3 + 1:02d}.jpg', quality=94)


def build_manifest(plan, download):
    rows = plan['rows']
    names = sorted({r[f'{side}_dish_id'] for r in rows for side in ('before', 'after')})
    existing = source_images()
    with ThreadPoolExecutor(max_workers=4) as pool:
        assets = dict(pool.map(lambda dish: prepare_rgb(dish, existing, download), names))
    hydrated = [
        {**r, 'review_index': i, **{f'{side}_{field}': value for side in ('before', 'after')
                                  for field, value in assets[r[f'{side}_dish_id']].items()}}
        for i, r in enumerate(rows, 1)
    ]
    result = {
        'scope': plan['scope'], 'sources_sha256': {SELECTION.as_posix(): sha256(SELECTION)},
        'selection_fingerprint': plan['fingerprint'], 'rows': hydrated, 'official_test_evaluations': 0,
    }
    result['fingerprint'] = fingerprint(result)
    if MANIFEST.exists():
        if read_json(MANIFEST) != result:
            raise ValueError('Frozen RGB source manifest changed.')
    else:
        atomic_json(MANIFEST, result)
    review_cards(hydrated)


def build_reviewed(path):
    source = read_json(MANIFEST)
    assert source['fingerprint'] == fingerprint({k: v for k, v in source.items() if k != 'fingerprint'})
    assert source['sources_sha256'][SELECTION.as_posix()] == sha256(SELECTION)
    entries = read_json(path)
    if entries.get('manifest_sha256') != sha256(MANIFEST):
        raise ValueError('Review refers to a different RGB manifest.')
    incoming = entries['rows']
    key_by_index = {r['review_index']: r['pair_id'] for r in source['rows']}
    checks = {}
    for row in incoming:
        key = row.get('pair_id') or key_by_index[row['review_index']]
        if key in checks or key not in key_by_index.values():
            raise ValueError(f'Unknown or duplicate manual candidate review: {key}')
        if row.get('review_index') is not None and key_by_index[row['review_index']] != key:
            raise ValueError(f'Manual pair and review index disagree: {key}')
        if row['status'] not in ('confirmed', 'ambiguous', 'excluded'):
            raise ValueError(f'Unrecognized manual pair status: {row["status"]}')
        if row['status'] == 'confirmed' and (
            row['visibility'] not in ('both_visible', 'before_unconfirmed')
            or row['after_target_visible'] is not True
            or row['before_target_visible'] is not (row['visibility'] == 'both_visible')
        ):
            raise ValueError(f'Confirmed pair visibility fields disagree: {key}')
        checks[key] = row
    if set(checks) != set(key_by_index.values()):
        raise ValueError('Review all frozen candidates first.')
    merged = []
    for row in source['rows']:
        check = checks[row['pair_id']]
        for side in ('before', 'after'):
            assert sha256(row[f'{side}_rgb_path']) == row[f'{side}_rgb_sha256']
        merged.append({**row, 'review': check, 'review_status': check['status']})
    result = {
        'scope': 'Frozen measured changes and independent visual review; retain all status tiers.',
        'sources_sha256': {p.as_posix(): sha256(p) for p in (MANIFEST, path)},
        'rows': merged,
        'summary': {tier: dict(Counter(r['review_status'] for r in merged if r['tier'] == tier))
                    for tier in sorted({r['tier'] for r in merged})},
        'official_test_evaluations': 0,
    }
    result['fingerprint'] = fingerprint(result)
    atomic_json(REVIEWED, result)
    print(result['summary'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--apply-reviews', type=Path)
    args = parser.parse_args()
    if args.apply_reviews:
        build_reviewed(args.apply_reviews)
        return
    plan = freeze()
    print(plan['preflight'], flush=True)
    if not args.plan_only:
        build_manifest(plan, args.download)


if __name__ == '__main__':
    main()
