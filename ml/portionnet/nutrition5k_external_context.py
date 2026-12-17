"""Freeze a small separate off-pilot set of official-training RGB context pairs."""

import argparse
import csv
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

from PIL import Image

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_access import BASE, fetch
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G
from .nutrition5k_unchanged_pairs import (
    DATASET, MAX_SECONDS, RAW, SINGLE, SOURCE, apply_reviews, match_added,
    source_snapshots, summarize, timestamp, write_contacts,
)


OUT = Path('research/portionnet/item-context-external-v1')
EXTERNAL_RAW = Path('data/raw/nutrition5k-context-external-v1')
EXTERNAL_SPLIT = 'external_dev'
PLAN = OUT / 'frozen-selection.json'
IMAGE_LOCK = OUT / 'image-lock.json'
PAIR_LIMIT = 12
DATE_LIMIT = 2
MIN_DATES = 6
TOPPING_NAMES = {'salsa', 'sour cream', 'whipped cream', 'greek yogurt', 'guacamole'}
SELECTION_SALT = 'keepfit-context-external-v1'


def capture_date(dish_id):
    return datetime.fromtimestamp(timestamp(dish_id), timezone.utc).date().isoformat()


def options():
    pilot = read_json(DATASET)
    pilot_dates = {r['date_group'] for r in pilot['rows']}
    eligible = set((RAW / 'depth_train_ids.txt').read_text().split())
    official_test = set((RAW / 'depth_test_ids.txt').read_text().split())
    with SOURCE.open(encoding='utf-8', newline='') as stream:
        available = {
            row[0] for row in csv.reader(stream) if row[0] in eligible and row[0] not in official_test
            and capture_date(row[0]) not in pilot_dates
        }
    chronological, snapshots = source_snapshots(available)
    found = []
    for before, after in pairwise(chronological):
        if before not in available or after not in available:
            continue
        interval = timestamp(after) - timestamp(before)
        date = capture_date(before)
        if not 0 < interval <= MAX_SECONDS or date != capture_date(after):
            continue
        match = match_added(snapshots[before], snapshots[after])
        if match is None:
            continue
        added, delta, added_sum = match
        if len(added) != 1:
            continue
        old_total, old = snapshots[before]
        new_total, new = snapshots[after]
        rows = []
        for class_key, _, class_ingredients in CLASSES:
            old_ids = {item for item in old if int(item.split('_')[-1]) in class_ingredients}
            new_ids = {item for item in new if int(item.split('_')[-1]) in class_ingredients}
            if not old_ids or old_ids != new_ids:
                continue
            grams = float(sum(old[item][1] for item in old_ids))
            if grams < ITEM_MIN_G:
                continue
            rows.append({
                'pair_id': f'{before}/{after}/{class_key}', 'image_pair_id': f'{before}/{after}',
                'before_dish_id': before, 'after_dish_id': after, 'class_key': class_key,
                'date_group': date, 'split': EXTERNAL_SPLIT, 'elapsed_seconds': interval,
                'weight_g': grams, 'before_weight_g': grams, 'after_weight_g': grams,
                'item_ids': sorted(old_ids), 'added_ingredients': added,
                'unchanged_source_ingredient_count': len(old),
                'before_plate_weight_g': float(old_total), 'after_plate_weight_g': float(new_total),
                'plate_total_delta_g': delta, 'added_ingredient_sum_g': added_sum,
                'metadata_tier': SINGLE,
                'metadata_status': 'adjacent_with_exact_unchanged_existing_ingredients',
            })
        if rows:
            found.append(rows)
    return found


def select(options_by_window):
    ordered = sorted(options_by_window, key=lambda rows: hashlib.sha256(
        f"{SELECTION_SALT}:{rows[0]['image_pair_id']}".encode()
    ).hexdigest())
    class_counts = Counter(row['class_key'] for rows in ordered for row in rows)
    chosen = []
    by_date = Counter()
    unique_dishes = set()
    classes = set()

    def choose_one(pool, stratum):
        def feasible(rows):
            example = rows[0]
            return (
                by_date[example['date_group']] < DATE_LIMIT
                and example['before_dish_id'] not in unique_dishes
                and example['after_dish_id'] not in unique_dishes
            )

        def priority(rows):
            new = {r['class_key'] for r in rows} - classes
            return len(new), by_date[rows[0]['date_group']] == 0, sum(1 / class_counts[k] for k in new)

        best = max((rows for rows in pool if feasible(rows)), key=priority, default=None)
        if best is None:
            return False
        selected = best[0]
        unique_dishes.update((selected['before_dish_id'], selected['after_dish_id']))
        by_date[selected['date_group']] += 1
        classes.update(r['class_key'] for r in best)
        chosen.append([{**r, 'selection_stratum': stratum} for r in best])
        return True

    toppings = [
        rows for rows in ordered if rows[0]['added_ingredients'][0]['name'].strip().lower() in TOPPING_NAMES
    ]
    if toppings:
        choose_one(toppings, 'possible_topping_by_added_ingredient_name')
    while len(chosen) < PAIR_LIMIT:
        if not choose_one(ordered, 'class_and_capture_date_coverage'):
            break
    if len(chosen) != PAIR_LIMIT or len(by_date) < MIN_DATES:
        raise ValueError('Cannot freeze full external sample with required capture-date diversity')
    return [row for group in chosen for row in group], len(toppings)


def selection_plan():
    available = options()
    rows, topping_options = select(available)
    sources = (DATASET, SOURCE, RAW / 'depth_train_ids.txt', RAW / 'depth_test_ids.txt')
    plan = {
        'status': 'frozen_before_fetch_review_and_model_prediction',
        'split': EXTERNAL_SPLIT,
        'sources_sha256': {path.as_posix(): sha256(path) for path in sources},
        'selection': {
            'official_split': 'depth_train only; excludes all 12 original pilot dates',
            'adjacency': 'consecutive Cafe1 metadata IDs, no reused image endpoints',
            'duration_limit_seconds': MAX_SECONDS, 'maximum_pairs_per_date': DATE_LIMIT,
            'image_pair_target': PAIR_LIMIT, 'minimum_distinct_dates': MIN_DATES,
            'discovery_rule': (
                'At most one reserved candidate by exact possible-topping ingredient name if available. '
                'Greedy priority for novel target classes, then unused dates, then rarer novel classes; '
                'stable hash tie order. The reserved candidate can still be full context only.'
            ),
            'possible_topping_ingredient_names': sorted(TOPPING_NAMES),
            'eligible_possible_topping_pairs': topping_options,
            'eligible_image_pairs': len(available),
            'eligible_target_pairs': sum(map(len, available)),
            'eligible_dates': len({window[0]['date_group'] for window in available}),
        },
        'rows': rows,
    }
    plan['fingerprint'] = fingerprint(plan)
    if PLAN.exists():
        if read_json(PLAN) != plan:
            raise ValueError('Frozen external sample differs. Do not replace it in this experiment.')
    else:
        atomic_json(PLAN, plan)
    return plan


def download_rgb(dish):
    path = EXTERNAL_RAW / 'imagery' / dish / 'rgb.png'
    relative = f'nutrition5k_dataset/imagery/realsense_overhead/{dish}/rgb.png'
    info = fetch(BASE + relative, path, limit=2_000_000)
    with Image.open(path) as image:
        if image.size != (640, 480) or image.format != 'PNG':
            raise ValueError(f'Invalid official overhead RGB format: {dish}')
        image.verify()
    print(f'{dish}: {info["bytes"]} bytes, verified RGB', flush=True)
    return dish, {'rgb_path': path.as_posix(), 'rgb_sha256': info['sha256']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Download only the frozen public RGB endpoints.')
    parser.add_argument('--plan-only', action='store_true', help='Freeze metadata selection without images.')
    args = parser.parse_args()
    plan = selection_plan()
    rows = plan['rows']
    if args.plan_only:
        print(plan['selection'])
        return
    endpoints = sorted({row[f'{side}_dish_id'] for row in rows for side in ('before', 'after')})
    if args.download:
        with ThreadPoolExecutor(max_workers=4) as pool:
            images = dict(pool.map(download_rgb, endpoints))
    else:
        for dish in endpoints:
            if not (EXTERNAL_RAW / 'imagery' / dish / 'rgb.png').is_file():
                parser.error('Frozen external RGB is incomplete. First run with --download.')
        images = dict(map(download_rgb, endpoints))
    image_lock = {'selection_fingerprint': plan['fingerprint'], 'endpoints': images}
    if IMAGE_LOCK.exists():
        if read_json(IMAGE_LOCK) != image_lock:
            raise ValueError('The frozen external RGB bytes changed after the contact sheets were prepared.')
    else:
        atomic_json(IMAGE_LOCK, image_lock)
    hydrated = []
    for row in rows:
        hydrated.append({
            **row,
            **{
                f'{side}_{key}': value for side in ('before', 'after')
                for key, value in images[row[f'{side}_dish_id']].items()
            },
        })
    if args.download:
        write_contacts(hydrated, OUT, (EXTERNAL_SPLIT,))
    reviews = sorted(OUT.glob('manual-*.json'))
    reviewed = apply_reviews(hydrated, reviews)
    manifest = {
        'format_version': 1,
        'dataset': 'Nutrition5k Cafe1 official depth-train RGB, off-pilot dates',
        'selection_fingerprint': plan['fingerprint'],
        'sources_sha256': {path.as_posix(): sha256(path) for path in (PLAN, IMAGE_LOCK, *reviews)},
        'summary': summarize(reviewed, (EXTERNAL_SPLIT,)),
        'rows': reviewed,
    }
    manifest['fingerprint'] = fingerprint(manifest)
    atomic_json(OUT / 'manifest.json', manifest)
    print(manifest['summary'], flush=True)


if __name__ == '__main__':
    main()
