"""Freeze and prepare off-pilot same-ingredient Nutrition5k rank pairs."""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_access import BASE, ROOT as RAW, fetch
from .nutrition5k_external_context import PLAN as CONTEXT_SELECTION, capture_date
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G
from .nutrition5k_pilot_data import OUT as PILOT, parse_row


OUT = Path('research/portionnet/item-rank-external-v1')
IMAGERY = Path('data/raw/nutrition5k-rank-external-v1/imagery')
PLAN = OUT / 'frozen-selection.json'
RGB_LOCK = OUT / 'image-lock.json'
DATASET = PILOT / 'dataset.json'
SOURCE = RAW / 'dish_metadata_cafe1.csv'
OFFICIAL_TRAIN = RAW / 'depth_train_ids.txt'
OFFICIAL_TEST = RAW / 'depth_test_ids.txt'
MIN_GAP = Decimal(20)
MIN_RATIO = Decimal('1.25')
MIN_TARGET_SHARE = Decimal('.70')
PAIRS_PER_CLASS = 2
SALT = 'keepfit-same-food-rank-external-v1'


def hash_order(text):
    return hashlib.sha256(f'{SALT}:{text}'.encode()).hexdigest()


def endpoint_options(excluded_dates):
    official_train = set(OFFICIAL_TRAIN.read_text(encoding='utf-8').split())
    official_test = set(OFFICIAL_TEST.read_text(encoding='utf-8').split())
    by_ingredient = {f'ingr_{i:010d}': key for key, _, ids in CLASSES for i in ids}
    endpoints = defaultdict(list)
    with SOURCE.open(newline='', encoding='utf-8') as stream:
        for fields in csv.reader(stream):
            dish = fields[0]
            date = capture_date(dish)
            if dish not in official_train or dish in official_test or date in excluded_dates:
                continue
            if parse_row(fields)['flags']:
                continue
            total = Decimal(fields[2])
            ingredients = [
                (fields[i], Decimal(fields[i + 2]))
                for i in range(6, len(fields), 7) if fields[i] in by_ingredient
            ]
            present_classes = Counter(by_ingredient[item] for item, grams in ingredients if grams > 0)
            for item, grams in ingredients:
                key = by_ingredient[item]
                if grams < ITEM_MIN_G or present_classes[key] != 1 or grams < total * MIN_TARGET_SHARE:
                    continue
                endpoints[item].append({
                    'dish_id': dish, 'date_group': date, 'weight_g': grams, 'plate_weight_g': total,
                })
    return endpoints, by_ingredient


def pair_options(endpoints, by_ingredient):
    by_class = defaultdict(list)
    for item, eligible in endpoints.items():
        for low, high in combinations(sorted(eligible, key=lambda row: (row['weight_g'], row['dish_id'])), 2):
            gap = high['weight_g'] - low['weight_g']
            if low['date_group'] == high['date_group'] or gap < MIN_GAP:
                continue
            if high['weight_g'] < low['weight_g'] * MIN_RATIO:
                continue
            key = by_ingredient[item]
            by_class[key].append((item, low, high))
    return by_class


def sample(by_class):
    classes = sorted((key for key, _, _ in CLASSES), key=lambda key: (len(by_class[key]), key))
    # With fixed class counts, start with the classes having fewest eligible pairs.
    # Retry deterministic hash orders only when dates conflict before all slots are filled.
    for attempt in range(64):
        order = {}
        for key in classes:
            order[key] = sorted(by_class[key], key=lambda r: hash_order(
                f"seed{attempt}:{r[1]['dish_id']}:{r[2]['dish_id']}"
            ))
        used_dates = set()
        selected = []
        for key in classes * PAIRS_PER_CLASS:
            pair = next((r for r in order[key] if not ({r[1]['date_group'], r[2]['date_group']} & used_dates)), None)
            if pair is None:
                break
            item, low, high = pair
            used_dates.update((low['date_group'], high['date_group']))
            selected.append({
                'split': 'external_dev', 'class_key': key, 'target_ingredient_id': item,
                'low_dish_id': low['dish_id'], 'high_dish_id': high['dish_id'],
                'low_date_group': low['date_group'], 'high_date_group': high['date_group'],
                'low_weight_g': float(low['weight_g']), 'high_weight_g': float(high['weight_g']),
                'low_plate_weight_g': float(low['plate_weight_g']), 'high_plate_weight_g': float(high['plate_weight_g']),
                'low_target_plate_share': float(low['weight_g'] / low['plate_weight_g']),
                'high_target_plate_share': float(high['weight_g'] / high['plate_weight_g']),
                'gap_g': float(high['weight_g'] - low['weight_g']),
                'high_low_ratio': float(high['weight_g'] / low['weight_g']),
            })
        if len(selected) == len(classes) * PAIRS_PER_CLASS:
            return selected, attempt
    raise ValueError('Unable to freeze requested pairs with globally disjoint dates')


def build_selection():
    pilot_dates = {r['date_group'] for r in read_json(DATASET)['rows']}
    context_dates = {r['date_group'] for r in read_json(CONTEXT_SELECTION)['rows']}
    excluded = pilot_dates | context_dates
    endpoints, by_ingredient = endpoint_options(excluded)
    proposals = pair_options(endpoints, by_ingredient)
    chosen, attempt = sample(proposals)
    chosen.sort(key=lambda r: hash_order(f"pair-id:{r['low_dish_id']}:{r['high_dish_id']}"))
    sources = (DATASET, CONTEXT_SELECTION, SOURCE, OFFICIAL_TRAIN, OFFICIAL_TEST)
    chosen = [{'pair_id': f'rank-{i:02d}', **r} for i, r in enumerate(chosen, 1)]
    plan = {
        'status': 'frozen_before_images_review_or_model_predictions',
        'sources_sha256': {path.as_posix(): sha256(path) for path in sources},
        'rules': {
            'source_split': 'Nutrition5k Cafe1 official depth_train only',
            'excluded_capture_dates': sorted(excluded), 'global_unique_endpoint_dates': True,
            'pair_target': 'same raw ingredient ID with no additional alias of the same class at either endpoint',
            'min_weight_g': ITEM_MIN_G, 'minimum_dominant_ingredient_weight_share': float(MIN_TARGET_SHARE),
            'minimum_pair_gap_g': float(MIN_GAP), 'minimum_high_low_ratio': float(MIN_RATIO),
            'pairs_per_class': PAIRS_PER_CLASS, 'fixed_hash_order_first_feasible_attempt': attempt,
            'selection_is_independent_of_prediction': True,
        },
        'candidate_support': {
            'eligible_plate_count': sum(map(len, endpoints.values())),
            'eligible_date_count': len({r['date_group'] for values in endpoints.values() for r in values}),
            'eligible_pair_count_by_class': {key: len(values) for key, values in sorted(proposals.items())},
        },
        'rows': chosen,
    }
    plan['fingerprint'] = fingerprint(plan)
    if PLAN.exists():
        if read_json(PLAN) != plan:
            raise ValueError('Frozen rank selection changed')
    else:
        atomic_json(PLAN, plan)
    return plan


def load_rgb(dish):
    path = IMAGERY / dish / 'rgb.png'
    rel = f'nutrition5k_dataset/imagery/realsense_overhead/{dish}/rgb.png'
    response = fetch(BASE + rel, path, limit=2_000_000)
    with Image.open(path) as image:
        if image.size != (640, 480) or image.format != 'PNG':
            raise ValueError(f'Unexpected official RGB format: {dish}')
        image.verify()
    print(f'{dish}: {response["bytes"]} bytes, verified RGB', flush=True)
    return dish, {'rgb_path': path.as_posix(), 'rgb_sha256': response['sha256']}


def write_blind_contacts(rows):
    directory = OUT / 'contacts'
    directory.mkdir(parents=True, exist_ok=True)
    names = {row['pair_id']: row['class_key'] for row in rows}
    # Balance direction without exposing source IDs or weights to the reviewers.
    orientation = sorted(names, key=lambda pair: hash_order(f'review-side:{pair}'))
    low_left = set(orientation[:len(orientation) // 2])
    for start in range(0, len(rows), 3):
        page = rows[start:start + 3]
        canvas = Image.new('RGB', (672, 275 * len(page)), '#f4f4f4')
        draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(page):
            key = row['pair_id']
            sides = ('low', 'high') if key in low_left else ('high', 'low')
            y = 275 * i
            draw.text((8, y + 5), f'{key}  target: {names[key]}', fill='#202020')
            for x, side, letter in zip((8, 344), sides, ('A', 'B'), strict=True):
                draw.text((x + 304, y + 5), letter, fill='#202020')
                with Image.open(row[f'{side}_rgb_path']) as image:
                    canvas.paste(image.convert('RGB').resize((320, 240), Image.Resampling.LANCZOS), (x, y + 23))
        canvas.save(directory / f'rank-{start // 3 + 1:02d}.jpg', quality=93)


def merge_reviews(rows, files):
    expected = {r['pair_id'] for r in rows}
    checked = {}
    for path in files:
        for review in read_json(path)['rows']:
            pair = review['pair_id']
            if pair not in expected or pair in checked or review['status'] not in {'confirmed', 'excluded'}:
                raise ValueError(f'Invalid or duplicate visual review: {pair}')
            checked[pair] = {**review, 'source': path.as_posix()}
    reviewed = []
    for row in rows:
        review = checked.get(row['pair_id'], {})
        reviewed.append({
            **row, 'review_status': review.get('status', 'pending'),
            'confirmed': review.get('status') == 'confirmed',
            'review_notes': review.get('notes'), 'review_flags': review.get('flags', []),
            'review_source': review.get('source'),
        })
    return reviewed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Download the frozen public overhead RGBs')
    parser.add_argument('--plan-only', action='store_true', help='Freeze selection without image download')
    args = parser.parse_args()
    plan = build_selection()
    rows = plan['rows']
    if args.plan_only:
        print(plan['rules'], plan['candidate_support'], flush=True)
        return
    dishes = sorted({row[f'{side}_dish_id'] for side in ('low', 'high') for row in rows})
    if args.download:
        with ThreadPoolExecutor(max_workers=4) as pool:
            images = dict(pool.map(load_rgb, dishes))
    else:
        if any(not (IMAGERY / dish / 'rgb.png').is_file() for dish in dishes):
            parser.error('Rank RGB files are incomplete. First run with --download.')
        images = dict(map(load_rgb, dishes))
    lock = {'selection_fingerprint': plan['fingerprint'], 'endpoints': images}
    if RGB_LOCK.exists():
        if read_json(RGB_LOCK) != lock:
            raise ValueError('Rank RGB bytes changed after freezing the images')
    else:
        atomic_json(RGB_LOCK, lock)
    for row in rows:
        for side in ('low', 'high'):
            for key, value in images[row[f'{side}_dish_id']].items():
                row[f'{side}_{key}'] = value
    if args.download:
        write_blind_contacts(rows)
    files = sorted(OUT.glob('manual-*.json'))
    rows = merge_reviews(rows, files)
    manifest = {
        'format_version': 1,
        'dataset': 'Nutrition5k Cafe1 off-pilot dominant-ingredient same-class RGB rank pairs',
        'selection_fingerprint': plan['fingerprint'],
        'sources_sha256': {path.as_posix(): sha256(path) for path in (PLAN, RGB_LOCK, *files)},
        'summary': {
            'review_status_counts': dict(Counter(r['review_status'] for r in rows)),
            'pair_count_by_class': dict(Counter(r['class_key'] for r in rows)),
            'confirmed_pair_count_by_class': dict(Counter(r['class_key'] for r in rows if r['confirmed'])),
            'unique_dates': len({row[f'{side}_date_group'] for side in ('low', 'high') for row in rows}),
        },
        'rows': rows,
    }
    manifest['fingerprint'] = fingerprint(manifest)
    atomic_json(OUT / 'manifest.json', manifest)
    print(manifest['summary'], flush=True)


if __name__ == '__main__':
    main()
