"""Prepare new multi-target Nutrition5k dishes on dates held out from training."""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_access import BASE, ROOT as RAW, fetch
from .nutrition5k_external_ranking import (
    CONTEXT_SELECTION, DATASET, OFFICIAL_TEST, OFFICIAL_TRAIN, PLAN as RANK_SELECTION,
    SOURCE, capture_date, parse_row,
)
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G
from .nutrition5k_portion_coverage_data import SELECTION as COVERAGE_SELECTION
from .nutrition5k_unchanged_pairs import timestamp


OUT = Path('research/portionnet/item-locator-external-v1')
IMAGES = Path('data/raw/nutrition5k-item-locator-external-v1/imagery')
PLAN = OUT / 'frozen-selection.json'
MANIFEST = OUT / 'manifest.json'
CLASS_KEYS = tuple(key for key, _, _ in CLASSES)
RGB_TEST = RAW / 'rgb_test_ids.txt'
MIN_OLD_DISH_SEPARATION_SECONDS = 300
MULTI_COUNT = 12
NEGATIVE_COUNT = 2


def order_key(dish):
    return hashlib.sha256(f'keepfit-item-locator-external-v1:{dish}'.encode()).hexdigest()


def references():
    pilot = read_json(DATASET)['rows']
    context = read_json(CONTEXT_SELECTION)['rows']
    rank = read_json(RANK_SELECTION)['rows']
    coverage = read_json(COVERAGE_SELECTION)['rows']
    training_and_pilot_dates = {row['date_group'] for row in pilot}
    training_and_pilot_dates.update(row['date_group'] for row in coverage if row['role'] != 'holdout')
    previous_ids = {value for row in pilot + context + rank + coverage for key, value in row.items()
                    if key == 'dish_id' or key.endswith('_dish_id')}
    previous_dates = {capture_date(dish) for dish in previous_ids}
    gaps_by_date = defaultdict(list)
    for dish in previous_ids:
        gaps_by_date[capture_date(dish)].append(timestamp(dish))
    return training_and_pilot_dates, previous_dates, previous_ids, gaps_by_date


def candidates():
    blocked_dates, old_dates, old_ids, times = references()
    train = set(OFFICIAL_TRAIN.read_text(encoding='utf-8').split())
    tests = set(OFFICIAL_TEST.read_text(encoding='utf-8').split()) | set(RGB_TEST.read_text(encoding='utf-8').split())
    mapping = {f'ingr_{source:010d}': index for index, (_, _, sources) in enumerate(CLASSES) for source in sources}
    counts = {'strict_new_date_samples': Counter(), 'strict_new_date_days_by_item_count': defaultdict(set)}
    cohort = []
    with SOURCE.open(encoding='utf-8', newline='') as metadata:
        for fields in csv.reader(metadata):
            dish = fields[0]
            date = capture_date(dish)
            if dish not in train or dish in old_ids | tests or date in blocked_dates:
                continue
            parsed = parse_row(fields)
            if parsed['flags']:
                continue
            grams = [Decimal(0)] * len(CLASSES)
            ingredients = []
            for offset in range(6, len(fields), 7):
                item, label, raw_weight = fields[offset:offset + 3]
                weight = Decimal(raw_weight)
                if item in mapping:
                    grams[mapping[item]] += weight
                if weight > 0:
                    ingredients.append(label)
            eligible = [key for key, weight in zip(CLASS_KEYS, grams, strict=True) if weight >= ITEM_MIN_G]
            if date not in old_dates:
                counts['strict_new_date_samples'][len(eligible)] += 1
                counts['strict_new_date_days_by_item_count'][len(eligible)].add(date)
            nearest = min((abs(timestamp(dish) - other) for other in times[date]), default=None)
            if nearest is not None and nearest < MIN_OLD_DISH_SEPARATION_SECONDS:
                continue
            cohort.append({
                'dish_id': dish, 'date_group': date, 'split': 'external',
                'class_grams': [float(weight) for weight in grams],
                'targets': parsed['targets'], 'food_names': ingredients,
                'eligible_classes': eligible, 'eligible_count': len(eligible),
                'cohort_role': 'multi' if len(eligible) >= 2 else 'single' if eligible else 'none',
                'nearest_previous_dish_seconds': nearest, 'previously_used_date': date in old_dates,
            })
    counts['strict_new_date_days_by_item_count'] = {
        key: len(days) for key, days in counts['strict_new_date_days_by_item_count'].items()
    }
    return cohort, counts, blocked_dates, old_dates


def choose(cohort):
    multi = [row for row in cohort if row['cohort_role'] == 'multi']
    abundance = Counter(key for row in multi for key in row['eligible_classes'])
    used = set()
    class_counts = Counter()
    combinations = Counter()
    chosen = []
    for _ in range(MULTI_COUNT):
        options = [row for row in multi if row['date_group'] not in used]

        def priority(row):
            classes = row['eligible_classes']
            return (sum(class_counts[key] == 0 for key in classes),
                    sum(1 / (1 + class_counts[key]) for key in classes),
                    sum(1 / abundance[key] for key in classes),
                    -combinations[tuple(classes)], order_key(row['dish_id']))

        best = max(options, key=priority)
        chosen.append(best)
        used.add(best['date_group'])
        class_counts.update(best['eligible_classes'])
        combinations[tuple(best['eligible_classes'])] += 1
    assert set(class_counts) == set(CLASS_KEYS)
    # Strict absent controls contain no grams for any scope category, including sub-threshold portions.
    none = sorted((row for row in cohort if not any(row['class_grams']) and not row['previously_used_date']),
                  key=lambda row: order_key(row['dish_id']))
    for _ in range(NEGATIVE_COUNT):
        best = next(row for row in none if row['date_group'] not in used)
        chosen.append(best)
        used.add(best['date_group'])
    assert len(chosen) == len(used) == MULTI_COUNT + NEGATIVE_COUNT
    return chosen


def selection():
    if PLAN.is_file():
        locked = read_json(PLAN)
        assert locked['fingerprint'] == fingerprint({key: value for key, value in locked.items() if key != 'fingerprint'})
        assert all(sha256(path) == digest for path, digest in locked['sources_sha256'].items())
        return locked
    pool, strict, blocked, old = candidates()
    multi = [row for row in pool if row['cohort_role'] == 'multi']
    rows = choose(pool)
    sources = (SOURCE, OFFICIAL_TRAIN, OFFICIAL_TEST, RGB_TEST, DATASET, CONTEXT_SELECTION, RANK_SELECTION, COVERAGE_SELECTION)
    plan = {
        'scope': 'Metadata-frozen Cafe1 multi-target development holdout; RGB and output scores not used in selection.',
        'class_keys': list(CLASS_KEYS),
        'eligibility_threshold_g': ITEM_MIN_G,
        'sources_sha256': {path.as_posix(): sha256(path) for path in sources},
        'excluded_training_and_pilot_dates': sorted(blocked),
        'previous_eval_or_train_dates': sorted(old),
        'minimum_gap_from_prior_dish_seconds': MIN_OLD_DISH_SEPARATION_SECONDS,
        'support': {**strict, 'fallback_multi_dishes': len(multi),
                    'fallback_multi_dates': len({row['date_group'] for row in multi})},
        'sample_rule': 'One dish per date. Select class-balanced 12 multi-target days; two zero-supported-item plates on previously unused dates.',
        'rows': rows,
    }
    plan['fingerprint'] = fingerprint(plan)
    atomic_json(PLAN, plan)
    return plan


def image_info(row, download):
    dish = row['dish_id']
    path = IMAGES / dish / 'rgb.png'
    if not path.exists() and not download:
        raise FileNotFoundError(f'Run with --download to get {dish}.')
    url = BASE + f'nutrition5k_dataset/imagery/realsense_overhead/{dish}/rgb.png'
    data = fetch(url, path, limit=2_000_000)
    with Image.open(path) as image:
        assert image.format == 'PNG' and image.size == (640, 480), dish
        image.verify()
    return {**row, 'rgb_path': path.as_posix(), 'rgb_sha256': data['sha256'], 'rgb_bytes': data['bytes']}


def contacts(rows):
    directory = OUT / 'contacts'
    directory.mkdir(parents=True, exist_ok=True)
    reviewed = sorted(rows, key=lambda row: order_key('contact:' + row['dish_id']))
    for start in range(0, len(reviewed), 4):
        group = reviewed[start:start + 4]
        canvas = Image.new('RGB', (672, 285 * ((len(group) + 1) // 2)), '#f4f4f4')
        draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(group):
            x, y = 8 + i % 2 * 336, 285 * (i // 2)
            draw.text((x, y + 5), f"{row['dish_id']} | {row['date_group']}", fill='#222222')
            names = ', '.join(row['eligible_classes']) or 'no supported target on plate'
            draw.text((x, y + 23), names, fill='#222222')
            with Image.open(row['rgb_path']) as im:
                canvas.paste(im.convert('RGB').resize((320, 240), Image.Resampling.LANCZOS), (x, y + 41))
        canvas.save(directory / f'locator-{start // 4 + 1:02d}.jpg', quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    plan = selection()
    class_counts = dict(Counter(key for row in plan['rows'] for key in row['eligible_classes']))
    print('Frozen selection:', len(plan['rows']), 'dishes;', class_counts, flush=True)
    if args.plan_only:
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda row: image_info(row, args.download), plan['rows']))
    assert len({row['rgb_sha256'] for row in rows}) == len(rows)
    manifest = {
        'selection_fingerprint': plan['fingerprint'], 'class_keys': list(CLASS_KEYS),
        'sources_sha256': {PLAN.as_posix(): sha256(PLAN), **plan['sources_sha256']},
        'official_test_image_count': 0, 'scope': plan['scope'], 'rows': rows,
        'summary': {'class_positive_counts': class_counts, 'dates': len({row['date_group'] for row in rows}),
                    'cohort_roles': dict(Counter(row['cohort_role'] for row in rows))},
    }
    manifest['fingerprint'] = fingerprint(manifest)
    if MANIFEST.is_file():
        assert read_json(MANIFEST) == manifest, 'External image hashes or cohort changed'
    else:
        atomic_json(MANIFEST, manifest)
    contacts(rows)
    print('Verified external manifest:', manifest['summary'], flush=True)


if __name__ == '__main__':
    main()
