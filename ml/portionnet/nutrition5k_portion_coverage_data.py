"""Freeze matched center/range augmentation frames and date-isolated holdouts."""

import argparse
import csv
import site
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_access import BASE, fetch
from .nutrition5k_external_ranking import (
    CONTEXT_SELECTION, DATASET, OFFICIAL_TEST, OFFICIAL_TRAIN, PLAN as RANK_SELECTION,
    SOURCE, capture_date, hash_order, parse_row,
)
from .nutrition5k_item_region_ablation import MANIFEST as REGIONS
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G


OUT = Path('research/portionnet/item-portion-coverage-v1')
IMAGERY = Path('data/raw/nutrition5k-portion-coverage-v1/imagery')
SELECTION = OUT / 'frozen-selection.json'
MANIFEST = OUT / 'manifest.json'
MAX_SHARE_DIFF = .18
MIN_GAP_G = 20.
MIN_SAME_DAY_SECONDS = 120
MIN_HOLDOUT_DATES = 6
ALLOWED_FALLBACKS = ((4, 4, 3), (4, 4, 2), (4, 3, 3), (3, 4, 3), (3, 4, 2), (3, 3, 3))
ATTEMPT_SECONDS = 12
MAX_PAIR_DAY_GAP = 14
MAX_TRAIN_ITEMS_PER_DATE = 4


def candidate_panels(min_share):
    pilot = read_json(DATASET)['rows']
    pilot_train_days = {row['date_group'] for row in pilot if row['split'] == 'train'}
    previous_days = {row['date_group'] for row in pilot + read_json(CONTEXT_SELECTION)['rows']}
    previous_days.update(
        row[f'{side}_date_group'] for row in read_json(RANK_SELECTION)['rows'] for side in ('low', 'high')
    )
    augmentation_blocked = previous_days - pilot_train_days
    pilot_ids = {row['dish_id'] for row in pilot}
    official_ids = (set(OFFICIAL_TRAIN.read_text().split()) - set(OFFICIAL_TEST.read_text().split())
                    - set(OFFICIAL_TEST.with_name('rgb_test_ids.txt').read_text().split()))
    ingredient_to_class = {f'ingr_{i:010d}': key for key, _, ids in CLASSES for i in ids}
    support = defaultdict(list)
    for row in read_json(REGIONS)['rows']:
        if row['split'] == 'train' and row['reviewed']:
            support[row['class_key']].append(row['weight_g'])
    quantiles = {key: np.quantile(values, (.2, .25, .5, .75, .8)).tolist() for key, values in support.items()}
    candidates = defaultdict(list)
    with SOURCE.open(newline='', encoding='utf-8') as stream:
        for row in csv.reader(stream):
            dish = row[0]
            if dish not in official_ids or dish in pilot_ids:
                continue
            date = capture_date(dish)
            if date in augmentation_blocked or parse_row(row)['flags']:
                continue
            total = Decimal(row[2])
            ingredients = [(row[i], row[i + 1], Decimal(row[i + 2])) for i in range(6, len(row), 7)]
            classes_present = Counter(ingredient_to_class[item] for item, _, grams in ingredients
                                      if item in ingredient_to_class and grams > 0)
            for item, item_name, grams in ingredients:
                key = ingredient_to_class.get(item)
                if key is None or grams < ITEM_MIN_G or classes_present[key] != 1 or grams < total * Decimal(str(min_share)):
                    continue
                others = [name for other_id, name, weight in ingredients if other_id != item and weight > 0]
                candidates[item].append({
                    'dish_id': dish, 'class_key': key, 'target_ingredient_id': item, 'target_ingredient_name': item_name,
                    'date_group': date, 'weight_g': float(grams), 'plate_weight_g': float(total),
                    'target_mass_share': float(grams / total), 'other_foods': others,
                })
    pairs = []
    holdout = []
    for item, pool in sorted(candidates.items()):
        low, inner_low, _, inner_high, high = quantiles[ingredient_to_class[item]]
        for center in pool:
            if center['date_group'] not in previous_days:
                holdout.append(center)
            if not inner_low <= center['weight_g'] <= inner_high:
                continue
            for edge in pool:
                separation = abs(int(center['dish_id'].split('_')[1]) - int(edge['dish_id'].split('_')[1]))
                if abs(edge['weight_g'] - center['weight_g']) < MIN_GAP_G:
                    continue
                if not (edge['weight_g'] < low or edge['weight_g'] > high):
                    continue
                if abs(edge['target_mass_share'] - center['target_mass_share']) > MAX_SHARE_DIFF:
                    continue
                if date_distance(center, edge) > MAX_PAIR_DAY_GAP:
                    continue
                if center['date_group'] == edge['date_group'] and separation < MIN_SAME_DAY_SECONDS:
                    continue
                pairs.append((center, edge))
    return pairs, holdout, quantiles, previous_days, augmentation_blocked


def date_distance(left, right):
    return abs((date.fromisoformat(left['date_group']) - date.fromisoformat(right['date_group'])).days)


def scipy_solver():
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_array
    except ModuleNotFoundError:
        for companion in (Path('.venv/Lib/site-packages').resolve(), Path(site.getusersitepackages())):
            if companion.is_dir():
                sys.path.append(str(companion))
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_array
    return Bounds, LinearConstraint, milp, coo_array


def select_panels(pairs, pool, quantiles, class_count, train_per_class, holdout_per_class, same_dates, both_tails):
    Bounds, LinearConstraint, milp, coo_array = scipy_solver()
    n, h = len(pairs), len(pool)
    classes = sorted(quantiles)
    dates = sorted({row['date_group'] for sub in pairs for row in sub} | {row['date_group'] for row in pool})
    first_class = n + h
    first_train_date = first_class + len(classes)
    first_hold_date = first_train_date + len(dates)
    size = first_hold_date + len(dates)
    class_indices = {key: first_class + i for i, key in enumerate(classes)}
    train_indices = {day: first_train_date + i for i, day in enumerate(dates)}
    hold_indices = {day: first_hold_date + i for i, day in enumerate(dates)}
    coordinates, coefficients, lo, hi = [[], []], [], [], []

    def require(terms, lower, upper):
        for index, coefficient in terms:
            coordinates[0].append(len(lo))
            coordinates[1].append(index)
            coefficients.append(coefficient)
        lo.append(lower)
        hi.append(upper)

    for key, selected in class_indices.items():
        class_pairs = [(i, b) for i, (a, b) in enumerate(pairs) if a['class_key'] == key]
        require([(i, 1) for i, _ in class_pairs] + [(selected, -train_per_class)], 0, 0)
        require([(n + i, 1) for i, row in enumerate(pool) if row['class_key'] == key]
                + [(selected, -holdout_per_class)], 0, 0)
        if both_tails:
            min_g, _, _, _, max_g = quantiles[key]
            require([(i, 1) for i, row in class_pairs if row['weight_g'] < min_g] + [(selected, -1)], 0, np.inf)
            require([(i, 1) for i, row in class_pairs if row['weight_g'] > max_g] + [(selected, -1)], 0, np.inf)
    require([(i, 1) for i in class_indices.values()], class_count, class_count)

    for day in dates:
        centers = {i for i, (a, _) in enumerate(pairs) if a['date_group'] == day}
        edges = {i for i, (_, b) in enumerate(pairs) if b['date_group'] == day}
        if same_dates:
            require([(i, 1) for i in sorted(centers - edges)] + [(i, -1) for i in sorted(edges - centers)], 0, 0)
        for group in (centers, edges):
            require([(i, 1) for i in sorted(group)] + [(train_indices[day], -MAX_TRAIN_ITEMS_PER_DATE)], -np.inf, 0)
        held = [n + i for i, row in enumerate(pool) if row['date_group'] == day]
        require([(i, 1) for i in held] + [(hold_indices[day], -len(held))], -np.inf, 0)
        require([(i, 1) for i in held] + [(hold_indices[day], -1)], 0, np.inf)
        require([(train_indices[day], 1), (hold_indices[day], 1)], 0, 1)
    require([(i, 1) for i in hold_indices.values()], MIN_HOLDOUT_DATES, np.inf)

    used = defaultdict(set)
    for i, panels in enumerate(pairs + [(row,) for row in pool]):
        for row in panels:
            used[row['dish_id']].add(i)
            used[row['date_group'], row['class_key'], row['weight_g']].add(i)
    for group in used.values():
        if len(group) > 1:
            require([(i, 1) for i in sorted(group)], 0, 1)

    objectives = np.zeros(size)
    for i, (center, edge) in enumerate(pairs):
        central_mass = quantiles[center['class_key']][2]
        objectives[i] = (
            abs(center['target_mass_share'] - edge['target_mass_share'])
            + .025 * date_distance(center, edge)
            + .025 * abs(len(center['other_foods']) - len(edge['other_foods']))
            + .001 * abs(center['weight_g'] - central_mass)
            + 1e-5 * int(hash_order(center['dish_id'] + edge['dish_id'])[:4], 16) / 65535
        )
    for i, row in enumerate(pool):
        objectives[n + i] = .001 * int(hash_order(row['dish_id'])[:4], 16) / 65535
    matrix = coo_array((coefficients, coordinates), shape=(len(lo), size)).tocsr()
    result = milp(objectives, integrality=np.ones(size), bounds=Bounds(np.zeros(size), np.ones(size)),
                  constraints=LinearConstraint(matrix, lo, hi), options={'time_limit': ATTEMPT_SECONDS})
    if result.x is None:
        return None, None, str(result.message)
    selected = [pair for i, pair in enumerate(pairs) if result.x[i] > .5]
    held = [row for i, row in enumerate(pool) if result.x[n + i] > .5]
    verify_selection(selected, held, class_count, train_per_class, holdout_per_class, same_dates)
    return selected, held, str(result.message)


def verify_selection(pairs, held, class_count, train_per_class, holdout_per_class, same_dates):
    center, edge = (list(c for c, _ in pairs), list(e for _, e in pairs))
    assert len(center) == len(edge) == class_count * train_per_class
    assert all(a['class_key'] == b['class_key'] and a['target_ingredient_id'] == b['target_ingredient_id']
               for a, b in pairs)
    if same_dates:
        assert Counter(r['date_group'] for r in center) == Counter(r['date_group'] for r in edge)
    assert not {r['date_group'] for r in center + edge} & {r['date_group'] for r in held}
    assert len({r['date_group'] for r in held}) >= MIN_HOLDOUT_DATES
    classes = set(r['class_key'] for r in center)
    assert Counter(r['class_key'] for r in center) == dict.fromkeys(classes, train_per_class)
    assert Counter(r['class_key'] for r in held) == dict.fromkeys(classes, holdout_per_class)
    assert len({r['dish_id'] for r in center + edge + held}) == len(center + edge + held)
    assert len({(r['date_group'], r['class_key'], r['weight_g']) for r in center + edge + held}) == len(center + edge + held)


def frozen_selection():
    if SELECTION.exists():
        value = read_json(SELECTION)
        copy = {key: val for key, val in value.items() if key != 'fingerprint'}
        assert fingerprint(copy) == value['fingerprint']
        assert all(sha256(path) == digest for path, digest in value['sources_sha256'].items())
        return value
    attempts = []
    for min_share, exact, both_tails in ((.55, True, True), (.55, False, False), (.45, False, False), (.40, False, False)):
        pairs, pool, quantiles, previous_days, blocked = candidate_panels(min_share)
        for augment, classes, val in ALLOWED_FALLBACKS:
            selected, held, status = select_panels(pairs, pool, quantiles, classes, augment, val, exact, both_tails)
            attempts.append({'per_arm_per_class': augment, 'classes': classes, 'holdout_per_class': val,
                             'exact_date_histogram': exact, 'both_tails_each_class': both_tails,
                             'min_target_total_share': min_share, 'status': status})
            print(attempts[-1], flush=True)
            if selected is not None:
                break
        if selected is not None:
            break
    else:
        raise ValueError('Insufficient data for the prescribed training and holdout cohorts.')
    rows = []
    for i, panels in enumerate(selected, 1):
        for role, row in zip(('center', 'range'), panels, strict=True):
            rows.append({'role': role, 'pair_id': f'coverage-augment-{i:02d}', **row})
    for i, row in enumerate(held, 1):
        rows.append({'role': 'holdout', 'pair_id': f'coverage-holdout-{i:02d}', **row})
    if len(rows) > 80:
        raise ValueError('Image budget exceeded')
    output = {
        'status': 'frozen_from_metadata_before_model_predictions',
        'sources_sha256': {path.as_posix(): sha256(path) for path in
                           (DATASET, OFFICIAL_TEST, OFFICIAL_TEST.with_name('rgb_test_ids.txt'), OFFICIAL_TRAIN,
                            SOURCE, CONTEXT_SELECTION, RANK_SELECTION, REGIONS)},
        'rules': {
            'center': 'Original train-weight Q25 through Q75 inclusive',
            'range': 'Outside original train-weight Q20 through Q80',
            'both_tails_each_class': both_tails,
            'class_date_matching': ('Matched source ingredient ID for each pair. Held-out dates never appear in either arm. '
                                    'Require the same overall date counts per arm in the first pass; allow date imbalance if infeasible.'),
            'solved_exact_date_histogram': exact,
            'max_pair_day_gap': MAX_PAIR_DAY_GAP, 'max_train_items_per_date_per_arm': MAX_TRAIN_ITEMS_PER_DATE,
            'min_pair_gap_g': MIN_GAP_G, 'min_target_total_share': min_share,
            'max_pair_target_share_difference': MAX_SHARE_DIFF, 'minimum_same_day_seconds': MIN_SAME_DAY_SECONDS,
            'excluded_augmentation_dates': sorted(blocked), 'excluded_holdout_dates': sorted(previous_days),
            'no_repeated_dish_or_same_day_class_grams_group': True,
        },
        'base_train_class_quantiles': {key: dict(zip(('q20', 'q25', 'q50', 'q75', 'q80'), val, strict=True))
                                       for key, val in quantiles.items()},
        'plan_attempts': attempts,
        'candidate_augmentation_pairs_by_class': dict(Counter(a['class_key'] for a, _ in pairs)),
        'candidate_holdout_items_by_class': dict(Counter(row['class_key'] for row in pool)),
        'rows': rows,
    }
    output['fingerprint'] = fingerprint(output)
    atomic_json(SELECTION, output)
    return output


def acquire(row, download):
    dish = row['dish_id']
    path = IMAGERY / dish / 'rgb.png'
    if not path.exists() and not download:
        raise FileNotFoundError(f'{path} unavailable locally. Run with --download.')
    url = BASE + f'nutrition5k_dataset/imagery/realsense_overhead/{dish}/rgb.png'
    info = fetch(url, path, limit=2_000_000)
    with Image.open(path) as image:
        if image.format != 'PNG' or image.size != (640, 480):
            raise ValueError(f'Unexpected official RGB size or format: {dish}')
        image.verify()
    return {**row, 'rgb_path': path.as_posix(), 'rgb_sha256': info['sha256'], 'rgb_bytes': info['bytes']}


def write_contacts(rows):
    directory = OUT / 'contacts'
    directory.mkdir(parents=True, exist_ok=True)
    review = sorted(rows, key=lambda row: hash_order('coverage-review:' + row['dish_id']))
    for start in range(0, len(review), 6):
        page = review[start:start + 6]
        canvas = Image.new('RGB', (672, 265 * ((len(page) + 1) // 2)), '#f4f4f4')
        draw = ImageDraw.Draw(canvas)
        for i, row in enumerate(page):
            x, y = 8 + 336 * (i % 2), 265 * (i // 2)
            draw.text((x, y + 5), f"{row['dish_id']} target {row['target_ingredient_name']}", fill='#202020')
            with Image.open(row['rgb_path']) as image:
                canvas.paste(image.convert('RGB').resize((320, 240), Image.Resampling.LANCZOS), (x, y + 21))
        canvas.save(directory / f'coverage-{start // 6 + 1:02d}.jpg', quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    plan = frozen_selection()
    print('Frozen plan counts', dict(Counter(row['role'] for row in plan['rows'])), flush=True)
    if args.plan_only:
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda row: acquire(row, args.download), plan['rows']))
    out = {
        'selection_fingerprint': plan['fingerprint'], 'selection_sha256': sha256(SELECTION),
        'rows': rows, 'official_test_image_count': 0,
        'summary': {role: {'rows': sum(row['role'] == role for row in rows),
                           'dates': dict(Counter(row['date_group'] for row in rows if row['role'] == role)),
                           'classes': dict(Counter(row['class_key'] for row in rows if row['role'] == role))}
                    for role in ('center', 'range', 'holdout')},
    }
    out['fingerprint'] = fingerprint(out)
    if MANIFEST.exists():
        assert read_json(MANIFEST) == out, 'Frozen coverage RGB manifest has changed'
    else:
        atomic_json(MANIFEST, out)
    write_contacts(rows)
    print('Verified manifest', out['summary'], flush=True)


if __name__ == '__main__':
    main()
