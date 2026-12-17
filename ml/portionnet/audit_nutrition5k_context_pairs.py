"""Rebuild context-pair provenance directly from the official source CSV and image bytes."""

import csv
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_item_regions import DATASET, RAW, SOURCE
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G


PILOT_ROOT = Path('research/portionnet/item-context-pairs-v1')
EXTERNAL_ROOT = Path('research/portionnet/item-context-external-v1')


def check(condition, description):
    if not condition:
        raise ValueError(description)


def utc_date(dish_id):
    return datetime.fromtimestamp(int(dish_id.removeprefix('dish_')), timezone.utc).date().isoformat()


def audit(root):
    path = root / 'manifest.json'
    manifest = read_json(path)
    rows = manifest['rows']
    required = {row[f'{side}_dish_id'] for row in rows for side in ('before', 'after')}
    pilot = {row['dish_id']: row for row in read_json(DATASET)['rows']}
    pilot_dates = {row['date_group'] for row in pilot.values()}
    train = set((RAW / 'depth_train_ids.txt').read_text(encoding='utf-8').split())
    test = set((RAW / 'depth_test_ids.txt').read_text(encoding='utf-8').split())
    external = root == EXTERNAL_ROOT
    check(required <= train and not required & test, 'Both endpoints must be official depth-train')
    check(len({row['pair_id'] for row in rows}) == len(rows), 'Duplicate pair ID')
    check(manifest['fingerprint'] == fingerprint({k: v for k, v in manifest.items() if k != 'fingerprint'}),
          'Manifest fingerprint changed')
    for name, digest in manifest['sources_sha256'].items():
        check(sha256(name) == digest, f'Source hash mismatch: {name}')
    if external:
        plan = read_json(root / 'frozen-selection.json')
        check(plan['fingerprint'] == manifest['selection_fingerprint'], 'Selection fingerprint mismatch')
        check({row['pair_id'] for row in plan['rows']} == {row['pair_id'] for row in rows}, 'Selected pairs changed')
        for name, digest in plan['sources_sha256'].items():
            check(sha256(name) == digest, f'Plan source hash mismatch: {name}')

    raw = {}
    chronology = []
    with SOURCE.open(newline='', encoding='utf-8') as stream:
        for values in csv.reader(stream):
            dish = values[0]
            chronology.append(dish)
            if dish in required:
                fields = {values[i]: Decimal(values[i + 2]) for i in range(6, len(values), 7)}
                raw[dish] = Decimal(values[2]), fields
    position = {key: i for i, key in enumerate(sorted(chronology, key=lambda key: int(key[5:])))}
    class_ingredients = {key: ids for key, _, ids in CLASSES}
    seen_rgb = {}
    cohort = Counter()
    roi_availability = Counter()
    for row in rows:
        before = row['before_dish_id']
        after = row['after_dish_id']
        key = row['pair_id']
        check(position[after] - position[before] == 1, f'Nonadjacent source rows: {key}')
        check(0 < int(after[5:]) - int(before[5:]) == row['elapsed_seconds'] <= 90, f'Invalid duration: {key}')
        check(utc_date(before) == utc_date(after) == row['date_group'], f'Date mismatch: {key}')
        if external:
            check(row['split'] == 'external_dev' and row['date_group'] not in pilot_dates, f'External overlap: {key}')
        else:
            check(pilot[before]['split'] == pilot[after]['split'] == row['split'], f'Split mismatch: {key}')
        prior_total, prior = raw[before]
        later_total, later = raw[after]
        check(prior.keys() <= later.keys() and all(later[k] == prior[k] for k in prior),
              f'Existing ingredient grams changed: {key}')
        added = later.keys() - prior.keys()
        check(added and all(later[k] > 0 for k in added), f'No positive added ingredient: {key}')
        check({k['ingredient_id'] for k in row['added_ingredients']} == added, f'Added ingredients differ: {key}')
        for ingredient in row['added_ingredients']:
            check(later[ingredient['ingredient_id']] == Decimal(str(ingredient['weight_g'])),
                  f'Added ingredient weight differs: {key}')
        check(abs(sum(later[k] for k in added) - (later_total - prior_total)) <= Decimal('0.01'),
              f'Plate-weight delta mismatch: {key}')
        check(later_total - prior_total == Decimal(str(row['plate_total_delta_g'])), f'Saved delta mismatch: {key}')
        ids = class_ingredients[row['class_key']]
        before_items = {k for k in prior if int(k.split('_')[-1]) in ids}
        after_items = {k for k in later if int(k.split('_')[-1]) in ids}
        mass = sum(prior[k] for k in before_items)
        check(before_items == after_items == set(row['item_ids']) and mass >= ITEM_MIN_G
              and mass == Decimal(str(row['weight_g'])), f'Unchanged target mismatch: {key}')
        check(row['confirmed'] == (row['review_status'] == 'confirmed'), f'Misaligned review status: {key}')
        for side, dish in [('before', before), ('after', after)]:
            pair = (row[f'{side}_rgb_path'], row[f'{side}_rgb_sha256'])
            if dish not in seen_rgb:
                check(sha256(pair[0]) == pair[1], f'Changed RGB bytes: {dish}')
                seen_rgb[dish] = pair
            check(seen_rgb[dish] == pair, f'Conflicting endpoint hash: {dish}')
        cohort[(row['split'], row['metadata_tier'], row['review_status'])] += 1
        if row['confirmed'] and not external and row['metadata_tier'] == 'single_ingredient':
            both = all(row.get(f'{side}_mask_path') for side in ('before', 'after'))
            roi_availability[(row['split'], both)] += 1
    result = {
        'status': 'passed', 'manifest_sha256': sha256(path), 'manifest_fingerprint': manifest['fingerprint'],
        'targets_verified': len(rows), 'unique_windows_verified': len({r['image_pair_id'] for r in rows}),
        'endpoint_rgb_sha256_verified': len(seen_rgb), 'source_dates_seen': sorted({r['date_group'] for r in rows}),
        'cohorts': [{'split': split, 'tier': tier, 'review_status': review, 'targets': n}
                    for (split, tier, review), n in sorted(cohort.items())],
        'confirmed_single_add_reviewed_roi_availability': [
            {'split': split, 'both_regions_available': both, 'targets': n}
            for (split, both), n in sorted(roi_availability.items())
        ],
        'official_test_endpoints': 0,
    }
    atomic_json(root / 'provenance-audit.json', result)
    print(root, result, flush=True)


if __name__ == '__main__':
    for sample in (PILOT_ROOT, EXTERNAL_ROOT):
        audit(sample)
