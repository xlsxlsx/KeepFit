"""Mine date-disjoint Nutrition5k context-change pairs with unchanged target weights."""

import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw

from .common import atomic_json, fingerprint, read_json, sha256
from .nutrition5k_item_regions import DATASET, OUT as REGIONS, RAW, SOURCE, inventory


OUT = Path('research/portionnet/item-context-pairs-v1')
REGION_MANIFEST = REGIONS / 'manifest.json'
MAX_SECONDS = 90
DELTA_TOLERANCE = Decimal('0.01')
SINGLE = 'single_ingredient'
BUNDLE = 'ingredient_bundle'
CHANGES = {'target_occluded', 'context_only', 'uncertain'}


def timestamp(dish_id):
    return int(dish_id.split('_')[-1])


def source_snapshots(selected):
    all_ids = []
    snapshots = {}
    with SOURCE.open(encoding='utf-8', newline='') as stream:
        for fields in csv.reader(stream):
            dish = fields[0]
            all_ids.append(dish)
            if dish not in selected:
                continue
            ingredients = {}
            for i in range(6, len(fields), 7):
                ingredient_id, name, grams = fields[i:i + 3]
                if ingredient_id in ingredients:
                    raise ValueError(f'Duplicate ingredient in {dish}: {ingredient_id}')
                ingredients[ingredient_id] = (name, Decimal(grams))
            snapshots[dish] = (Decimal(fields[2]), ingredients)
    if set(snapshots) != set(selected) or len(set(all_ids)) != len(all_ids):
        raise ValueError('Cafe1 metadata does not have one row per expected dish')
    return sorted(all_ids, key=timestamp), snapshots


def match_added(before, after):
    before_total, old = before
    after_total, new = after
    added_ids = sorted(new.keys() - old.keys())
    if not added_ids or old.keys() - new.keys() or any(new[key] != old[key] for key in old):
        return None
    if any(new[key][1] <= 0 for key in added_ids):
        return None
    delta = after_total - before_total
    total_added = sum(new[key][1] for key in added_ids)
    if delta <= 0 or abs(total_added - delta) > DELTA_TOLERANCE:
        return None
    added = [{'ingredient_id': key, 'name': new[key][0], 'weight_g': float(new[key][1])} for key in added_ids]
    return added, float(delta), float(total_added)


def candidate_rows():
    pilot = {r['dish_id']: r for r in read_json(DATASET)['rows']}
    official_train = set((RAW / 'depth_train_ids.txt').read_text().split())
    official_test = set((RAW / 'depth_test_ids.txt').read_text().split())
    if not set(pilot) <= official_train or set(pilot) & official_test:
        raise ValueError('Unexpected pilot source split')
    if {r['date_group'] for r in pilot.values() if r['split'] == 'train'} & {
        r['date_group'] for r in pilot.values() if r['split'] == 'val'
    }:
        raise ValueError('Pilot capture dates overlap')
    chronological, source = source_snapshots(pilot)
    reviewed_regions = {
        r['sample_id']: r for r in read_json(REGION_MANIFEST)['rows'] if r['reviewed']
    }
    targets = defaultdict(dict)
    for item in inventory():
        targets[item['dish_id']][item['class_key']] = item
    rows = []
    for before, after in pairwise(chronological):
        if before not in pilot or after not in pilot:
            continue
        a, b = pilot[before], pilot[after]
        elapsed = timestamp(after) - timestamp(before)
        if not 0 < elapsed <= MAX_SECONDS or a['date_group'] != b['date_group']:
            continue
        if a['split'] != b['split']:
            raise ValueError('Candidate pair crosses a development split')
        old_total, old = source[before]
        new_total = source[after][0]
        match = match_added(source[before], source[after])
        if match is None:
            continue
        added, delta, total_added = match
        scope = SINGLE if len(added) == 1 else BUNDLE
        for key in sorted(targets[before].keys() & targets[after].keys()):
            old_item, new_item = targets[before][key], targets[after][key]
            old_ids, new_ids = set(old_item['item_ids']), set(new_item['item_ids'])
            if old_ids != new_ids or old_item['weight_g'] != new_item['weight_g']:
                continue
            row = {
                'pair_id': f'{before}/{after}/{key}',
                'image_pair_id': f'{before}/{after}',
                'before_dish_id': before, 'after_dish_id': after, 'class_key': key,
                'weight_g': old_item['weight_g'], 'item_ids': sorted(old_ids),
                'before_weight_g': old_item['weight_g'], 'after_weight_g': new_item['weight_g'],
                'split': a['split'], 'date_group': a['date_group'], 'elapsed_seconds': elapsed,
                'added_ingredients': added, 'unchanged_source_ingredient_count': len(old),
                'before_plate_weight_g': float(old_total), 'after_plate_weight_g': float(new_total),
                'plate_total_delta_g': float(delta), 'added_ingredient_sum_g': float(total_added),
                'metadata_tier': scope, 'metadata_status': 'adjacent_with_exact_unchanged_existing_ingredients',
            }
            for when, item in [('before', old_item), ('after', new_item)]:
                row[f'{when}_rgb_path'] = item['rgb_path']
                row[f'{when}_rgb_sha256'] = item['rgb_sha256']
                roi = reviewed_regions.get(item['sample_id'], {})
                row[f'{when}_mask_path'] = roi.get('mask_path')
            rows.append(row)
    if len({r['pair_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate target pair')
    return rows


def write_contacts(rows, output=OUT, splits=('train', 'val')):
    folder = output / 'contacts'
    folder.mkdir(parents=True, exist_ok=True)
    for split in splits:
        windows = defaultdict(list)
        for row in rows:
            if row['split'] == split:
                windows[row['image_pair_id']].append(row)
        pairs = list(windows.values())
        for start in range(0, len(pairs), 3):
            current = pairs[start:start + 3]
            canvas = Image.new('RGB', (672, len(current) * 302), '#f1f1f1')
            draw = ImageDraw.Draw(canvas)
            for i, targets in enumerate(current):
                entry = targets[0]
                y = i * 302
                for side, x in [('before', 8), ('after', 344)]:
                    draw.text((x, y + 6), f"{side}  {entry[f'{side}_dish_id']}", fill='#252525')
                    path = entry[f'{side}_rgb_path']
                    if sha256(path) != entry[f'{side}_rgb_sha256']:
                        raise ValueError(f'Checked RGB differs: {path}')
                    with Image.open(path) as photo:
                        canvas.paste(photo.convert('RGB').resize((320, 240), Image.Resampling.LANCZOS), (x, y + 24))
                keys = ', '.join(row['class_key'] for row in targets)
                added = ', '.join(item['name'] for item in entry['added_ingredients'])
                draw.text((8, y + 266), 'Targets: ' + keys, fill='#252525')
                for line_number, line in enumerate(wrap('Added: ' + added, 104)[:2]):
                    draw.text((8, y + 279 + 11 * line_number), line, fill='#252525')
            canvas.save(folder / f'{split}-{1 + start // 3:02d}.jpg', quality=93)


def apply_reviews(rows, files):
    by_id = {row['pair_id']: row for row in rows}
    reviews = {}
    for path in files:
        for review in read_json(path)['rows']:
            key = review['pair_id']
            if key not in by_id or key in reviews:
                raise ValueError(f'Unknown or duplicate review: {key}')
            if review['status'] not in {'confirmed', 'excluded'}:
                raise ValueError(f'Unknown review status: {key}')
            if review['status'] == 'confirmed' and review['change'] not in CHANGES:
                raise ValueError(f'Confirmed pair needs a recognized context change label: {key}')
            reviews[key] = {**review, 'review_source': path.as_posix()}
    return [{
        **row, 'review_status': reviews.get(row['pair_id'], {}).get('status', 'pending'),
        'confirmed': reviews.get(row['pair_id'], {}).get('status') == 'confirmed',
        'change': reviews.get(row['pair_id'], {}).get('change'),
        'review_notes': reviews.get(row['pair_id'], {}).get('notes'),
        'review_source': reviews.get(row['pair_id'], {}).get('review_source'),
    } for row in rows]


def summarize(rows, splits=('train', 'val')):
    summary = {}
    for split in splits:
        summary[split] = {}
        for tier in (SINGLE, BUNDLE):
            scope = [r for r in rows if r['split'] == split and r['metadata_tier'] == tier]
            confirmed = [r for r in scope if r['confirmed']]
            summary[split][tier] = {
                'candidate_image_pairs': len({r['image_pair_id'] for r in scope}),
                'candidate_target_pairs': len(scope),
                'confirmed_image_pairs': len({r['image_pair_id'] for r in confirmed}),
                'confirmed_target_pairs': len(confirmed),
                'review_status_counts': dict(Counter(r['review_status'] for r in scope)),
                'confirmed_change_counts': dict(Counter(r['change'] for r in confirmed)),
                'confirmed_dates': sorted({r['date_group'] for r in confirmed}),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contacts', action='store_true', help='Render before/after candidate sheets without masses.')
    args = parser.parse_args()
    rows = candidate_rows()
    if args.contacts:
        write_contacts(rows)
    files = sorted(OUT.glob('manual-*.json'))
    rows = apply_reviews(rows, files)
    inputs = (DATASET, SOURCE, RAW / 'depth_train_ids.txt', RAW / 'depth_test_ids.txt', REGION_MANIFEST, *files)
    manifest = {
        'format_version': 1, 'dataset': 'Nutrition5k Cafe1 original RGB-D pilot',
        'target': 'unchanged photographed class mass across adjacent source scans of the same date',
        'candidate_rule': {
            'maximum_elapsed_seconds': MAX_SECONDS, 'unchanged_ingredient_mass': 'exact raw Decimal equality',
            'ingredient_sum_delta_tolerance_g': float(DELTA_TOLERANCE),
            'adjacency': 'consecutive Cafe1 metadata timestamp rows, including source images outside the pilot',
            'interpretation': 'metadata adjacency constructs candidates; only visual confirmation establishes admissible pairs',
        },
        'sources_sha256': {path.as_posix(): sha256(path) for path in inputs},
        'summary': summarize(rows),
        'rows': rows,
    }
    manifest['fingerprint'] = fingerprint(manifest)
    atomic_json(OUT / 'manifest.json', manifest)
    print(manifest['summary'], flush=True)


if __name__ == '__main__':
    main()
