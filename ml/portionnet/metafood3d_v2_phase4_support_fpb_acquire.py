"""Acquire a small specimen-grouped training pilot from the official FPB release."""

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

from .common import atomic_json, read_json


OUTPUT = Path('research/portionnet/metafood3d-v2-phase4-support-fpb-v1')
BASE = 'https://huggingface.co'
REPOSITORY = 'issai/Food_Portion_Benchmark'
COMMIT = '53fcacf4b9dbe24c1c6ffa5a2cdb9d8c502e482f'
PREFIX = 'FPB_Dataset/RGB/train'
CLASSES = {'almond': 'Almond(bowl)', 'broccoli': 'Broccoli', 'burger': 'Burger',
           'cottage_cheese': 'Cottage cheese', 'croissant': 'Croissant', 'egg': 'Egg',
           'french_fries': 'French_Fry', 'mashed_potato': 'Mashed_Potato', 'pizza': 'Pizza',
           'rice': 'Rice', 'quesadilla': 'Quesadilla', 'nuggets': 'Chicken_Nugget', 'salmon': 'Salmon_Grill'}
SAMPLING_KEYS = ('small', 'medium', 'large', 'big')
THROTTLE = 10


def public(url):
    if urlsplit(url).hostname != 'huggingface.co':
        raise ValueError('Expected official Hugging Face public URL.')
    with urlopen(url, timeout=25) as response:
        return response.read(), response.headers.get('Link')


def catalogue(folder, output):
    if output.is_file():
        return read_json(output)
    url = f'{BASE}/api/datasets/{REPOSITORY}/tree/{COMMIT}/{PREFIX}/{folder}?limit=1000'
    rows = []
    while url:
        content, link = public(url)
        page = json.loads(content)
        if not all(x['type'] == 'file' and x['path'].startswith(f'{PREFIX}/{folder}/') for x in page):
            raise ValueError('Unexpected official file listing.')
        rows.extend(page)
        url = (match.group(1) if link and (match := re.search(r'<([^>]+)>; rel="next"', link)) else None)
    if len({x['path'] for x in rows}) != len(rows):
        raise ValueError('Repeated official file catalogue entries.')
    atomic_json(output, rows)
    return rows


def class_names():
    file = OUTPUT / 'classes.yaml'
    if not file.exists():
        raise FileNotFoundError('Pinned author classes.yaml is required.')
    values = next(line.split(':', 1)[1].strip() for line in file.read_text(encoding='utf-8').splitlines()
                  if line.startswith('names:'))
    names = ast.literal_eval(values)
    if len(names) != 138 or len(set(names)) != 138:
        raise ValueError('Unexpected author class name order.')
    return names


def labels_from_names(rows, names):
    groups = defaultdict(list)
    for row in rows:
        name = Path(row['path']).name.lower()
        name = re.sub(r'[_-]', '', name)
        for c in names:
            prefix = c.replace('_', '')
            if not name.startswith(prefix):
                continue
            size = next((size for size in SAMPLING_KEYS if name[len(prefix):].startswith(size)), None)
            if size:
                dated = re.search(r'20\d{6}', name)
                date = dated.group() if dated else 'unspecified'
                groups[c, size, date].append(row)
    # Three angles per available class/portion/day to cross-check the shared gram label.
    result = []
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda item: sha1(item['path'].encode()).hexdigest())
        result.extend((key, row) for row in rows[:3])
    return result


def get_file(row, local):
    if local.exists():
        result = local.read_bytes()
    else:
        result, _ = public(f"{BASE}/datasets/{REPOSITORY}/resolve/{COMMIT}/{quote(row['path'], safe='/')}")
    if len(result) != row['size']:
        raise ValueError(f"Official file size changed: {row['path']}")
    if 'lfs' in row:
        hash_ok = sha256(result).hexdigest() == row['lfs']['oid']
    else:
        hash_ok = sha1(f'blob {len(result)}\0'.encode() + result).hexdigest() == row['oid']
    if not hash_ok:
        raise ValueError(f"Official file hash changed: {row['path']}")
    if not local.exists():
        local.write_bytes(result)
    return result


def main(args):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = OUTPUT / 'source-labels'
    raw.mkdir(exist_ok=True)
    names = class_names()
    rows = catalogue('labels', OUTPUT / 'release-train-labels.json')
    selected = labels_from_names(rows, CLASSES)

    def entry(value):
        (name, size, date), row = value
        local = raw / Path(row['path']).name
        lines = get_file(row, local).decode().splitlines()
        food = []
        for line in lines:
            fields = [float(x) for x in line.split()]
            if len(fields) < 6 or fields[0] != int(fields[0]):
                raise ValueError(f'Invalid training annotation {local.name}')
            cls = names[int(fields[0])]
            if cls == name and fields[5] > 0.:
                food.append((fields[1:5], fields[5]))
        # More than one same-class ingredient makes the filename-to-specimen identity ambiguous.
        if len(food) == 1:
            region, grams = food[0]
            return {'food': name, 'target_class': CLASSES[name], 'portion_label': size, 'date': date, 'grams': grams,
                    'box': region, 'label_file': row, 'label_sha256': sha256(local.read_bytes()).hexdigest()}
        return None

    with ThreadPoolExecutor(max_workers=THROTTLE) as pool:
        valid = [row for row in pool.map(entry, selected) if row]
    counts = Counter((row['food'], row['portion_label'], row['date'], row['grams']) for row in valid)
    manifest = {'author': 'ISSAI at Nazarbayev University', 'license': 'CC BY-NC 4.0',
                'dataset': REPOSITORY, 'revision': COMMIT, 'selection_scope': 'official training split only',
                'release_train_label_count': len(rows), 'requested_train_labels': len(selected), 'valid_boxes': len(valid),
                'distinct_food_portion_date_weight_keys': len(counts), 'large_grams_ge187_boxes': sum(row['grams'] >= 187. for row in valid),
                'label_rows': valid, 'label_counts': dict(Counter(row['food'] for row in valid)), 'images_downloaded': 0}
    atomic_json(OUTPUT / 'manifest-labels.json', manifest)
    if not args.images:
        print({k: v for k, v in manifest.items() if k != 'label_rows'}, flush=True)
        return

    all_images = catalogue('images', OUTPUT / 'release-train-images.json')
    image_index = {Path(row['path']).stem: row for row in all_images}
    groups = defaultdict(list)
    for row in valid:
        if (stem := Path(row['label_file']['path']).stem) in image_index:
            groups[row['food'], row['portion_label'], row['date'], row['grams']].append((row, image_index[stem]))
    pilot = [sorted(values, key=lambda x: x[1]['size'])[0] for values in groups.values()]
    pilot.sort(key=lambda pair: (pair[0]['grams'] < 187., pair[0]['food'], pair[0]['grams'], pair[1]['path']))
    pilot = pilot[:args.count]
    if sum(img['size'] for _, img in pilot) > args.max_bytes:
        raise ValueError('Pilot exceeds permitted byte limit.')
    folder = OUTPUT / 'source-images'
    folder.mkdir(exist_ok=True)

    def image_sample(pair):
        label, image = pair
        path = folder / Path(image['path']).name
        content = get_file(image, path)
        return {**label, 'image_file': image, 'image_sha256': sha256(content).hexdigest()}

    with ThreadPoolExecutor(max_workers=THROTTLE) as pool:
        visual = list(pool.map(image_sample, pilot))
    summary = {k: v for k, v in manifest.items() if k != 'label_rows'}
    summary.update({'images_downloaded': len(visual), 'images_bytes': sum(row['size'] for _, row in pilot), 'rows': visual})
    atomic_json(OUTPUT / 'manifest-images.json', summary)
    print({k: v for k, v in summary.items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', action='store_true')
    parser.add_argument('--count', type=int, default=54)
    parser.add_argument('--max-bytes', type=int, default=48_000_000)
    main(parser.parse_args())
