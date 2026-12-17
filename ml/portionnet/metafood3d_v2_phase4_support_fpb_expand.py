"""Download additional pinned official FPB training food labels and compact sample images."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
from shutil import copyfile
from urllib.error import HTTPError, URLError

from . import metafood3d_v2_phase4_support_fpb_acquire as fpb
from .common import atomic_json, read_json


OUTPUT = fpb.OUTPUT.with_name('metafood3d-v2-phase4-support-fpb-expanded-v1')
CLASS_MAP = {**fpb.CLASSES, 'sandwich': 'Sandwich'}
PORTIONS = ('small', 'average', 'medium', 'large', 'big')
CAP = 5


def normalized(value):
    return re.sub(r'[_-]', '', value.lower())


def picks(records, old):
    buckets = defaultdict(list)
    for source in records:
        filename = Path(source['path']).stem.split('.rf.')[0]
        name = normalized(filename)
        for food in CLASS_MAP:
            prefix = normalized(food)
            if not name.startswith(prefix):
                continue
            remainder = name[len(prefix):]
            portion = next((size for size in PORTIONS if remainder.startswith(size)), 'unknown')
            new_date = re.search(r'202[3-5](0[1-9]|1[0-2])([012][0-9]|3[01])', remainder)
            legacy_date = re.search(r'([0-2][0-9]|3[01])(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)', remainder)
            source_day = new_date.group() if new_date else (legacy_date.group() if legacy_date else 'unspecified')
            if portion == 'unknown' and not remainder.startswith(('rgb', 'depth')):
                continue
            if portion == 'unknown':
                source_day = 'unspecified'
            tag = food, portion, source_day
            buckets[tag].append(source)
            break
    selection = dict(old)
    for tag, items in sorted(buckets.items()):
        anchor = [(x, sha256(x['path'].encode()).hexdigest()) for x in items]
        anchor.sort(key=lambda x: x[1])
        # Only one Roboflow derivative of each original file, before network acquisition.
        unique = {}
        for row, _ in anchor:
            unique.setdefault(Path(row['path']).stem.split('.rf.')[0].casefold(), row)
        for row in list(unique.values())[:CAP]:
            selection.setdefault(row['path'], (tag, row))
    return list(selection.values())


def verified_file(record, directory, folder):
    target = directory / Path(record['path']).name
    original = fpb.OUTPUT / folder / target.name
    if not target.exists() and original.exists():
        copyfile(original, target)
    last = None
    for _ in range(3):
        try:
            return fpb.get_file(record, target)
        except (URLError, TimeoutError) as failure:
            last = failure
            if isinstance(failure, HTTPError) and 400 <= failure.code < 429:
                break
    raise RuntimeError(f'Official FPB file unavailable for {record["path"]}.') from last


def collect(args):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_labels, source_images = OUTPUT / 'source-labels', OUTPUT / 'source-images'
    source_labels.mkdir(exist_ok=True)
    source_images.mkdir(exist_ok=True)
    classes = OUTPUT / 'classes.yaml'
    if not classes.exists():
        copyfile(fpb.OUTPUT / 'classes.yaml', classes)
    labels = read_json(fpb.OUTPUT / 'release-train-labels.json')
    images = read_json(fpb.OUTPUT / 'release-train-images.json')
    old = read_json(fpb.OUTPUT / 'manifest-labels.json')
    if old['revision'] != fpb.COMMIT or old['dataset'] != fpb.REPOSITORY:
        raise ValueError('Expected previous pinned official FPB acquisition.')
    original = {x['label_file']['path']: ((x['food'], x['portion_label'], x['date']), x['label_file'])
                for x in old['label_rows']}
    selected = picks(labels, original)
    if len(selected) > args.max_labels:
        raise ValueError(f'Expansion exceeds bound with {len(selected)} original label files.')
    names = fpb.class_names()

    def parse(entry):
        (class_name, portion, date), record = entry
        content = verified_file(record, source_labels, 'source-labels')
        with_label = [list(map(float, line.split())) for line in content.decode('utf-8').splitlines()]
        valid = [row for row in with_label if names[int(row[0])] == class_name and row[5] > 0.]
        if len(valid) != 1:
            return None
        box = valid[0]
        if not all(0. <= field <= 1. for field in box[1:5]) or min(box[3:5]) <= 0.:
            raise ValueError(f'Invalid normalized food bounding box: {record["path"]}')
        return {'food': class_name, 'target_class': CLASS_MAP[class_name], 'portion_label': portion, 'date': date,
                'grams': box[5], 'box': box[1:5], 'label_file': record, 'label_sha256': sha256(content).hexdigest()}

    print(f'Verifying {len(selected)} pinned training annotations.', flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = [r for r in pool.map(parse, selected) if r is not None]
    images_by_stem = {Path(x['path']).stem: x for x in images}
    grouped = defaultdict(list)
    for row in rows:
        key = row['food'], str(Decimal(str(row['grams'])).normalize())
        resolved = images_by_stem.get(Path(row['label_file']['path']).stem)
        if resolved:
            grouped[key].append((row, resolved))
    if set(grouped) != {(r['food'], str(Decimal(str(r['grams'])).normalize())) for r in rows}:
        raise ValueError('At least one weighed label group lacks a paired public RGB.')
    announced = {k: v for k, v in old.items() if k not in ('label_rows', 'label_counts')}
    announced.update({'requested_train_labels': len(selected), 'valid_boxes': len(rows),
                      'distinct_food_portion_date_weight_keys': len(grouped),
                      'large_grams_ge187_boxes': sum(r['grams'] >= 187. for r in rows),
                      'label_counts': dict(Counter(r['food'] for r in rows))})
    atomic_json(OUTPUT / 'manifest-labels.json', {**announced, 'label_rows': rows})
    samples = [min(candidates, key=lambda pair: (pair[1]['size'], pair[1]['path']))
               for _, candidates in sorted(grouped.items())]
    total_bytes = sum(image['size'] for _, image in samples)
    if total_bytes > args.max_bytes:
        raise ValueError(f'Compact image expansion exceeds bound: {total_bytes} bytes.')
    print(f'Downloading {len(samples)} deduplicated RGB photographs, {total_bytes} bytes.', flush=True)

    def pictured(pair):
        label, image = pair
        content = verified_file(image, source_images, 'source-images')
        return {**label, 'image_file': image, 'image_sha256': sha256(content).hexdigest()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        selected_images = list(pool.map(pictured, samples))
    atomic_json(OUTPUT / 'manifest-images.json', {**announced, 'images_downloaded': len(selected_images),
                                                 'images_bytes': total_bytes, 'rows': selected_images})
    print(f'Expanded official training: {len(rows)} labels, {len(selected_images)} distinct class/gram keys.', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--max-labels', type=int, default=550)
    p.add_argument('--max-bytes', type=int, default=75_000_000)
    collect(p.parse_args())
