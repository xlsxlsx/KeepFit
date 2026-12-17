"""Describe independent ECUSTFD objects and single RGB views with physical labels."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path, PurePosixPath
import re
import sys
from xml.etree import ElementTree as ET
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED


AUDIT = Path('research/portionnet/independent-volume-sources-20261122')
ARCHIVE = Path('data/raw/ecustfd-resized-author-v1/ecustfd-resized.zip')
SUBSET = ARCHIVE.with_name('official-raw-matched-subset.zip')
OUTPUT = Path('data/prepared/ecustfd-resized-author-v1')
XLRD_WHEEL = Path('.cache/independent-volume-sources/xlrd-2.0.2-py2.py3-none-any.whl')
REPOSITORY = 'https://github.com/Liang-yc/ECUSTFD-resized-'
PAPER = 'https://arxiv.org/html/1705.07632#S2.SS1'
NAME = re.compile(r'(?P<specimen>[a-z_]+\d+)(?P<view>[ST])\((?P<pair>\d+)\)', re.IGNORECASE)
VOLUME_HEADER = 'volume(mm^3)'
SEED = 7
COINS = ('coin', 'rmb', 'one_yuan', '1yuan')
# Table 1 gives class-level energy density estimates, not specimen calorimetry.
ENERGY_PER_GRAM = {'apple': .52, 'banana': .89, 'bread': 3.15, 'bun': 2.23, 'doughnut': 4.34,
                   'egg': 1.43, 'grape': .69, 'lemon': .29, 'litchi': .66, 'mango': .60,
                   'orange': .63, 'peach': .57, 'pear': .39, 'plum': .46, 'qiwi': .61, 'tomato': .27}


def git_hash(payload):
    return hashlib.sha1(f'blob {len(payload)}\0'.encode('ascii') + payload).hexdigest()


def verified_read(archive, root, members, path):
    expected = members[path]
    payload = archive.read(root + path)
    if len(payload) != expected['size'] or git_hash(payload) != expected['sha']:
        raise ValueError(f'Git blob does not match the author release: {path}')
    return payload


def labels(workbook):
    try:
        import xlrd
    except ModuleNotFoundError:
        if not XLRD_WHEEL.is_file():
            raise
        sys.path.insert(0, str(XLRD_WHEEL))
        import xlrd

    records = defaultdict(list)
    for sheet in xlrd.open_workbook(file_contents=workbook).sheets():
        if sheet.row_values(0) != ['id', 'type', VOLUME_HEADER, 'weight(g)']:
            raise ValueError(f'Unexpected label schema in {sheet.name}.')
        for j in range(1, sheet.nrows):
            specimen, food, volume, mass = sheet.row_values(j)
            if not isinstance(specimen, str) or not isinstance(food, str) or min(volume, mass) <= 0:
                raise ValueError(f'Nonpositive or malformed label in {sheet.name}, row {j + 1}.')
            records[specimen].append({'food_class': food, 'raw_volume_number': float(volume),
                                      'volume_ml': float(volume), 'mass_g': float(mass),
                                      'sheet': sheet.name, 'row_1_based': j + 1})
    return records


def boxes(payload):
    root = ET.fromstring(payload)
    size = root.find('size')
    width, height = (int(size.findtext(k)) for k in ('width', 'height'))
    out = []
    for obj in root.findall('object'):
        slot = obj.find('bndbox')
        xmin, ymin, xmax, ymax = (int(slot.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        x0, y0 = max(0, xmin - 1), max(0, ymin - 1)
        x1, y1 = min(width, xmax), min(height, ymax)
        name = obj.findtext('name').strip().casefold()
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f'Invalid rectangle for {name} in the author XML.')
        out.append({'name': name, 'bbox_voc': [xmin, ymin, xmax, ymax], 'bbox_xyxy': [x0, y0, x1, y1]})
    return width, height, out


def csv_rows(path, rows):
    if not rows:
        raise ValueError(f'Empty manifest: {path.name}')
    with path.open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def author_release(audit):
    commit = read_json(audit / 'ecustfd-commit.json')
    tree = read_json(audit / 'ecustfd-tree-full.json')
    if tree['truncated'] or tree['sha'] != commit['sha']:
        raise ValueError('Expected the complete official ECUSTFD tree for the pinned commit.')
    return commit['sha'], {row['path']: row for row in tree['tree'] if row['type'] == 'blob'}


def download_subset(args):
    commit, members = author_release(args.audit)
    dataset = read_json(args.metafood / 'dataset.json')
    names = {n.casefold() for n in dataset['labels']}
    workbook = (args.audit / 'ecustfd-density.xls').read_bytes()
    if git_hash(workbook) != members['density.xls']['sha']:
        raise ValueError('Official XLS differs from the pinned Git blob.')
    records = labels(workbook)
    grouped = defaultdict(list)
    for path in sorted(p for p in members if p.startswith('JPEGImages/')):
        match = NAME.fullmatch(PurePosixPath(path).stem)
        if not match:
            raise ValueError(f'Unhandled view name: {path}')
        specimen = match['specimen'].casefold()
        if len(records[specimen]) == 1:
            food = records[specimen][0]['food_class']
            if ('kiwi' if food == 'qiwi' else food) in names:
                grouped[specimen].append(path)
    rng = np.random.default_rng(SEED)
    batches = [rng.permutation(paths).tolist() for _, paths in sorted(grouped.items())]

    def get(path):
        url = f'https://raw.githubusercontent.com/Liang-yc/ECUSTFD-resized-/{commit}/{quote(path)}'
        expected = members[path]
        with urlopen(url, timeout=16) as response:
            payload = response.read(expected['size'] + 1)
        if len(payload) != expected['size'] or git_hash(payload) != expected['sha']:
            raise ValueError(f'Size or Git blob hash differs: {path}')
        return payload

    def get_pair(paths):
        for path in paths[:4]:
            xml = f'Annotations/{PurePosixPath(path).stem}.xml'
            payload = get(xml)
            _, _, ann = boxes(payload)
            if len(ann) == 2 and sum(x['name'] in COINS for x in ann) == 1:
                return (xml, payload), (path, get(path))
        raise ValueError(f'No usable singleton and coin rectangle in the selected views: {paths[0]}')

    destination = args.archive if args.archive != ARCHIVE else SUBSET
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp.zip')
    prefix = f'ECUSTFD-resized--{commit}/'
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
        archive.writestr(prefix + 'density.xls', workbook)
        with ThreadPoolExecutor(max_workers=12) as pool:
            for count, pair in enumerate(pool.map(get_pair, batches), 1):
                for name, content in pair:
                    archive.writestr(prefix + name, content)
                if count % 12 == 0:
                    print(f'Retrieved {count}/{len(batches)} independent RGB specimens.', flush=True)
    temporary.replace(destination)
    print(f'Verified matched image subset saved to {destination}', flush=True)


def run(args):
    commit, members = author_release(args.audit)
    dataset = read_json(args.metafood / 'dataset.json')
    meta_names = {n.casefold(): n for n in dataset['labels']}
    category_counts = Counter((row['class_name'], row['split']) for row in dataset['objects'])
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    views, specimen_views = [], defaultdict(list)
    archive_sha = sha256(args.archive)
    with ZipFile(args.archive) as archive:
        roots = {PurePosixPath(info.filename).parts[0] for info in archive.infolist() if not info.is_dir()}
        if len(roots) != 1 or not next(iter(roots)).endswith(commit):
            raise ValueError('Unexpected archive root or pinned author commit.')
        prefix = next(iter(roots)) + '/'
        archive_sizes = {info.filename[len(prefix):]: info.file_size for info in archive.infolist() if not info.is_dir()}
        partial = args.matched_subset
        images = sorted(path for path in archive_sizes if path.startswith('JPEGImages/'))
        if not partial and archive_sizes != {k: v['size'] for k, v in members.items()}:
            raise ValueError('Archive members do not match the official file manifest.')
        if partial and ('density.xls' not in archive_sizes or any(k not in members or members[k]['size'] != v
                                                                 for k, v in archive_sizes.items())):
            raise ValueError('Subset includes archive members outside the official file manifest.')
        workbook = verified_read(archive, prefix, members, 'density.xls')
        if workbook != (args.audit / 'ecustfd-density.xls').read_bytes():
            raise ValueError('Two official downloads of density.xls disagree.')
        records = labels(workbook)
        for image in images:
            filename = PurePosixPath(image)
            match = NAME.fullmatch(filename.stem)
            if match is None:
                raise ValueError(f'Unknown physical specimen or view naming: {image}')
            specimen = match['specimen'].casefold()
            if specimen not in records:
                raise ValueError(f'RGB image has no corresponding labeled specimen: {image}')
            xml = f'Annotations/{filename.stem}.xml'
            width, height, annotations = boxes(verified_read(archive, prefix, members, xml))
            verified_read(archive, prefix, members, image)
            label = records[specimen]
            single = len(label) == 1 and not specimen.startswith('mix')
            coin_boxes = [a['bbox_xyxy'] for a in annotations if a['name'] in COINS]
            food_boxes = [a['bbox_xyxy'] for a in annotations if single and a['name'] == label[0]['food_class']]
            valid = single and len(annotations) == 2 and len(coin_boxes) == 1 and len(food_boxes) == 1
            row = {'specimen_id': specimen, 'view': {'T': 'top', 'S': 'side'}[match['view'].upper()],
                   'pair_index': int(match['pair']), 'image_member': prefix + image, 'image_size': [width, height],
                   'annotation_member': prefix + xml, 'image_blob_sha1': members[image]['sha'],
                   'annotation_blob_sha1': members[xml]['sha'], 'annotations': annotations,
                   'single_food': single, 'eligible_coin_and_food_bbox': valid,
                   'coin_bbox_xyxy': coin_boxes[0] if len(coin_boxes) == 1 else None,
                   'food_bbox_xyxy': food_boxes[0] if len(food_boxes) == 1 else None}
            views.append(row)
            specimen_views[specimen].append(row)

        if not partial and set(specimen_views) != set(records):
            raise ValueError('A workbook specimen has no RGB views.')
        rng = np.random.default_rng(SEED)
        individuals, selected = [], []
        for specimen, items in sorted(records.items()):
            if len(items) != 1 or specimen.startswith('mix'):
                continue
            item = items[0]
            food = item['food_class']
            mapped = meta_names.get('kiwi' if food == 'qiwi' else food, '')
            density = ENERGY_PER_GRAM.get(food)
            unit = item['mass_g'] / item['volume_ml']
            if not .05 < unit < 2.5:
                raise ValueError(f'Unusual density for {specimen} under the mL interpretation: {unit:.3f}')
            photos = specimen_views[specimen]
            good = [photo for photo in photos if photo['eligible_coin_and_food_bbox']]
            summary = {'specimen_id': specimen, **item, 'food_density_g_per_ml': unit,
                       'energy_kcal_class_proxy': item['mass_g'] * density if density else '',
                       'energy_density_kcal_per_g_class_proxy': density or '', 'metafood_category_candidate': mapped,
                       'views': len(photos), 'views_with_valid_coin_and_food_bbox': len(good),
                       'top_views': sum(p['view'] == 'top' for p in photos),
                       'side_views': sum(p['view'] == 'side' for p in photos)}
            individuals.append(summary)
            if mapped and good:
                photo = good[int(rng.integers(len(good)))]
                relative = Path('selected-rgb') / PurePosixPath(photo['image_member']).name
                local = output / relative
                local.parent.mkdir(parents=True, exist_ok=True)
                image = photo['image_member'][len(prefix):]
                local.write_bytes(verified_read(archive, prefix, members, image))
                selected.append({**summary, 'image_path': relative.as_posix(), 'view': photo['view'],
                                 'pair_index': photo['pair_index'], 'image_blob_sha1': photo['image_blob_sha1'],
                                 'image_width': photo['image_size'][0], 'image_height': photo['image_size'][1],
                                 **{f'{name}_{d}': value for name in ('food', 'coin') for d, value in
                                    zip(('x0', 'y0', 'x1', 'y1'), photo[f'{name}_bbox_xyxy'], strict=True)}})
    scene_pairs = Counter((p['specimen_id'], p['pair_index']) for p in views)
    package = {'seed': SEED, 'author_commit': commit, 'author_repository': REPOSITORY,
               'archive_partial_matched_categories_only': partial,
               'paper': PAPER, 'metafood_dataset': dataset['fingerprint'], 'data_usage_in_author_paper': 'free public dataset',
               'standard_data_license_in_repository': None, 'archive_sha256': archive_sha,
               'workbook_sha256': hashlib.sha256(workbook).hexdigest(), 'source_sha256': sha256(Path(__file__)),
               'official_tree_sha256': sha256(args.audit / 'ecustfd-tree-full.json'),
               'workbook_header': VOLUME_HEADER, 'interpreted_volume_unit': 'mL',
               'volume_unit_evidence': ('Paper lists densities in g/cm3. apple001 is 244.5g divided by 310 raw, '
                                        'consistent with class density 0.78 g/cm3 when raw is cm3. '
                                        'The literal mm3 interpretation implies 789 g/cm3.'),
               'mass_units': 'g', 'coin_diameter_mm': 25.0,
               'view_name_semantics': 'S=side, T=top, parentheses suffix pairs two views within the same specimen',
               'bbox_xyxy': 'zero-based half-open, converted from original VOC integer coordinates',
               'energy_missing_proxy_food_classes': sorted({p['food_class'] for p in individuals} - ENERGY_PER_GRAM.keys()),
               'kcal_source': 'Class proxy from published Table 1, not measured specimen energy',
               'individual_specimens': len(individuals), 'mixed_scene_ids_excluded': len(records) - len(individuals),
               'image_count': len(views), 'single_food_images': sum(p['single_food'] for p in views),
               'image_bbox_classes': dict(Counter(a['name'] for p in views for a in p['annotations'])),
               'single_food_coin_eligible_images': sum(p['eligible_coin_and_food_bbox'] for p in views),
               'paired_view_indices': sum(k == 2 for k in scene_pairs.values()),
               'unpaired_view_indices': sum(k == 1 for k in scene_pairs.values()),
               'overlap_type': 'category names only, separate author cohort and capture workflow',
               'mapping': {p['food_class']: {'metafood_category_candidate': p['metafood_category_candidate'],
                                             'metafood_counts': {s: category_counts[(p['metafood_category_candidate'], s)]
                                                                 for s in ('train', 'val', 'test')}}
                           for p in individuals if p['metafood_category_candidate']},
               'selected_specimens': len(selected), 'selected_rgb_input_per_row': 1,
               'selected_categories': dict(Counter(p['food_class'] for p in selected)),
               'historical_metafood_test_images_or_labels_read': 0}
    csv_rows(output / 'specimens.csv', individuals)
    csv_rows(output / 'selected-single-view.csv', selected)
    atomic_json(output / 'views.json', views)
    atomic_json(output / 'mixed-scenes.json', {name: value for name, value in records.items() if name.startswith('mix')})
    package['manifest_sha256'] = {name: sha256(output / name) for name in
                                  ('specimens.csv', 'selected-single-view.csv', 'views.json', 'mixed-scenes.json')}
    atomic_json(output / 'provenance.json', package)
    print(f'{len(individuals)} physical specimens, {len(views)} verified RGBs and XMLs, '
          f'{len(selected)} unpaired selected RGB images from separate specimens.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, default=AUDIT)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--metafood', type=Path, default=PREPARED)
    parser.add_argument('--download-matched-subset', action='store_true')
    parser.add_argument('--matched-subset', action='store_true')
    args = parser.parse_args()
    if args.download_matched_subset:
        download_subset(args)
    else:
        if args.matched_subset and args.archive == ARCHIVE:
            args.archive = SUBSET
        run(args)
