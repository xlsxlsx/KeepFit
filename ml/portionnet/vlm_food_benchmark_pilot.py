"""Verify author annotations and pack only unambiguous full-dish supervision."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageOps

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development
from .metafood3d_v2_under30_nutrient import training_mass


REPO = 'https://github.com/Metabolic-Intelligence-Lab/vlm-food-benchmark'
PAPER = 'https://www.mdpi.com/2072-6643/18/21/3582'
COMMIT = 'd715df0c0debe65da805618431e67f6d0fa01c71'
RAW = Path('data/raw/vlm-food-benchmark-v1')
OUTPUT = Path('data/prepared/vlm-food-benchmark-v1')
SOURCES = ('GroundTruth_GTMensa.json', 'labels_flat.csv', 'structured_food_labels.csv', 'image_participants.csv',
           'LICENSE-DATA', 'commit.json', 'images-index.json', 'dataset-directory.json')
ALIASES = {'chicken nuggets': 'Chicken_Nugget', 'omelette': 'Omelet', 'white rice': 'Rice', 'white rice with oil': 'Rice',
           'breaded cod': 'Breaded_Fish', 'watermelon': 'Melons', 'hamburger': 'Burger'}
VISUAL_EXCLUSIONS = {'049.jpg': 'Other food and a drink are visible at the image boundary.',
                     '106.jpg': 'A scale display or its reflection is visible.',
                     '132.jpg': 'The dish is visibly on a weighing platform.',
                     '168.jpg': 'A blue scale display is reflected in the food container.',
                     '169.jpg': 'Weighing platform and instrument controls visible.'}


def names(value):
    return ' '.join(re.split(r'[\s_]+', value.strip().lower()))


def training_class(label, supported):
    name = names(label)
    if name in ALIASES:
        return ALIASES[name]
    if re.match(r'^(baked pasta|pasta|spaghetti) with ', name):
        return 'Pasta_mixed_dishes'
    if re.search(r'\bsoup\b', name):
        return 'Soup'
    return supported.get(name)


def image_leaf(value):
    result = re.search(r'(?:^|-)([0-9]{3}\.jpg)$', value)
    if result is None:
        raise ValueError(f'Unexpected author image identity {value}.')
    return result[1]


def csv_values(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def author_metadata():
    if read_json(RAW / 'commit.json')['sha'] != COMMIT:
        raise ValueError('Public dataset revision changed.')
    annotations = read_json(RAW / 'GroundTruth_GTMensa.json')
    original, result_types, seen = Counter(), Counter(), set()
    for author in annotations:
        image = image_leaf(author['data']['image'])
        if image in seen:
            raise ValueError('Several Label Studio records share an image.')
        seen.add(image)
        for entry in author['annotations']:
            if entry['was_cancelled']:
                continue
            for region in entry['result']:
                result_types[region['type']] += 1
                if region['type'] != 'textarea':
                    continue
                for text in region['value']['text']:
                    for line in text.splitlines():
                        if not line.strip():
                            continue
                        match = re.fullmatch(r'(.+):\s*([0-9]+(?:[.,][0-9]+)?)\s*g?\s*', line.strip(), re.I)
                        if match is None:
                            raise ValueError(f'Invalid measured portion at {image}.')
                        original[image, match[1].strip(), float(match[2].replace(',', '.'))] += 1
    flat, structured = (csv_values(RAW / name) for name in ('labels_flat.csv', 'structured_food_labels.csv'))
    canonical = lambda rows: Counter((image_leaf(row['image']), row['food'], float(row['portion'])) for row in rows)
    if original != canonical(flat) or original != canonical(structured):
        raise ValueError('Author CSV and text annotations disagree about food-to-image correspondence.')
    images = {row['name']: row for row in read_json(RAW / 'images-index.json')}
    participants = {row['resized_filename']: row['participant_id'] for row in csv_values(RAW / 'image_participants.csv')}
    if len(seen) != 200 or sum(original.values()) != 870 or seen != set(images) or seen != set(participants):
        raise ValueError('Image, source groups, or specimen coverage changed from published scope.')
    return flat, images, participants, result_types


def catalog(output):
    flat, images, participants, result_types = author_metadata()
    data = Development.load(PREPARED)
    mass = training_mass(data)
    training = defaultdict(list)
    for i in data.train:
        training[data.labels[data.classes[i]]].append(float(mass[i]))
    supported = {names(label): label for label in training}
    rows, selected = [], []
    counts = Counter(row['image'] for row in flat)
    for row in flat:
        image, label, measured = row['image'], row['food'], float(row['portion'])
        cls = training_class(label, supported)
        if cls not in training:
            continue
        known = training[cls]
        match = {'image_id': image, 'author_food_name': label, 'mass_g': measured, 'metafood_training_class': cls,
                 'author_items_on_image': counts[image], 'participant_id': participants[image],
                 'above_metafood_training_range': measured > max(known), 'training_specimens': len(known),
                 'training_mass_min_g': min(known), 'training_mass_max_g': max(known)}
        rows.append(match)
        if counts[image] == 1:
            public = images[image]
            if public['path'] != f'GT_Mensa_2025/resized_images/{image}' or not re.fullmatch(r'[a-f0-9]{40}', public['sha']):
                raise ValueError('Single-dish image is not matched to an original public author blob.')
            selected.append({**match, 'author_path': public['path'], 'git_blob_sha1': public['sha'], 'bytes': public['size']})
    output.mkdir(parents=True, exist_ok=True)
    result = {'paper': PAPER, 'repository': REPO, 'release_commit': COMMIT, 'license': 'CC BY 4.0',
              'dataset': data.fingerprint, 'original_training_objects_for_mapping': len(data.train),
              'only_authorally_unambiguous_single_label_links': True, 'reserved_test_evaluations': 0,
              'images': len(images), 'weighed_items': len(flat), 'author_annotation_types': result_types,
              'single_label_images': sum(count == 1 for count in counts.values()),
              'class_overlap_all_items_not_spatially_linked': Counter(row['metafood_training_class'] for row in rows),
              'class_overlap_single_items': Counter(row['metafood_training_class'] for row in selected),
              'mass_labels_at_least_187_g': sum(float(row['portion']) >= 187. for row in flat),
              'source_files_sha256': {name: sha256(RAW / name) for name in SOURCES},
              'selected_download_bytes': sum(row['bytes'] for row in selected), 'selected': selected}
    atomic_json(output / 'catalog.json', result)
    for row in selected:
        print(f'{row["image_id"]}: {row["metafood_training_class"]}, {row["mass_g"]:.0f} g, {row["bytes"]} bytes.', flush=True)


def pack(output):
    record = read_json(output / 'catalog.json')
    if record['release_commit'] != COMMIT or any(sha256(RAW / name) != digest for name, digest in record['source_files_sha256'].items()):
        raise ValueError('Unambiguous image correspondences no longer match the pinned author export.')
    source = RAW / 'selected-rgb'
    prepared = []
    verified = []
    rejected = []
    for item in record['selected']:
        name = item['image_id']
        payload = (source / image_leaf(name)).read_bytes()
        blob = hashlib.sha1(f'blob {len(payload)}\0'.encode() + payload).hexdigest()
        if len(payload) != item['bytes'] or blob != item['git_blob_sha1'] or item['author_items_on_image'] != 1:
            raise ValueError(f'Unverified source JPG or multiple annotations at {name}.')
        if name in VISUAL_EXCLUSIONS:
            rejected.append({**item, 'visual_reason': VISUAL_EXCLUSIONS[name],
                             'jpeg_sha256': hashlib.sha256(payload).hexdigest()})
            continue
        with Image.open(BytesIO(payload)) as image:
            if image.format != 'JPEG' or max(image.size) > 748:
                raise ValueError(f'Unexpected original photo encoding or size at {name}.')
            raw_size = image.size
            canvas = ImageOps.pad(image.convert('RGB'), (224, 224), Image.Resampling.BILINEAR, color=(0, 0, 0))
            pixels = np.asarray(canvas)
            prepared.append(pixels)
        verified.append({**item, 'jpegs_sha256': hashlib.sha256(payload).hexdigest(), 'original_wh': list(raw_size),
                         'padded_rgb_sha256': hashlib.sha256(pixels.tobytes()).hexdigest()})
    archive = output / 'images.npz'
    np.savez(archive, rgb=np.stack(prepared)[:, None], mass_g=np.array([row['mass_g'] for row in verified], np.float32),
             classes=np.array([row['metafood_training_class'] for row in verified]),
             ids=np.array([row['image_id'] for row in verified]), participants=np.array([row['participant_id'] for row in verified]))
    atomic_json(output / 'manifest.json', {'seed': 7, 'dataset': record['dataset'], 'source': REPO, 'paper': PAPER,
                'license': record['license'], 'release_commit': COMMIT, 'catalog_sha256': sha256(output / 'catalog.json'),
                'source_sha256': sha256(Path(__file__)), 'archive_sha256': sha256(archive),
                'original_training_split_unchanged': True, 'no_dev_labels_for_screening': True,
                'test_evaluations': 0, 'single_food_record_per_image': 1, 'inference_images_per_row': 1,
                'labels': 'Author kitchen-scale mass only. No item boxes or masks, no calculated volume or nutrition labels.',
                'pixels': 'Original full single-annotation image, padded to 224x224 with aspect retained.',
                'reviewed_for_visible_scales_and_unlabelled_food': len(verified) + len(rejected),
                'specimens': verified, 'visually_excluded': rejected})
    print(f'Prepared {len(verified)} full author single-dish images with independently weighed labels.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('catalog', 'pack'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    (catalog if args.action == 'catalog' else pack)(args.output)
