"""Join public measured ingredient labels to conservative, masked NutritionVerse-Real images."""

import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile, is_zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .common import atomic_json, read_json, sha256
from .metafood3d_v2_data import PREPARED
from .metafood3d_v2_under30 import Development


RAW = Path('data/raw/nutritionverse-real-v2')
OUTPUT = Path('data/prepared/nutritionverse-real-probe-v2')
NAMES = {'red-apple': 'Apple', 'red-yellow-apple': 'Apple', 'chicken-breast': 'Chicken_breast',
         'chicken-wing': 'Chicken_wings', 'chicken-sandwich': 'Sandwich', 'cucumber-piece': 'Cucumber',
         'french-fry': 'French_Fry', 'hamburger': 'Burger', 'lasagna': 'Lasagna', 'lobster': 'Lobster',
         'meatloaf': 'Meatloaf', 'near-whole-chicken': 'Whole_Chicken', 'crispy-pork-rib': 'Pork_Rib',
         'stack-of-tofu-4pc': 'Tofu', 'steak': 'Steak', 'captain-crunch-granola-bar': 'Cereal bars',
         'chocolate-granola-bar': 'Cereal bars', 'nature-valley-granola-bar': 'Cereal bars'}


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def original_annotation():
    release = RAW / 'annotations.coco.json'
    with ZipFile(release) as pack:
        if pack.namelist() != ['_annotations.coco.json'] or pack.infolist()[0].file_size != 3095055:
            raise ValueError('Unexpected COCO file in the individually published annotation ZIP.')
        return json.loads(pack.read('_annotations.coco.json'))


def silhouette(polygons, original_size, target_size):
    factor = np.asarray(target_size) / original_size
    mask = Image.new('L', target_size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        vertices = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        if len(vertices) < 3 or not np.isfinite(vertices).all() or (vertices < 0.).any() or (vertices > np.asarray(original_size)).any():
            raise ValueError('Invalid COCO polygon boundary.')
        draw.polygon([tuple(point) for point in vertices * factor], fill=255)
    return mask


def register(data):
    files = {PurePosixPath(row['name']).name: row for row in read_json(RAW / 'files.json') if row['name'].endswith('.jpg')}
    author_train = {row['file_name'] for row in csv_rows(RAW / 'author-splits.csv') if row['category'] == 'Train'}
    meals = {int(row['dish_id']): row for row in csv_rows(RAW / 'nutritionverse_dish_metadata3.csv')}
    annotation = original_annotation()
    names = {row['id']: row['name'] for row in annotation['categories']}
    images = {row['id']: row for row in annotation['images'] if row['file_name'] in files and row['file_name'] in author_train}
    by_image = {key: [] for key in images}
    for item in annotation['annotations']:
        if item['image_id'] in by_image and isinstance(item['segmentation'], list) and item['segmentation'] and not item['iscrowd']:
            by_image[item['image_id']].append(item)
    observed = {data.labels[i] for i in np.unique(data.classes[data.train])}
    if len(files) != 889 or len(meals) != 251 or not set(NAMES.values()) <= observed:
        raise ValueError('Expected the verified released RGBs, author metadata and exact MetaFood training taxonomy.')
    seen, qualified = {}, {}
    rng = np.random.default_rng(7)
    for image_id, img in sorted(images.items()):
        stem = re.match(r'^dish_(\d+)_', img['file_name'])
        if not stem or int(stem.group(1)) not in meals:
            continue
        dish = int(stem.group(1))
        metadata = meals[dish]
        groups = {}
        for item in by_image[image_id]:
            groups.setdefault(names[item['category_id']], []).extend(item['segmentation'])
        size = (img['width'], img['height'])
        scaled = (256, round(256 * size[1] / size[0]))
        aligned = {}
        for name, polygons in groups.items():
            try:
                aligned[name] = np.asarray(silhouette(polygons, size, scaled)) > 0
            except ValueError:
                break
        if len(aligned) != len(groups):
            continue
        for name in sorted(set(groups) & NAMES.keys()):
            candidates = [i for i in range(1, 8) if (metadata[f'food_item_type_{i}'] or '').strip() == name]
            if len(candidates) != 1:
                continue
            idx = candidates[0]
            try:
                mass = float(metadata[f'food_weight_g_{idx}'])
                energy = float(metadata[f'calories(kCal)_{idx}'])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(mass + energy) or mass <= 0. or not 0. < energy / mass <= 9.5:
                continue
            signature = (name, round(mass, 5), round(energy, 5))
            seen.setdefault(signature, set()).add(dish)
            own = aligned[name]
            others = np.logical_or.reduce([mask for key, mask in aligned.items() if key != name]) if len(aligned) > 1 else np.zeros_like(own)
            visible = own.sum()
            if (visible < .005 * own.size or own[:4].any() or own[-4:].any() or own[:, :4].any() or own[:, -4:].any()
                    or (own & others).sum() > .055 * visible):
                continue
            item = {'dish_id': dish, 'source_category': name, 'class_name': NAMES[name], 'weight_g': mass, 'energy_kcal': energy,
                    'image_id': image_id, 'size': list(size), 'filename': img['file_name'], 'polygons': groups[name],
                    'release_member': files[img['file_name']]['name'], 'release_bytes': int(files[img['file_name']]['totalBytes']),
                    'approx_mask_pixels': int(visible), 'approx_other_mask_overlap_fraction': float((own & others).sum() / visible)}
            quality = (visible / own.size, rng.uniform())
            if signature not in qualified or quality > qualified[signature][0]:
                qualified[signature] = (quality, item)
    samples = []
    for index, signature in enumerate(sorted(qualified)):
        row = qualified[signature][1]
        samples.append({**row, 'file': f'{index:02}.jpg', 'repeated_label_dish_count': len(seen[signature])})
    if len(samples) < 8:
        raise ValueError('Too few trustworthy item-label and image correspondences.')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (RAW / 'images').mkdir(exist_ok=True)
    source_paths = ('files.json', 'author-splits.csv', 'nutritionverse_dish_metadata3.csv', 'annotations.coco.json')
    atomic_json(OUTPUT / 'preflight.json', {'dataset': data.fingerprint, 'seed': 7, 'source_sha256': sha256(__file__),
                 'authors': 'Chi-en Amy Tai et al.', 'dataset_version': 2, 'license': 'CC BY-NC-SA 4.0',
                 'dataset_url': 'https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real',
                 'publication': 'https://arxiv.org/html/2401.08598v1#S2',
                 'deterministic_image_selection': 'Kaggle release and author Train subset; one view per unique ingredient-name and label signature',
                 'inputs_sha256': {name: sha256(RAW / name) for name in source_paths},
                 'author_metadata_dishes': len(meals), 'available_released_images': len(files), 'coco_image_rows': len(annotation['images']),
                 'images_in_author_train_and_release': len(images), 'test_evaluations': 0, 'samples': samples})
    print(f'Planned {len(samples)} deduplicated, weighed ingredient-label signatures.', flush=True)


def decode_row(row):
    path = RAW / 'images' / row['file']
    if is_zipfile(path):
        with ZipFile(path) as pack:
            members = pack.infolist()
            if len(members) != 1 or PurePosixPath(members[0].filename).name != row['filename'] or members[0].file_size != row['release_bytes']:
                raise ValueError('A downloaded image wrapper differs from the release inventory.')
            source = Image.open(io.BytesIO(pack.read(members[0])))
    else:
        if path.stat().st_size != row['release_bytes']:
            raise ValueError('A downloaded JPEG differs from its published size.')
        source = Image.open(path)
    with source:
        rgb = ImageOps.exif_transpose(source).convert('RGB')
        if rgb.size != tuple(row['size']):
            raise ValueError('A release RGB disagrees with its annotated coordinate system.')
        own_mask = silhouette(row['polygons'], rgb.size, rgb.size)
        masked = Image.new('RGB', rgb.size)
        masked.paste(rgb, (0, 0), own_mask)
        cropped = masked.crop(own_mask.getbbox())
        image = ImageOps.pad(cropped, (224, 224), method=Image.Resampling.BILINEAR)
        return np.asarray(image), sha256(path)


def prepare(data, exclusions):
    preflight = OUTPUT / 'preflight.json'
    plan = read_json(preflight)
    if plan['dataset'] != data.fingerprint or plan['source_sha256'] != sha256(__file__) or any(
            digest != sha256(RAW / name) for name, digest in plan['inputs_sha256'].items()):
        raise ValueError('The prospectively selected data no longer match the source metadata.')
    out, samples, excluded = [], [], []
    for row in plan['samples']:
        if row['file'] in exclusions:
            excluded.append(row)
            continue
        image, digest = decode_row(row)
        out.append(image)
        samples.append({**row, 'photo_sha256': digest})
    if set(exclusions) != {row['file'] for row in excluded} or len(samples) < 8:
        raise ValueError('Unknown image review exclusions or too few usable ingredients remain.')
    cache = OUTPUT / 'images.npz'
    np.savez_compressed(cache, rgb=np.stack(out), ids=[row['file'] for row in samples], classes=[row['class_name'] for row in samples],
                        weight_g=[row['weight_g'] for row in samples], energy_kcal=[row['energy_kcal'] for row in samples])
    canvas = Image.new('RGB', (640, 148 * ((len(samples) + 4) // 5)), '#eaeffa')
    pen = ImageDraw.Draw(canvas)
    for i, (sample, image) in enumerate(zip(samples, out, strict=True)):
        x, y = i % 5 * 128, i // 5 * 148
        canvas.paste(Image.fromarray(image).resize((112, 112)), (x + 8, y + 4))
        pen.text((x + 8, y + 118), sample['file'] + ' ' + sample['class_name'][:13], fill='black')
        pen.text((x + 8, y + 131), f'{sample["weight_g"]:g} g', fill='black')
    canvas.save(OUTPUT / 'contact.jpg')
    atomic_json(OUTPUT / 'manifest.json', {'dataset': data.fingerprint, 'seed': 7, 'images_sha256': sha256(cache),
                'preflight_sha256': sha256(preflight), 'source_sha256': sha256(__file__), 'test_evaluations': 0,
                'target_semantics': 'authors scale grams and composition-derived kcal; no volumes',
                'strongest_independence_claim': 'one frame and label per unique ingredient name and measured-weight/energy signature',
                'samples': samples, 'excluded_during_visual_review': sorted(exclusions)})
    print(f'Prepared {len(samples)} individually joined masked source images.', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('register', 'prepare'))
    cli.add_argument('--exclude', action='append', default=[])
    args = cli.parse_args()
    data = Development.load(PREPARED)
    if args.stage == 'register':
        register(data)
    else:
        prepare(data, args.exclude)
