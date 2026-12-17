"""Convert a licensed COCO food dataset into grouped classification crops.

Download and extract the original dataset separately, preserving its notices.
Split by original image ID, never by crop, to prevent same-image leakage.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--classes', type=int, default=20)
    parser.add_argument('--source', required=True, help='Dataset version and attribution URL')
    parser.add_argument('--seed', default='keepfit-v1')
    args = parser.parse_args()
    from PIL import Image, ImageOps
    if (args.output / 'samples.csv').exists():
        raise SystemExit('Output already contains samples.csv; choose a new output directory.')
    data = json.loads(args.annotations.read_text(encoding='utf-8'))
    categories = {c['id']: c['name'] for c in data['categories']}
    counts = Counter(a['category_id'] for a in data['annotations'] if not a.get('iscrowd', 0))
    chosen = [k for k, _ in counts.most_common(args.classes)]
    labels = [categories[k] for k in chosen]
    mapping = {k: i for i, k in enumerate(chosen)}
    images = {i['id']: i for i in data['images']}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'crops').mkdir(exist_ok=True)
    rows, skipped = [], 0
    image_root = args.images.resolve()
    for a in data['annotations']:
        if a['category_id'] not in mapping or a.get('iscrowd', 0):
            continue
        meta = images[a['image_id']]
        original = (image_root / meta['file_name']).resolve()
        if not original.is_relative_to(image_root):
            raise ValueError('Image path escapes the source directory.')
        # Identical source files share a split even when their COCO IDs differ.
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        bucket = int(hashlib.sha256((args.seed + digest).encode()).hexdigest()[:8], 16) % 100
        split = 'train' if bucket < 80 else 'val' if bucket < 90 else 'test'
        with Image.open(original) as raw:
            # COCO boxes use the encoded image coordinates; do not rotate before cropping.
            img = raw.convert('RGB')
            x, y, w, h = a['bbox']
            box = (max(0, int(x)), max(0, int(y)), min(img.width, int(x + w)), min(img.height, int(y + h)))
            if box[2] - box[0] < 24 or box[3] - box[1] < 24:
                skipped += 1
                continue
            relative = f'crops/{a["id"]}.jpg'
            img.crop(box).save(args.output / relative, quality=92)
        rows.append({'path': relative, 'label': mapping[a['category_id']], 'split': split, 'group': digest, 'source': args.source})
    with (args.output / 'samples.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'label', 'split', 'group', 'source'])
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'labels.json').write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {'samples': len(rows), 'skipped_tiny': skipped, 'splits': dict(Counter(r['split'] for r in rows)), 'source': args.source, 'seed': args.seed, 'labels': labels}
    (args.output / 'preparation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
