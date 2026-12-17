"""Audit CAFSD YOLO boxes and prepare grouped classification crops.

Preserves official splits and excludes identity/hash groups crossing splits.
Never deserializes the archive's labels.cache files.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def audit(root):
    import yaml
    config = yaml.safe_load((root / 'data.yaml').read_text(encoding='utf-8'))
    names = config['names']
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if len(names) != int(config['nc']):
        raise ValueError('Class count does not match data.yaml.')
    records, counts, issues = [], {}, []
    parents, source_ids, hashes = {}, {}, {}

    def find(x):
        parents.setdefault(x, x)
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def union(a, b):
        parents[find(a)] = find(b)

    for official, split in [('train', 'train'), ('valid', 'val'), ('test', 'test')]:
        image_dir = root / 'CAFSD' / official / 'images'
        label_dir = root / 'CAFSD' / official / 'labels'
        split_counts = Counter()
        for image in sorted(image_dir.glob('*')):
            if image.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
                continue
            relative = image.relative_to(root).as_posix()
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            identity = image.stem.split('.rf.')[0]
            find(relative)
            if identity in source_ids:
                union(relative, source_ids[identity])
            source_ids[identity] = relative
            if digest in hashes:
                union(relative, hashes[digest])
            hashes[digest] = relative
            label_file = label_dir / (image.stem + '.txt')
            if not label_file.exists():
                issues.append({'image': relative, 'error': 'missing label'})
                continue
            boxes = []
            for line_no, line in enumerate(label_file.read_text(encoding='utf-8').splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f'Expected YOLO bounding box: {label_file}:{line_no}')
                label = int(parts[0])
                xywh = [float(x) for x in parts[1:]]
                if not 0 <= label < len(names) or not all(math.isfinite(x) for x in xywh) or not all(0 <= x <= 1.00001 for x in xywh) or xywh[2] <= 0 or xywh[3] <= 0:
                    raise ValueError(f'Invalid box: {label_file}:{line_no}')
                boxes.append([label, *xywh])
                split_counts[label] += 1
            records.append({'path': relative, 'split': split, 'digest': digest, 'boxes': boxes})
        counts[split] = {names[k]: v for k, v in split_counts.most_common()}
        print(json.dumps({'audited_split': split, 'images': sum(r['split'] == split for r in records), 'instances': sum(split_counts.values())}), flush=True)
    group_splits = defaultdict(set)
    for r in records:
        r['group'] = find(r['path'])
        group_splits[r['group']].add(r['split'])
    bad = {g for g, splits in group_splits.items() if len(splits) > 1}
    clean = [r for r in records if r['group'] not in bad]
    # Crop sample group identifiers need not expose source paths.
    for r in clean:
        r['group'] = hashlib.sha256(r['group'].encode()).hexdigest()
    report = {'images': dict(Counter(r['split'] for r in records)), 'classes': len(names), 'instances_by_class': counts, 'excluded_cross_split_groups': len(bad), 'excluded_cross_split_images': len(records) - len(clean), 'issues': issues, 'source': 'CAFSD; CC BY 4.0; https://github.com/IS2AI/Central_Asian_Food_Scenes_Dataset'}
    return names, clean, report


def prepare(root, output, classes=None, inspect_only=False):
    from PIL import Image
    if (output / 'samples.csv').exists():
        raise ValueError('Output already contains a dataset; use a new output directory.')
    names, records, report = audit(root)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'instances_by_class'}, ensure_ascii=False), flush=True)
    if inspect_only:
        return
    if not classes:
        raise ValueError('Pass an explicit list of class names chosen after audit.')
    ids = [names.index(name) for name in classes]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate selected class.')
    mapping = {source_id: target for target, source_id in enumerate(ids)}
    rows, counts, skipped = [], Counter(), Counter()
    (output / 'crops').mkdir(exist_ok=True)
    seen_crops = set()
    for record in records:
        boxes = [(n, b) for n, b in enumerate(record['boxes']) if b[0] in mapping]
        if not boxes:
            continue
        with Image.open(root / record['path']) as raw:
            # Keep original encoded coordinates; same as the YOLO annotations.
            image = raw.convert('RGB')
            for number, (label, cx, cy, w, h) in boxes:
                bounds = (max(0, math.floor((cx - w / 2) * image.width)), max(0, math.floor((cy - h / 2) * image.height)), min(image.width, math.ceil((cx + w / 2) * image.width)), min(image.height, math.ceil((cy + h / 2) * image.height)))
                if bounds[2] - bounds[0] < 32 or bounds[3] - bounds[1] < 32:
                    skipped['tiny'] += 1
                    continue
                identity = (record['digest'], label, bounds)
                if identity in seen_crops:
                    skipped['duplicate_crop'] += 1
                    continue
                seen_crops.add(identity)
                filename = hashlib.sha256((record['path'] + str(number)).encode()).hexdigest()[:24] + '.jpg'
                image.crop(bounds).save(output / 'crops' / filename, quality=92)
                target = mapping[label]
                rows.append({'path': 'crops/' + filename, 'label': target, 'split': record['split'], 'group': record['group'], 'source': report['source']})
                counts[(record['split'], classes[target])] += 1
    missing = [(split, name) for split in ('train', 'val', 'test') for name in classes if counts[(split, name)] == 0]
    if missing:
        raise ValueError(f'Classes missing after filtering: {missing}')
    with (output / 'samples.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'label', 'split', 'group', 'source'])
        writer.writeheader()
        writer.writerows(rows)
    (output / 'labels.json').write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding='utf-8')
    report.update({'selected_classes': classes, 'samples': len(rows), 'crop_counts': {s: {c: counts[(s, c)] for c in classes} for s in ('train', 'val', 'test')}, 'skipped_crops': dict(skipped)})
    (output / 'preparation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'prepared_samples': len(rows), 'splits': dict(Counter(r['split'] for r in rows)), 'classes': classes, 'skipped': dict(skipped)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True, help='Directory containing data.yaml and CAFSD/')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--classes', nargs='+')
    p.add_argument('--inspect-only', action='store_true')
    args = p.parse_args()
    prepare(args.root.resolve(), args.output.resolve(), args.classes, args.inspect_only)
