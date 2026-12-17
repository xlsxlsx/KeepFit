"""Build the single-food training gallery and the verified two-food camera pairs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

from . import ecustfd_real_angle_portions as dataset
from . import prepare_ecustfd_portions as release
from .common import atomic_json, sha256


OUTPUT = Path('research/portionnet/ecustfd-two-food-sum-v1')
EXTRA = release.ARCHIVE.with_name('official-orange-pear-views.zip')


def supplement():
    """Fetch one valid top and side per orange and pear using the author's pinned Git tree."""
    _, data, commit = dataset.package()
    _, members = release.author_release(release.AUDIT)
    root = f'ECUSTFD-resized--{commit}/'
    table = release.labels((release.AUDIT/'ecustfd-density.xls').read_bytes())
    todo = {}
    options = []
    for key, rows in sorted(table.items()):
        if len(rows) != 1 or rows[0]['food_class'] not in ('orange', 'pear'):
            continue
        for path in sorted(p for p in members if p.startswith(f'JPEGImages/{key}')):
            match = release.NAME.fullmatch(Path(path).stem)
            if not match or match['specimen'].lower() != key:
                continue
            xml = 'Annotations/' + Path(path).stem + '.xml'
            if xml not in data:
                continue
            _, _, boxes = release.boxes(data[xml])
            if (len(boxes) == 2 and any(b['name'] == rows[0]['food_class'] for b in boxes)
                    and any(b['name'] in release.COINS for b in boxes)):
                options.append((key, match['view'].upper(), int(match['pair']), path, xml))
    for key, angle, pair, image, xml in sorted(options):
        todo.setdefault((key, angle), (image, xml))

    def get(pair):
        image, xml = pair
        expected = members[image]
        url = f'https://raw.githubusercontent.com/Liang-yc/ECUSTFD-resized-/{commit}/{quote(image)}'
        with urlopen(url, timeout=18) as stream:
            raw = stream.read(expected['size'] + 1)
        if len(raw) != expected['size'] or release.git_hash(raw) != expected['sha']:
            raise ValueError(f'Image blob differs from the pinned author release: {image}')
        return ((image, raw), (xml, data[xml]))

    with ThreadPoolExecutor(max_workers=8) as pool:
        batches = list(pool.map(get, todo.values()))
    tmp = EXTRA.with_suffix('.tmp.zip')
    with ZipFile(tmp, 'w', compression=ZIP_DEFLATED) as z:
        for batch in batches:
            for name, content in batch:
                z.writestr(root + name, content)
    tmp.replace(EXTRA)
    print('Verified additional orange and pear images:', len(batches), flush=True)


@lru_cache(maxsize=1)
def _all():
    _, data, commit = dataset.package()
    _, members = release.author_release(release.AUDIT)
    root = f'ECUSTFD-resized--{commit}/'
    for file in (release.SUBSET, EXTRA):
        if not file.is_file():
            continue
        with ZipFile(file) as z:
            for path in z.namelist():
                name = path.removeprefix(root)
                if name == path or not name.startswith(('JPEGImages/', 'Annotations/')):
                    continue
                content = release.verified_read(z, root, members, name)
                if name in data and data[name] != content:
                    raise ValueError(f'Conflicting archive members: {name}')
                data[name] = content

    table = release.labels((release.AUDIT/'ecustfd-density.xls').read_bytes())
    held_items = [r for group in table.values() if len(group) == 2 for r in group]
    excluded = {}
    for key, rows in table.items():
        if len(rows) == 1:
            r = rows[0]
            collisions = [x for x in held_items if x['food_class'] == r['food_class'] and
                          (r['volume_ml'] == x['volume_ml'] or r['mass_g'] == x['mass_g'])]
            if collisions:
                excluded[key] = r['food_class']

    by_object = defaultdict(dict)
    for path in sorted(k for k in data if k.startswith('JPEGImages/')):
        match = release.NAME.fullmatch(Path(path).stem)
        key = match['specimen'].lower()
        spec = table[key]
        xml = 'Annotations/' + Path(path).stem + '.xml'
        if xml not in data:
            continue
        w, h, b = release.boxes(data[xml])
        foods = [x for x in b if x['name'] not in release.COINS]
        coins = [x for x in b if x['name'] in release.COINS]
        if ((len(spec) == 1 and len(coins) != 1)
                or Counter(x['food_class'] for x in spec) != Counter(x['name'] for x in foods)):
            continue
        by_class = {x['name']: x['bbox_xyxy'] for x in foods}
        assert len(by_class) == len(spec)
        angle = {'T': 'top', 'S': 'side'}[match['view'].upper()]
        pair = int(match['pair'])
        row = {'id': key, 'path': path, 'angle': angle, 'pair': pair, 'image_size': [w,h]}
        if len(spec) == 1:
            r = spec[0]
            row.update(label=r['food_class'], food=by_class[r['food_class']], coin=coins[0]['bbox_xyxy'],
                       volume_ml=r['volume_ml'], mass_g=r['mass_g'])
        else:
            row.update(food=[0,0,1,1], coin=[0,0,1,1],
                       items=[{'label': r['food_class'], 'food': by_class[r['food_class']],
                               'volume_ml': r['volume_ml'], 'mass_g': r['mass_g']} for r in spec])
        by_object[key][pair,angle] = row

    train, held = [], []
    for key, views in sorted(by_object.items()):
        pairs = sorted({p for p, _ in views})
        paired = [p for p in pairs if (p,'top') in views and (p,'side') in views]
        if len(table[key]) == 2:
            if not paired:
                raise ValueError(f'Missing fully annotated top and side pair: {key}')
            held.extend(views[paired[0], a] for a in ('top','side'))
        elif paired:
            train.extend(views[paired[0], a] for a in ('top','side'))
        else:
            for a in ('top','side'):
                available = [p for p in pairs if (p,a) in views]
                if available:
                    train.append(views[available[0],a])
    assert len(held) == 28 and len({r['id'] for r in held}) == 14
    source = {r['path']: data[r['path']] for r in [*train, *held]}
    return train, held, source, excluded, commit, members


def load(fold_pool=False):
    """Default gallery excludes every singleton sharing class and either measurement with any held item."""
    pool, held, source, excluded, commit, members = _all()
    train = pool if fold_pool else [r for r in pool if r['id'] not in excluded]
    scope = 'fold-local exclusion required before fitting' if fold_pool else 'global measurement exclusion applied'
    ids = {r['id']:r['label'] for r in train}
    by_scene = {r['id']:[v['label'] for v in r['items']] for r in held}
    signatures = defaultdict(list)
    for r in held[::2]:
        for x in r['items']:
            signatures[x['label'],x['mass_g'],x['volume_ml']].append(r['id'])
    protocol = {
        'commit':commit, 'source':sha256(__file__), 'scope':scope,
        'angle_selection':'First complete annotated top-side pair; unpaired singleton sources may supply one view.',
        'excluded_singletons_global':dict(sorted(excluded.items())),
        'excluded_singletons_with_available_photos':sorted(set(excluded) & {r['id'] for r in pool}),
        'train_objects_by_class':dict(sorted(Counter(ids.values()).items())),
        'train_ids':sorted(ids), 'train_photos':len(train), 'train_objects':len(ids),
        'test_scenes':by_scene, 'test_photos':len(held),
        'unsupported_scene_classes':sorted({x for labels in by_scene.values() for x in labels} - set(ids.values())),
        'repeated_component_signatures_across_scenes':[
            {'signature_class_mass_volume':list(k), 'scene_ids':v} for k,v in signatures.items() if len(v)>1],
        'frames':{r['path']:members[r['path']]['sha'] for r in [*train,*held]},
        'density_workbook_sha256':sha256(release.AUDIT/'ecustfd-density.xls'),
        'held_rgb_fields':'food and coin are fixed dummy rectangles; annotated held boxes are under items for controls only.'}
    return train, held, {r['path']:source[r['path']] for r in [*train,*held]}, protocol


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fetch-orange-pear',action='store_true')
    args = parser.parse_args()
    if args.fetch_orange_pear:
        supplement()
    _, _, _, result = load()
    atomic_json(OUTPUT/'input-protocol.json', result)
    print(result['train_objects'],result['train_photos'],result['test_photos'],result['unsupported_scene_classes'])
