"""Expand only the intact-food name references of the frozen four-edge single-RGB estimator."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import ecustfd_adjacent_rescue as rescue
from . import ecustfd_blind_card_placement as blind
from . import ecustfd_mixed_training_gallery as mixed
from . import ecustfd_orthogonal_rescue as orthogonal
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


crop, size = mixed.crop, mixed.size
OUT = Path('research/portionnet/ecustfd-blind-card-gallery-v1')
ARMS = ('parent', 'more_names', 'shuffled')


def cached(folder):
    path = folder / 'crop-features.npz'
    meta = read_json(folder / 'crop-features.json')
    assert meta['sha256'] == sha256(path) and meta['source'] == sha256(crop.__file__)
    with np.load(path) as items:
        return items['keys'].tolist(), items['features'].astype('f4')


def references():
    single, first, pixels, _ = crop.source.load(fold_pool=True)
    full = single + first
    n = len(single)
    x, boxes = crop.load_features(crop.parts.OUTPUT, full)
    stats = crop.parts.training_stats(x[:n], boxes[:n])
    masks = crop.mask_bank(crop.objects.OUTPUT, full, pixels)
    training = [crop.training_mask(boxes[i, 0], masks[i]) for i in range(n)]
    single_keys, single_features = cached(crop.OUTPUT)
    assert single_keys[:n] == [crop.packed(i, m) for i, m in enumerate(training)]
    extra_keys, extra_features = cached(mixed.OUT / 'reference-crops')
    extra = []
    for i, row in enumerate(first, n):
        w, h = row['image_size']
        for it in row['items']:
            box = np.array(it['food']) / [w, h, w, h]
            assert crop.packed(i, crop.training_mask(box, masks[i])) == extra_keys[len(extra)]
            extra.append({'id': row['id'] + '/' + it['label'], 'scene': row['id'], 'label': it['label'],
                          'volume_ml': it['volume_ml'], 'mass_g': it['mass_g'], 'angle': row['angle']})
    assert len(extra) == len(extra_features) == 56
    return single + extra, n, first, np.concatenate([single_features[:n], extra_features]), stats, training


def lock_folds(refs, n, dishes):
    part = read_json(crop.parts.OUTPUT / 'results.json')['setups']['per-dish-exclusion']['protocols']
    mask = read_json(crop.objects.OUTPUT / 'results.json')['setups']['per-dish-exclusion']['locks']
    sizes = read_json(size.OUTPUT / 'training-lock.json')['choices']['per-dish-exclusion']
    locks, folds = [], {}
    previous = {r['held']: r['added_object_ids'] for r in read_json(mixed.OUT / 'results.json')['fit_for_each_dish']}
    for p, m, s in zip(part, mask, sizes, strict=True):
        assert p['scenes'] == m['scenes'] == s['scenes'] and len(p['scenes']) == 1
        dish, = p['scenes']
        fit = crop.objects.eligible(refs[:n], set(p['fit_ids']))
        held = next(d['items'] for d in dishes if d['id'] == dish)
        def collides(r):
            return any(r['label'] == it['label'] and
                       (r['mass_g'] == it['mass_g'] or r['volume_ml'] == it['volume_ml']) for it in held)
        add = [i for i in range(n, len(refs)) if refs[i]['scene'] != dish and not collides(refs[i])]
        assert not any(collides(refs[i]) for i in fit)
        objects = sorted({refs[i]['id'] for i in add})
        assert objects == previous[dish]
        labels = {refs[i]['id']:refs[i]['label'] for i in add}
        shuffled = dict(zip(objects, np.random.default_rng(746).permutation([labels[k] for k in objects])))
        wrong = list(refs)
        for i in add:
            wrong[i] = dict(refs[i], label=str(shuffled[refs[i]['id']]))
        locks.append({'dish': dish, 'single_objects': sorted({refs[i]['id'] for i in fit}),
                      'added_items': objects, 'added_photos': len(add), 'shuffled_training_names': shuffled,
                      'recognition': s['recognition'], 'size_ml_g': s['size_rule_ml_g']})
        folds[dish] = p, m, s, fit, fit + add, wrong
    return locks, folds


def units(names, items, index, store, distances, rule):
    options = [size.alternatives(index[key] if key else None, label, store, distances)
               for label, (_, key) in zip(names, items, strict=True)]
    output = []
    for endpoint, (arm, weight) in enumerate(rule):
        base = sum(v['baseline'][endpoint] for v in options)
        output.append(base + weight * (sum(v[arm][endpoint] for v in options) - base))
    return np.array(output)


def predict():
    refs, n, first, rep, stats, train_masks = references()
    locks, folds = lock_folds(refs, n, first)
    blind_path = blind.OUT / 'predictions.csv'
    orth_path = orthogonal.OUT / 'mixed-predictions.csv'
    assert sha256(blind_path) == read_json(blind.OUT / 'results.json')['ledger']
    assert sha256(orth_path) == read_json(orthogonal.OUT / 'results.json')['mixed_ledger']
    plan = read_json(blind.OUT / 'render-lock.json')['rows']
    variants = [{'path':r['key']} for r in plan]
    frozen = blind.OUT / 'frozen-baseline'
    assert sha256(frozen/'features'/'patches.npz') == read_json(frozen/'features'/'features.json')['sha256']
    names = read_json(frozen/'rgb-proposals.json')['plan']
    assert names['names'] == [r['key'] for r in plan] and names['blobs'] == [r['rendered_png_blob'] for r in plan]
    x, proposals = rescue.compose_baseline(variants, frozen, '')
    keys, q = cached(frozen/'crops')
    index = {k:i for i, k in enumerate(keys)}
    sim = rescue.similarities(q, rep)
    app = (1 - sim[:, :, :n].mean(1)).clip(0) / .12
    geom = np.stack([size.geometry(np.unpackbits(np.frombuffer(bytes.fromhex(k.split(':')[1]), 'u1'),
                                                count=crop.GRID**2).astype(bool)) for k in keys])
    geo = abs(geom[:, None, :] - np.stack([size.geometry(m) for m in train_masks])).mean(2) / .18
    distances = app, geo, .5 * (app + geo)
    lock_file = OUT / 'training-lock.json'
    atomic_json(lock_file, {'source': sha256(__file__), 'orthogonal': sha256(orth_path), 'blind': sha256(blind_path),
                            'extra_source':sha256(mixed.OUT/'reference-crops'/'crop-features.npz'),
                            'rule':'freeze detections, keep all recovered pieces and amounts; add only names for the intact crops',
                            'folds': locks})
    old, four = rescue.rows(blind_path), rescue.rows(orth_path)
    records, used = [], []
    for dish, (p, m, s, fit, wide, wrong) in folds.items():
        detector = crop.parts.fit_detector(stats, refs[:n], fit)
        store = size.gallery(refs, fit)
        assert {refs[i]['label'] for i in wide} == set(store)
        for j, (b, o) in enumerate(zip(old, four, strict=True)):
            if b['id'] != dish:
                continue
            assert o['id'] == dish and (o['photo'],o['condition']) == (b['photo'],b['condition']) == (plan[j]['photo'],plan[j]['condition'])
            heat = crop.parts.score_map(x[j], detector)
            found = crop.objects.choose(crop.objects.candidates(proposals[j], heat, detector[0]), m['rule'])
            items = [(label, crop.packed(j, mask)) for label, mask in found]
            if not items:
                items = [(crop.parts.regions(heat, detector[0], p['rule'])[0][1], None)]
            used.extend(k for _,k in items if k)
            extras = [e for e in (b['extra'], o['extra']) if e]
            assert len(extras) <= 1 and o['rescued'].split('|') == b['baseline'].split('|') + extras
            increment = np.array([float(o[k]) - float(b[l]) for k,l in
                                  [('rescued_ml','baseline_ml'),('rescued_g','baseline_g')]])
            if not extras:
                np.testing.assert_allclose(increment, 0.)
            rec = {k:o[k] for k in ('id','photo','condition','cohort','band','view','expected')}
            rec.update(actual_ml=float(o['actual_ml']), actual_g=float(o['actual_g']), frozen_extra='|'.join(extras))
            for arm, references_for_names, indices in [('parent', refs, fit), ('more_names', refs, wide),
                                                        ('shuffled', wrong, wide)]:
                labels = [label for label, _ in items]
                if items[0][1] is not None:
                    cats, v = crop.vote(sim, references_for_names, indices, [index[k] for _,k in items])
                    labels = list(crop.named(cats, v, labels)[s['recognition']])
                subtotal = units(labels, items, index, store, distances, s['size_rule_ml_g'])
                total = subtotal + increment
                rec[arm] = '|'.join(labels + extras)
                rec[arm+'_ml'], rec[arm+'_g'] = total
                if arm == 'parent':
                    assert labels == b['baseline'].split('|') and rec[arm] == o['rescued']
                    np.testing.assert_allclose(subtotal, [float(b['baseline_ml']), float(b['baseline_g'])], atol=.001,rtol=0)
                    np.testing.assert_allclose(total, [float(o['rescued_ml']), float(o['rescued_g'])], atol=.001,rtol=0)
            records.append(rec)
    assert len(records) == len(old) == 540 and set(used) == set(keys) and len(keys) == len(used)
    return records


def score(rows):
    ids = np.array([r['id'] for r in rows])
    dishes = sorted(set(ids))
    truth = np.array([[r['actual_ml'], r['actual_g']] for r in rows])
    picks = np.random.default_rng(12052).integers(len(dishes), size=(30000,len(dishes)))
    by_dish = {}
    measures = {'samples':len(rows), 'dishes':len(dishes)}
    for a in ARMS:
        pred = np.array([[r[a+'_ml'],r[a+'_g']] for r in rows])
        ape = 100 * abs(pred - truth) / truth
        by_dish[a] = np.stack([ape[ids == d].mean(0) for d in dishes])
        exact = [Counter(r[a].split('|')) == Counter(r['expected'].split('|')) for r in rows]
        measures[a] = {'dish_mape_ml_g':by_dish[a].mean(0).tolist(),'all_names':sum(exact),
                       'count_correct':sum(len(r[a].split('|')) == 2 for r in rows),
                       'within_20_ml_g':(ape <= 20).sum(0).tolist()}
        if a != 'parent':
            gain = by_dish['parent'] - by_dish[a]
            measures[a].update(gain_ml_g=gain.mean(0).tolist(),
                               gain_ci95_ml_g=np.quantile(gain[picks].mean(1), [.025,.975], axis=0).T.tolist(),
                               dish_win_tie_loss=[int((gain[:,0]>1e-6).sum()),int((abs(gain[:,0])<=1e-6).sum()),int((gain[:,0]<-1e-6).sum())])
    return measures


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    records = predict()
    path = OUT / 'predictions.csv'
    save_csv(path,records)
    groups = {s:[r for r in records if r['band']==s] for s in ('original','clear','light','moderate','heavy')}
    groups['cards'] = [r for r in records if r['condition']!='original']
    for c in ('first','repeat'):
        for g in ('cards','original'):
            groups[c+'_'+g] = [r for r in groups[g] if r['cohort']==c]
    scores = {k:score(v) for k,v in groups.items()}
    atomic_json(OUT / 'results.json', {'ledger':sha256(path),'training_lock':sha256(OUT/'training-lock.json'),'scores':scores})
    for k,v in scores.items():
        print(k,v['samples'],[(a,np.round(v[a]['dish_mape_ml_g'],2),v[a]['all_names']) for a in ARMS],
              np.round(v['more_names']['gain_ci95_ml_g'][0],2),flush=True)


if __name__ == '__main__':
    run()
