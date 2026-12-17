"""Look above and below a card only when the original two-edge rescue added nothing."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_adjacent_rescue as rescue
from . import ecustfd_blind_card_placement as blind
from . import ecustfd_rescue_single_negative as single
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = Path('research/portionnet/ecustfd-orthogonal-rescue-v1')
crop, size = rescue.crop, rescue.size


def transpose_grid(values):
    extra = values.shape[1:]
    return values.reshape(crop.GRID, crop.GRID, *extra).swapaxes(0, 1).reshape(-1, *extra)


def candidates(image, rectangle, masks, kept, heat, model, gate):
    if rectangle is None:
        return []
    rotated = np.ascontiguousarray(image.transpose(1, 0, 2))
    l, t, r, b = rectangle
    box = (t, l, b, r)
    desc, _ = rescue.completion.sides(rotated, box)
    if model.predict_proba(desc[None, :])[0, 1] < gate:
        return []
    proposals = [(transpose_grid(m), q) for m, q in masks]
    chosen = [(name, transpose_grid(m)) for name, m in kept]
    regions = rescue.contact_candidates(rotated, box, proposals, chosen, transpose_grid(heat))
    return [(transpose_grid(m), origin) for _, m, origin in regions]


def left_right_candidates(image, rectangle, masks, kept, heat, model, gate):
    desc, _ = rescue.completion.sides(image, rectangle)
    if model.predict_proba(desc[None, :])[0, 1] < gate:
        return []
    return [(m, origin) for _, m, origin in rescue.contact_candidates(image, rectangle, masks, kept, heat)]


def prepare():
    train, first, pixels, _ = crop.source.load(fold_pool=True)
    stats, rois, pos, (neg, owners), _ = rescue.native(train, first, pixels)
    model, gate, _, info = rescue.completion.train()
    lock = read_json(rescue.OUT/'training-lock.json')
    assert lock['source'] == sha256(rescue.__file__) and gate == lock['global_contact_gate']
    detectors = read_json(crop.parts.OUTPUT/'results.json')['setups']
    masks = read_json(crop.objects.OUTPUT/'results.json')['setups']
    amounts = read_json(size.OUTPUT/'training-lock.json')['choices']
    folds = {}
    for name in ('global-exclusion', 'per-dish-exclusion'):
        for d, m, a in zip(detectors[name]['protocols'], masks[name]['locks'], amounts[name], strict=True):
            fit = np.asarray(crop.objects.eligible(train, set(d['fit_ids'])))
            threshold = rescue.cutoff(fit, train, pos, neg, owners)
            state = (fit, crop.parts.fit_detector(stats, train, fit), m['rule'], a['size_rule_ml_g'],
                     threshold, size.gallery(train, fit), np.isin(owners, fit))
            if name == 'global-exclusion':
                assert set(info['eligible_train_ids']) == set(d['fit_ids'])
                folds['single'] = state
            else:
                for dish in d['scenes']:
                    assert threshold == lock['fold_crop_thresholds'][dish]
                    folds[dish] = state
    references = pos, neg, np.stack([size.geometry(m) for m in rois])
    return train, pixels, folds, references, model, gate


def extend(variants, pixels, prior_additions, source, destination, train, folds, references, model, gate,
           mixed, propose=candidates):
    features, proposals = rescue.compose_baseline(variants, source, '')
    keys, all_choices = {}, []
    for i, item in enumerate(variants):
        choices = []
        if not prior_additions[i]:
            image = cv2.imdecode(np.frombuffer(pixels[item['path']], 'u1'), cv2.IMREAD_COLOR)
            rect = rescue.completion.flat_rectangle(image)
            if rect:
                fit, detector, rule, *_ = folds[item['id'] if mixed else 'single']
                heat = crop.parts.score_map(features[i], detector)
                kept = crop.objects.choose(crop.objects.candidates(proposals[i], heat, detector[0]), rule)
                for mask, origin in propose(image, rect, proposals[i], kept, heat, model, gate):
                    key = crop.packed(i, mask)
                    keys[key] = i, mask
                    choices.append((key, origin))
        all_choices.append(choices)
    print(destination.name, 'new distinct candidate crops', len(keys), flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    positives, negatives, shapes = references
    with patch.object(crop, 'OUTPUT', destination):
        desc = crop.encode(keys, variants, pixels) if keys else np.zeros((0, *positives.shape[1:]), 'f4')
    sim = rescue.similarities(desc, positives)
    neg = rescue.similarities(desc, negatives).mean(1)
    shape = np.array([size.geometry(m) for _, m in keys.values()]).reshape(-1, 1, 3)
    app = (1 - sim.mean(1)).clip(0) / .12
    geo = abs(shape - shapes).mean(2) / .18
    dist = (app, geo, .5*(app + geo))
    index = {k: i for i, k in enumerate(keys)}
    output = []
    for row, choices in zip(variants, all_choices, strict=True):
        fit, _, _, locks, threshold, gallery, negative_fit = folds[row['id'] if mixed else 'single']
        best = []
        for key, origin in choices:
            i = index[key]
            names, votes = crop.vote(sim, train, fit, [i])
            scores = votes.mean(1)[0]
            margin = sim[i].mean(0)[fit].max() - neg[i, negative_fit].max()
            best.append((margin, scores.max(), i, str(names[scores.argmax()]), origin, key))
        delta = [0., 0.]
        added, how, bits = '', '', ''
        if best:
            margin, _, i, name, origin, key = max(best)
            if margin > threshold:
                added, how, bits = name, origin, key.split(':')[1]
                choices = size.alternatives(i, name, gallery, dist)
                for j, (arm, weight) in enumerate(locks):
                    b = choices['baseline'][j]
                    delta[j] = float(b + weight*(choices[arm][j]-b))
        output.append(dict(extra=added, source=how, extra_mask=bits, increment_ml=delta[0], increment_g=delta[1]))
    return output


def mixed_test(train, folds, references, model, gate):
    with TemporaryDirectory(dir=OUT) as tmp, patch.object(blind, 'OUT', Path(tmp)):
        variants, pixels, _ = blind.render()
        render_digest = sha256(Path(tmp)/'render-lock.json')
    assert render_digest == sha256(blind.OUT/'render-lock.json')
    ledger = rescue.rows(blind.OUT/'predictions.csv')
    assert all((r['photo'], r['condition']) == (s['photo'], s['condition']) for r, s in zip(variants, ledger, strict=True))
    additions = extend(variants, pixels, [bool(r['extra']) for r in ledger], blind.OUT/'frozen-baseline',
                       OUT/'mixed-crops', train, folds, references, model, gate, True)
    records = []
    for old, new in zip(ledger, additions, strict=True):
        assert not (old['extra'] and new['extra'])
        record = {k: old[k] for k in ('id','photo','condition','band','cohort','view','expected')}
        record.update({k: float(old[k]) for k in ('actual_ml','actual_g')})
        record.update(baseline=old['rescued'], rescued=old['rescued']+('|' + new['extra'] if new['extra'] else ''),
                      baseline_ml=float(old['rescued_ml']), baseline_g=float(old['rescued_g']), **new)
        record.update(rescued_ml=record['baseline_ml']+new['increment_ml'], rescued_g=record['baseline_g']+new['increment_g'])
        records.append(record)
    save_csv(OUT/'mixed-predictions.csv', records)
    groups = {b: [r for r in records if r['band'] == b] for b in ('original','clear','light','moderate','heavy')}
    groups['cards'] = [r for r in records if r['condition'] != 'original']
    for k in ('first', 'repeat'):
        groups[k+'_cards'] = [r for r in groups['cards'] if r['cohort'] == k]
    scores = {}
    for name, subset in groups.items():
        value = rescue.scores([{**r, 'condition':'subset'} for r in subset], '')['subset']
        value['correct_new_class'] = sum(bool(r['extra']) and Counter(r['expected'].split('|'))[r['extra']] >
                                Counter(r['baseline'].split('|'))[r['extra']] for r in subset)
        value['added_to_already_full'] = value['additions']-value['added_to_missing']
        scores[name] = value
    return scores


def single_test(train, pixels, folds, references, model, gate):
    fit = folds['single'][0]
    train_ids = {train[i]['id'] for i in fit}
    withheld = {}
    for row in train:
        if row['id'] not in train_ids:
            withheld.setdefault(row['id'], row)
    assert len(withheld) == 40
    variants, images = [], {}
    for row in withheld.values():
        raw = cv2.imdecode(np.frombuffer(pixels[row['path']], 'u1'), cv2.IMREAD_COLOR)
        food, bg, _ = rescue.oc.place(row['food'], [row['coin']], raw.shape[:2], .40)
        for kind, rect in [('original', None), ('food40', food), ('background40', bg)]:
            img = raw.copy()
            if rect:
                l, t, r, b = rect
                img[t:b, l:r] = rescue.oc.PAPER
            path = kind+'/'+row['path']
            ok, png = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            assert ok
            images[path] = png.tobytes()
            variants.append(dict(id=row['id'], condition=kind, path=path))
    old = rescue.rows(single.OUT/'predictions.csv')
    assert [r['photo'] for r in old] == [r['path'] for r in variants]
    additions = extend(variants, images, [int(r['add']) for r in old], single.OUT,
                       OUT/'single-crops', train, folds, references, model, gate, False)
    rows = []
    for r, new in zip(old, additions, strict=True):
        rows.append(dict(id=r['id'], photo=r['photo'], condition=r['condition'], old_count=int(r['after_count']),
                         new_count=int(r['after_count'])+bool(new['extra']), **new))
    save_csv(OUT/'single-predictions.csv', rows)
    return {k: {'photos':len(group),'old_count_correct':sum(r['old_count']==1 for r in group),
                'new_count_correct':sum(r['new_count']==1 for r in group),'extra':sum(bool(r['extra']) for r in group)}
            for k in ('original','background40','food40') if (group := [r for r in rows if r['condition']==k])}


def fixed_single_test(train, pixels, folds, references, model, gate):
    folder = OUT/'fixed-single'
    features = folder/'features'
    features.mkdir(exist_ok=True, parents=True)
    fit, detector, rule, *_ = folds['single']
    held_ids = set(read_json(single.OUT/'results.json')['held_ids'])
    assert len(held_ids) == 40 and not ({train[i]['id'] for i in fit} & held_ids)
    held = {}
    for r in train:
        if r['id'] in held_ids:
            held.setdefault(r['id'], r)
    variants, images = [], {}
    for r in held.values():
        original = cv2.imdecode(np.frombuffer(pixels[r['path']], 'u1'), cv2.IMREAD_COLOR)
        h, w = original.shape[:2]
        for kind, fractions in blind.PLACEMENTS.items():
            im = original.copy()
            if fractions:
                cx, cy, sw, sh = fractions
                l, t, right, b = [round(v*n) for v, n in zip((cx-sw/2, cy-sh/2, cx+sw/2, cy+sh/2), (w,h,w,h))]
                im[t:b, l:right] = blind.COLOR
            path = kind+'/'+r['path']
            ok, png = cv2.imencode('.png', im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            assert ok
            images[path] = png.tobytes()
            variants.append(dict(id=r['id'], condition=kind, path=path, food=[0,0,1,1], coin=[0,0,1,1]))
    with patch.object(rescue.oc.patches, 'OUTPUT', features):
        raw, _, _ = rescue.oc.patches.encode(variants, images)
    with patch.object(crop.objects, 'OUTPUT', folder):
        proposals = crop.objects.bank(variants, images)
    counts = []
    for i, x in enumerate(crop.parts.unit(raw)):
        heat = crop.parts.score_map(x, detector)
        initial = crop.objects.choose(crop.objects.candidates(proposals[i], heat, detector[0]), rule)
        counts.append(max(1, len(initial)))
    left = extend(variants, images, [False]*len(variants), folder, folder/'left-crops', train, folds,
                  references, model, gate, False, left_right_candidates)
    above = extend(variants, images, [bool(r['extra']) for r in left], folder, folder/'upper-crops', train, folds,
                   references, model, gate, False)
    records = []
    for r, n, a, b in zip(variants, counts, left, above, strict=True):
        records.append(dict(id=r['id'],photo=r['path'],condition=r['condition'],raw_count=n,left_extra=a['extra'],
                            upper_extra=b['extra'],left_count=n+bool(a['extra']),
                            four_count=n+bool(a['extra'])+bool(b['extra'])))
    save_csv(folder/'predictions.csv', records)
    scores = {}
    for kind in ('all-cards', *blind.PLACEMENTS):
        group = [r for r in records if (r['condition']!='original' if kind=='all-cards' else r['condition']==kind)]
        scores[kind] = {'photos':len(group), 'objects':len({r['id'] for r in group}),
                        **{k:sum(r[k]==1 for r in group) for k in ('raw_count','left_count','four_count')},
                        'added_left':sum(bool(r['left_extra']) for r in group),
                        'newly_added_above':sum(bool(r['upper_extra']) for r in group)}
    return {'ledger':sha256(folder/'predictions.csv'),'scores':scores}


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    lock = {'source':sha256(__file__), 'original_method':sha256(rescue.OUT/'training-lock.json'),
            'original_placement':sha256(blind.OUT/'render-lock.json'), 'old_mixed':sha256(blind.OUT/'predictions.csv'),
            'old_single':sha256(single.OUT/'predictions.csv'), 'test_set_fit':False,
            'rule':'retain all original additions; otherwise transpose image and spatial grid, then apply the original gate, candidates, fold-specific threshold and portion estimate to horizontal edges'}
    atomic_json(OUT/'training-lock.json', lock)
    train, pixels, folds, references, model, gate = prepare()
    mixed = mixed_test(train, folds, references, model, gate)
    atomic_json(OUT/'mixed-results.json', mixed)
    print({k:(v['additions'], v['rescued']['per_dish_mape_ml_g'][0]) for k,v in mixed.items()}, flush=True)
    negative = single_test(train, pixels, folds, references, model, gate)
    print('Single negative controls', negative, flush=True)
    fixed = fixed_single_test(train, pixels, folds, references, model, gate)
    atomic_json(OUT/'results.json', {'training_lock':sha256(OUT/'training-lock.json'),
                'mixed_ledger':sha256(OUT/'mixed-predictions.csv'), 'single_ledger':sha256(OUT/'single-predictions.csv'),
                'mixed':mixed, 'single':negative, 'fixed_single':fixed})
    print('Fixed single controls', fixed, flush=True)


if __name__ == '__main__':
    run()
