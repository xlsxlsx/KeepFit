"""Rebuild the occluded RGBs from source JPEGs and check errors against physical measurements."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

import cv2
import numpy as np

from . import ecustfd_mixed_inputs as source
from .common import atomic_json, read_json, sha256

OUT = Path('research/portionnet/ecustfd-controlled-occlusion-v1')
SIZE = OUT.parent / 'ecustfd-intact-item-size-v1'


def check():
    results = read_json(OUT/'results.json')
    plan = read_json(OUT/'intervention.json')
    assert results['intervention'] == sha256(OUT/'intervention.json')
    assert results['ledger'] == sha256(OUT/'predictions.csv')
    with (OUT/'predictions.csv').open(encoding='utf8',newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_sample = {(r['photo'],r['condition']): r for r in rows}
    _, files, _ = source.dataset.package()
    release = source.release
    _, members = release.author_release(release.AUDIT)
    workbook = (release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert release.git_hash(workbook) == members['density.xls']['sha']
    labels = release.labels(workbook)
    dimensions = {}
    fractions = defaultdict(list)
    missing_coins = set()
    thresholds = read_json(SIZE/'verification.json')['setups']['per-dish-exclusion']['thresholds']
    def intersection(rect, box):
        return int(np.prod(np.maximum(0, np.minimum(rect[2:], box[2:]) - np.maximum(rect[:2], box[:2]))))
    for item in plan['photo_plan']:
        name, condition = item['photo'], item['condition']
        r = by_sample[name,condition]
        xml = 'Annotations/'+Path(name).stem+'.xml'
        assert release.git_hash(files[name])==members[name]['sha'] and release.git_hash(files[xml])==members[xml]['sha']
        raw = cv2.imdecode(np.frombuffer(files[name],dtype=np.uint8), cv2.IMREAD_COLOR)
        width,height,boxes = release.boxes(files[xml])
        assert raw.shape[:2] == (height,width)
        foods = sorted([box for box in boxes if box['name'] not in release.COINS],
                        key=lambda box: np.prod(np.asarray(box['bbox_xyxy'][2:])-box['bbox_xyxy'][:2]))
        assert len(foods)==2 and item['target_name']==foods[0]['name']==r['target']
        assert Counter(box['name'] for box in foods)==Counter(v['food_class'] for v in labels[r['id']])==Counter(r['expected'].split('|'))
        actual = np.sum([[p['volume_ml'],p['mass_g']] for p in labels[r['id']]],axis=0)
        np.testing.assert_array_equal(actual,[float(r['volume_ml']),float(r['mass_g'])])
        target = foods[0]['bbox_xyxy']
        coins = [box['bbox_xyxy'] for box in boxes if box['name'] in release.COINS]
        if not coins:
            missing_coins.add(name)
        assert (not coins)==item['missing_coin_box'] and target==item['target_box']
        if condition!='original':
            rect = np.array(item['rect'])
            assert all(rect[:2]>=0) and all(rect[2:]<=[width,height])
            dimensions[name,condition] = rect[2:]-rect[:2]
            a,c,b,d = rect
            raw[c:d,a:b] = plan['paper_rgb'][0]
            assert not intersection(rect,foods[1]['bbox_xyxy'])
            assert not any(intersection(rect,coin) for coin in coins)
            frac = intersection(rect,target)/intersection(target,target)
            np.testing.assert_allclose(frac,item['paper_fraction_target_box'])
            if 'background' in condition:
                assert frac==0
            fractions[condition].append(frac)
        ok, png = cv2.imencode('.png',raw,[cv2.IMWRITE_PNG_COMPRESSION,1])
        assert ok and release.git_hash(png.tobytes())==item['image_sha']
    photos = {k[0] for k in by_sample}
    assert len(rows)==len(plan['photo_plan'])==len(by_sample)==140 and len(photos)==28
    for name in photos:
        for level in ('20','40'):
            np.testing.assert_array_equal(dimensions[name,'food'+level],dimensions[name,'background'+level])
    dish = sorted({r['id'] for r in rows})
    assert len(dish)==14
    outcomes, by_condition = {}, {}
    for arm, record in results['scores'].items():
        part = sorted([r for r in rows if r['condition']==arm], key=lambda r:(r['id'],r['angle']))
        targets = np.array([[float(r['volume_ml']),float(r['mass_g'])] for r in part])
        estimate = np.array([[float(r['prediction_ml']),float(r['prediction_g'])] for r in part])
        errors = abs(estimate-targets)
        percent = errors/targets*100
        groups = np.array([r['id'] for r in part])
        sizes = np.stack([thresholds[r['id']] for r in part])
        counts = np.array([len(r['guessed'].split('|')) for r in part])
        correct = [Counter(r['guessed'].split('|'))==Counter(r['expected'].split('|')) for r in part]
        np.testing.assert_allclose(errors.mean(0),record['mae_ml_g'])
        np.testing.assert_allclose(percent.mean(0),record['mape'])
        np.testing.assert_array_equal((percent<=20).sum(0),record['within_20'])
        assert record['correct_count']==sum(counts==2) and record['both_names']==sum(correct)
        raw = {}
        for t,u in enumerate(('volume','mass')):
            large = targets[:,t]>=sizes[:,t]
            raw[u]={}
            for label,select in [('large',large),('rest',~large)]:
                raw[u][label]={'dishes':int(len(set(groups[select]))),'ids':sorted(set(groups[select])),
                               'mae':float(errors[select,t].mean()),'mape':float(percent[select,t].mean())}
        by_condition[arm]=np.stack([percent[groups==g].mean(0) for g in dish])
        outcomes[arm]=raw
    draws=np.random.default_rng(816).integers(len(dish),size=(25000,len(dish)))
    for name,per in by_condition.items():
        np.testing.assert_allclose(np.quantile(per[draws].mean(1),[.025,.975],axis=0).T,results['scores'][name]['mape_ci95'])
        for label,ref in results['scores'][name].items():
            if label.startswith('vs_'):
                difference=per-by_condition[label.removeprefix('vs_')]
                np.testing.assert_allclose(np.quantile(difference[draws].mean(1),[.025,.975],axis=0).T,ref['paired_ci'])
    audit={'source':sha256(__file__),'workbook':release.git_hash(workbook),'number_of_reconstructed_images':len(rows),
           'missing_coin_annotation':sorted(missing_coins),'counterpart_or_annotated_coin_intersection_px':0,
           'fraction_of_smaller_box_covered':{k:[min(v),max(v)] for k,v in fractions.items()},
           'large_dishes_thresholds':sha256(SIZE/'verification.json'),'groups':outcomes}
    atomic_json(OUT/'verification.json',audit)
    print({k:v['volume'] for k,v in outcomes.items()}, audit['fraction_of_smaller_box_covered'],missing_coins)


if __name__=='__main__':
    check()
