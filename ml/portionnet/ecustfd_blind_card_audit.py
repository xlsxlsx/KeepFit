"""Independently audit fixed-position card occlusion against the original food annotations and measurements."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import cv2
import numpy as np

from . import ecustfd_mixed_inputs as inputs
from .common import atomic_json, read_json, sha256


OUT = Path('research/portionnet/ecustfd-blind-card-placement-v1')


def load_csv(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def fraction(rect, food):
    if rect is None:
        return 0.
    l, t, r, b = food
    x0, y0, x1, y1 = rect
    return max(0, min(r,x1)-max(l,x0))*max(0,min(b,y1)-max(t,y0))/((r-l)*(b-t))


def summarize(rows):
    if not rows:
        return {'photos': 0, 'dishes': 0}
    ids = np.array([r['id'] for r in rows])
    names = sorted(set(ids))
    y = np.array([[float(r['actual_ml']),float(r['actual_g'])] for r in rows])
    out = {'photos':len(rows), 'dishes':len(names)}
    expected = [Counter(r['expected'].split('|')) for r in rows]
    by_dish = {}
    for method in ('baseline','rescued'):
        p = np.array([[float(r[method+'_ml']),float(r[method+'_g'])] for r in rows])
        decision = [Counter(r[method].split('|')) for r in rows]
        e = 100*abs(p-y)/y
        by_dish[method] = np.stack([e[ids==i].mean(0) for i in names])
        out[method] = {'mape_equal_dish':by_dish[method].mean(0).tolist(),
                       'mape_equal_photo':e.mean(0).tolist(),'count_correct':sum(k.total()==v.total() for k,v in zip(decision,expected)),
                       'names_correct':sum(k==v for k,v in zip(decision,expected)),
                       'within_20_pct':(e<=20).sum(0).tolist()}
    d = by_dish['rescued']-by_dish['baseline']
    draws = np.random.default_rng(90105).integers(len(d),size=(30000,len(d)))
    changes = [r for r in rows if r['extra']]
    amounts = {}
    for r in changes:
        before = Counter(r['baseline'].split('|'))
        need = Counter(r['expected'].split('|'))
        is_below = before.total()<need.total()
        is_right = before[r['extra']]<need[r['extra']]
        amounts[r['photo'],r['condition']] = is_below,is_right
    out.update(paired_mape_difference=d.mean(0).tolist(),paired_ci95=np.quantile(d[draws].mean(1),[.025,.975],axis=0).T.tolist(),
               extra_count=len(changes), correct_count_repairs=sum(v[0] for v in amounts.values()),
               correct_missing_class=sum(v[1] for v in amounts.values()),
               count_false_alarms=sum(not v[0] for v in amounts.values()),
               dish_win_tie_loss=[int((d[:,0]<-1.e-6).sum()),int((abs(d[:,0])<=1.e-6).sum()),int((d[:,0]>1.e-6).sum())])
    out['per_dish'] = {dish:{'images':int((ids==dish).sum()),
                             **{k:v[i].tolist() for k,v in by_dish.items()}}
                       for i,dish in enumerate(names)}
    return out


def verify_measurements(rows, plan, schedule):
    release = inputs.release
    _, files, commit = inputs.dataset.package()
    _, members = release.author_release(release.AUDIT)
    all_mix = {n for n in members if n.startswith('JPEGImages/mix')}
    assert all_mix==set(schedule['names']) and len(all_mix)==108 and schedule['commit']==commit
    book = (release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert release.git_hash(book) == members['density.xls']['sha']
    measures = release.labels(book)
    by_photo = defaultdict(list)
    for row in rows:
        by_photo[row['photo']].append(row)
    assert set(by_photo)==all_mix and len(rows)==len(plan)==5*108
    conflicts, coins_missing = {}, []
    for photo, subset in by_photo.items():
        dish = release.NAME.fullmatch(Path(photo).stem)['specimen'].lower()
        xml = 'Annotations/'+Path(photo).stem+'.xml'
        assert release.git_hash(files[xml])==members[xml]['sha']
        assert release.git_hash(files[photo])==members[photo]['sha']
        w,h,objects = release.boxes(files[xml])
        raw = cv2.imdecode(np.frombuffer(files[photo],dtype='u1'),cv2.IMREAD_COLOR)
        assert raw.shape[:2]==(h,w)
        food = [a for a in objects if a['name'] not in release.COINS]
        assert len(food)==2
        if len(food)==len(objects):
            coins_missing.append(photo)
        names = Counter(a['food_class'] for a in measures[dish])
        xml_names=Counter(a['name'] for a in food)
        if names!=xml_names:
            conflicts[photo]={'worksheet':sorted(names.elements()),'xml':sorted(xml_names.elements())}
        y = [sum(a[k] for a in measures[dish]) for k in ('volume_ml','mass_g')]
        assert {r['condition'] for r in subset} == set(schedule['placements_cx_cy_w_h']) and len(subset)==5
        for r in subset:
            assert r['id']==dish and Counter(r['expected'].split('|'))==names
            np.testing.assert_allclose([float(r['actual_ml']),float(r['actual_g'])],y)
            old=Counter(r['baseline'].split('|'))
            new=Counter(r['rescued'].split('|'))
            assert new == old+Counter([r['extra']]) if r['extra'] else new == old
            if not r['extra']:
                np.testing.assert_allclose([float(r['baseline_ml']),float(r['baseline_g'])],
                                           [float(r['rescued_ml']),float(r['rescued_g'])])
            p = plan[photo,r['condition']]
            rect = p['rect']
            assert p['shape_hw']==[h,w] and p['raw_jpg_blob']==members[photo]['sha']
            frame=raw.copy()
            geometry=schedule['placements_cx_cy_w_h'][r['condition']]
            if geometry:
                cx,cy,sw,sh=geometry
                bounds=[round(t*n) for n,t in zip((w,h,w,h),(cx-sw/2,cy-sh/2,cx+sw/2,cy+sh/2))]
                assert rect==bounds
                x0,y0,x1,y1=rect
                frame[y0:y1,x0:x1]=schedule['paper_rgb']
            else:
                assert rect is None
            ok,png=cv2.imencode('.png',frame,[cv2.IMWRITE_PNG_COMPRESSION,1])
            assert ok and release.git_hash(png.tobytes())==p['rendered_png_blob']
            fractions=[fraction(rect, a['bbox_xyxy']) for a in food]
            np.testing.assert_allclose(float(r['max_cover']),max(fractions),atol=1.e-7)
            np.testing.assert_allclose(float(r['min_cover']),min(fractions),atol=1.e-7)
            assert int(r['hits'])==sum(f>0 for f in fractions)
            cover=max(fractions)
            band='original' if not geometry else ('clear' if cover==0 else ('light' if cover<.2 else ('moderate' if cover<.4 else 'heavy')))
            assert band==r['band']
            assert (r['xml_names_match']=='True')==(names==xml_names)
            assert (r['covers_coin']=='True')==any(fraction(rect,o['bbox_xyxy'])>0 for o in objects if o['name'] in release.COINS)
    return {'commit':commit,'workbook_blob':release.git_hash(book),'conflicts':conflicts,
            'unannotated_coin':sorted(coins_missing),'photos':len(by_photo),'verified_rows':len(rows)}


def verify_summary(check, saved):
    assert check['photos'] == saved['photos'] and check['dishes'] == saved['dishes']
    assert check['extra_count'] == saved['additions']
    assert check['correct_missing_class'] == saved['extra_with_correct_name']
    assert check['count_false_alarms'] == saved['adds_to_already_full']
    for method in ('baseline', 'rescued'):
        own, published = check[method], saved[method]
        np.testing.assert_allclose(own['mape_equal_dish'], published['per_dish_mape_ml_g'])
        np.testing.assert_allclose(own['mape_equal_photo'][0], published['mape_by_photo'])
        assert own['count_correct'] == published['correct_count']
        assert own['names_correct'] == published['both_names']
        assert own['within_20_pct'] == published['within20']


def replay_locations(previous):
    from . import ecustfd_blind_card_placement as blind
    from .compare_subset import save_csv

    blind.torch.set_num_threads(2)
    variants, images, plan = blind.render()
    baseline = blind.replay.predict(variants, images, OUT/'frozen-baseline')
    records = blind.recover(variants, images, baseline)
    blind.score(records, plan)
    for old, new in zip(previous, records, strict=True):
        for field in ('id','photo','condition','baseline','rescued','extra','band','source'):
            assert old[field] == new[field]
        for field in ('baseline_ml','baseline_g','rescued_ml','rescued_g','actual_ml','actual_g'):
            np.testing.assert_allclose(float(old[field]),new[field],rtol=1.e-7)
    fields = ('id','photo','condition','extra','extra_mask','original_masks','added_box','added_to_unmatched_box')
    save_csv(OUT/'replayed-locations.csv', [{k:r[k] for k in fields} for r in records])


def run(replay):
    cv2.setNumThreads(1)
    raw = load_csv(OUT/'predictions.csv')
    results = read_json(OUT/'results.json')
    schedule = read_json(OUT/'placement-rule.json')
    lock = read_json(OUT/'render-lock.json')
    assert results['ledger'] == sha256(OUT/'predictions.csv')
    assert results['render_lock'] == sha256(OUT/'render-lock.json')
    assert lock['procedure'] == sha256(OUT/'placement-rule.json')
    assert results['source'] == sha256(Path(__file__).with_name('ecustfd_blind_card_placement.py'))
    assert results['frozen_rescue'] == sha256(OUT.parent/'ecustfd-adjacent-rescue-v1'/'training-lock.json')
    plan = {(p['photo'],p['condition']):p for p in lock['rows']}
    evidence = verify_measurements(raw, plan, schedule)
    if replay or not (OUT/'replayed-locations.csv').exists():
        replay_locations(raw)
    locations = load_csv(OUT/'replayed-locations.csv')
    for loc, row in zip(locations, raw, strict=True):
        for key in ('id','photo','condition','extra'):
            assert loc[key] == row[key]
    evidence['location_ledger'] = sha256(OUT/'replayed-locations.csv')
    evidence['added_to_unmatched_food_box'] = sum(r['added_to_unmatched_box']=='True' for r in locations)
    checked = {}
    for cohort, public in results['scores'].items():
        part = [r for r in raw if cohort == 'all' or r['cohort'] == cohort]
        subsets = {k:[r for r in part if r['band'] == k] for k in ('original','clear','light','moderate','heavy')}
        subsets['all_cards'] = [r for r in part if r['condition'] != 'original']
        subsets['hits_both'] = [r for r in part if int(r['hits']) == 2]
        checked[cohort] = {k:summarize(subsets[k]) for k in public}
        for key, value in checked[cohort].items():
            verify_summary(value, public[key])

    cards = [r for r in raw if r['condition'] != 'original']
    remaining = {
        'top': [r for r in cards if r['view']=='top'],
        'side': [r for r in cards if r['view']=='side'],
        '40_to_under_60': [r for r in cards if .4<=float(r['max_cover'])<.6],
        '60_to_under_80': [r for r in cards if .6<=float(r['max_cover'])<.8],
        '80_through_100': [r for r in cards if float(r['max_cover'])>=.8],
        'whole_box': [r for r in cards if float(r['max_cover'])==1],
        'consistent_names': [r for r in cards if r['xml_names_match']=='True'],
    }
    audit = {'source':sha256(__file__), 'predictions_sha256':results['ledger'], 'evidence':evidence,
             'scores':checked,'sensitivity':{k:summarize(v) for k,v in remaining.items()}}
    atomic_json(OUT/'audit.json', audit)
    print('Independently reproduced all published group means and counts from', len(raw), 'renders.', flush=True)
    for k,s in audit['sensitivity'].items():
        if s['photos']:
            print(k,s['photos'],s['dishes'],
                  [round(s[m]['mape_equal_dish'][0],3) for m in ('baseline','rescued')],
                  s['correct_count_repairs'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay', action='store_true', help='Re-create the predictions from the RGB pipeline')
    run(parser.parse_args().replay)
