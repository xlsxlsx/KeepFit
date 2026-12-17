"""Independently score the crop/augmentation ledgers and challenge border recovery on other unpadded images."""

import csv
from collections import defaultdict
from datetime import datetime,timezone

import numpy as np
from PIL import Image

from . import nutrition5k_zoom_restore as restore
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED
from .nutrition5k_training_range_verify import RAW, summarize


OUT = restore.OUTPUT


def table(path, expected_hash):
    assert sha256(path) == expected_hash
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def photographed_labels(wanted):
    values = {}
    for path in sorted(RAW.glob('dish_metadata_cafe*.csv')):
        with path.open(encoding='utf-8', newline='') as stream:
            for row in csv.reader(stream):
                if row[0] not in wanted or min(float(row[1]), float(row[2])) <= 0:
                    continue
                kcal = float(row[1])
                assert abs(sum(map(float,row[9::7])) - kcal) < max(1., .02*kcal)
                assert row[0] not in values
                values[row[0]] = kcal
    phone = restore.model.source.external.RAW/'nutritionverse_dish_metadata3.csv'
    with phone.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            key = str(int(float(row['dish_id'])))
            if key in wanted:
                assert key not in values
                values[key] = float(row['total_calories'])
    return values


def constructed_borders(ids):
    paths = {p.parent.name:p for p in restore.study.real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if p.parent.name in ids}
    results = defaultdict(lambda: {'n':0,'flagged':0,'bit_exact_content':0})
    for k in sorted(ids):
        with Image.open(paths[k]) as im:
            rgb = np.asarray(im.convert('RGB'))
        for label, fraction, mode in [('other75',.75,'edge'),('other68',.68,'edge'),('other82',.82,'median')]:
            a = np.asarray(restore.stress.render(rgb, fraction, mode))
            x0,y0,x1,y1 = restore.recognized_box(a)
            r = results[label]
            r['n'] += 1
            r['flagged'] += int((x0,y0,x1,y1)!=(0,0,a.shape[1],a.shape[0]))
            r['bit_exact_content'] += int(np.array_equal(a[y0:y1,x0:x1],rgb))
    return dict(results)


def natural_renders():
    data = Development.load(PREPARED)
    cache = data.rgb_cache()
    selected = []
    for obj in data.val:
        for view in data.view_indices[obj]:
            a = cache[view]
            assert a.ndim==3 and a.shape[-1]==3
            x0,y0,x1,y1 = restore.recognized_box(a)
            if (x0,y0,x1,y1)!=(0,0,a.shape[1],a.shape[0]):
                selected.append((int(obj),int(view)))
    return {'native_photos':int(data.view_indices[data.val].size),'selected':len(selected),
            'affected_objects':len({obj for obj,_ in selected}), 'dataset':data.fingerprint}


def verify_final(truth):
    product=read_json(OUT/'exact-border-results.json')
    rows=table(OUT/'exact-border-predictions.csv',product['ledger'])
    conditions=defaultdict(dict)
    for r in rows:
        if r['dish'] in truth:
            assert r['dish'] not in conditions[r['condition']]
            conditions[r['condition']][r['dish']]=r
    checks={}
    for tag,items in conditions.items():
        ids=sorted(items)
        y=np.array([truth[k] for k in ids])
        p=np.array([float(items[k]['predicted_kcal']) for k in ids])
        stats=summarize(y,p)
        for metric,value in stats.items():
            np.testing.assert_allclose(value,product['outcomes'][tag][metric],rtol=1.e-9)
        if tag!='original-phone':
            source=conditions['original']
            dates=[datetime.fromtimestamp(int(k.split('_')[-1]),timezone.utc).date().isoformat() for k in ids]
            days,inverse=np.unique(dates,return_inverse=True)
            draw=np.random.default_rng(745).integers(len(days),size=(12000,len(days)))
            den=np.bincount(inverse,weights=y)
            num=np.bincount(inverse,weights=abs(p-y))
            stats['wape_ci95_day']=np.quantile(100*num[draw].sum(1)/den[draw].sum(1),[.025,.975]).tolist()
            canonical=[k for k in ids if items[k]['restored_rgb_sha256']==source[k]['restored_rgb_sha256']]
            np.testing.assert_allclose([float(items[k]['predicted_kcal']) for k in canonical],
                                       [float(source[k]['predicted_kcal']) for k in canonical],atol=1.e-8)
            stats['independently_matched_image_digests']=len(canonical)
            expected=sum(items[k]['matches_source_pixels']=='True' for k in ids)
            assert expected==product['outcomes'][tag]['matched_original']
        checks[tag]=stats
    return {'ledger':product['ledger'],'recomputed':checks}


def run():
    measured = read_json(OUT/'border-results.json')
    rows = table(OUT/'border-predictions.csv', measured['ledger'])
    train = read_json(OUT/'results.json')
    zoom = table(OUT/'predictions.csv', train['ledger'])
    wanted = {r['image'] for r in rows}
    y = photographed_labels(wanted)
    assert len(wanted)==149 and len(y)==148
    groups = defaultdict(list)
    for row in rows:
        if row['image'] in y:
            groups[row['condition']].append(row)
    actual = {}
    for name,items in groups.items():
        ids = [i['image'] for i in items]
        assert len(ids)==len(set(ids))
        truth = np.array([y[k] for k in ids])
        p = np.array([float(i['predicted_kcal']) for i in items])
        errors = summarize(truth,p)
        for metric,value in errors.items():
            np.testing.assert_allclose(value,measured['metrics'][name][metric],rtol=1.e-9)
        actual[name] = {'n':len(ids),**errors}
    paired = {}
    for name, subset in [('native','native'),('padded','padded'),('phone','phone')]:
        items = [r for r in zoom if r['view']==subset and r['dish'] in y]
        truth = np.array([y[r['dish']] for r in items])
        p = np.array([float(r['trained_on_zoom']) for r in items])
        comparison = np.array([float(r['base']) for r in items])
        target = train['scores']['all']['trained_on_zoom'][name] if name!='phone' else train['scores']['phone']['trained_on_zoom']
        for metric,value in summarize(truth,p).items():
            np.testing.assert_allclose(value,target[metric],rtol=1.e-9)
        paired[name] = {'improved':int((abs(p-truth)<abs(comparison-truth)).sum()),'n':len(truth)}
    rendered = natural_renders()
    original = [i['image'] for i in groups['original']][::5]
    new_styles = constructed_borders(set(original))
    reviewed = {'source':sha256(__file__),'checked_restoration_ledger':measured['ledger'],
                'checked_training_ledger':train['ledger'],'scores':actual,'augmented_improved':paired,
                'unmodified_metafood_renders':rendered,'extra_lossless_on_subsample':new_styles}
    reviewed['exact_reader']=verify_final(y)
    atomic_json(OUT/'independent-zoom-audit.json',reviewed)
    print(rendered,new_styles,flush=True)


if __name__=='__main__':
    run()
