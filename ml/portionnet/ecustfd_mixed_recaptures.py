"""Replay the locked two-food models on all other verified captures of the same dishes."""

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_mixed_inputs as source
from . import ecustfd_mix_composition as whole
from . import ecustfd_two_food_sum as parts
from . import ecustfd_whole_object_masks as masks
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

OUTPUT = parts.OUTPUT.parent/'ecustfd-two-food-recapture-v1'


def extra(rows):
    _, files, commit = source.dataset.package()
    _, members = source.release.author_release(source.release.AUDIT)
    by_id = {r['id']:r for r in rows}
    used = {r['path'] for r in rows}
    found = [name for name in members if name.startswith('JPEGImages/mix')]
    assert set(found).issubset(files)
    seen = set()
    def signature(name):
        img = cv2.imdecode(np.frombuffer(files[name],'u1'), cv2.IMREAD_COLOR)
        return img.shape, hashlib.sha256(img.tobytes()).hexdigest()
    for name in used:
        seen.add(signature(name))
    selected, skipped = [], []
    for path in sorted(set(found)-used):
        value = signature(path)
        if value in seen:
            skipped.append(path)
            continue
        seen.add(value)
        match = source.release.NAME.fullmatch(Path(path).stem)
        scene=match['specimen'].lower()
        row=dict(by_id[scene])
        row.update(path=path,pair=int(match['pair']),angle={'T':'top','S':'side'}[match['view'].upper()])
        # The item fields supply worksheet measurements at scoring only. The old image rectangles do not apply here.
        row['items']=[{k:v for k,v in item.items() if k!='food'} for item in row['items']]
        selected.append(row)
    return selected, {r['path']:files[r['path']] for r in selected}, {
                'commit':commit,'official_mixed_photos':len(found),'previously_used':sorted(used),'identical_rgb_skipped':skipped,
                'new_images':{r['path']:members[r['path']]['sha'] for r in selected}}


def score(rows,arms,first):
    ids=np.array([r['id'] for r in rows])
    plates=sorted(set(ids))
    draws=np.random.default_rng(3031).integers(len(plates),size=(25000,len(plates)))
    y=np.array([[r['actual_ml'],r['actual_g']] for r in rows])
    views=np.array([r['view'] for r in rows])
    results,macro={},{}
    for a in arms:
        p=np.array([[r[a+'_ml'],r[a+'_g']] for r in rows])
        err=abs(p-y)
        plate=lambda e:np.stack([e[ids==k].mean(0) for k in plates])
        means=plate(100*err/y)
        macro[a]=means
        results[a]={'mae_ml_g_equal_dish':plate(err).mean(0).tolist(),'mape_pct_equal_dish':means.mean(0).tolist(),
                   'mape_pct_equal_photo':(100*err/y).mean(0).tolist(),
                   'mape_pct_by_view_equal_dish':{v:np.mean([(100*err/y)[(ids==k)&(views==v)].mean(0) for k in plates
                               if np.any((ids==k)&(views==v))],axis=0).tolist() for v in sorted(set(views))},
                   'dishes_by_view':{v:len(set(ids[views==v])) for v in set(views)},
                   'within_20_photos':(err<=.2*y).sum(0).tolist(),
                   'mape_ci95_by_dish':np.quantile(means[draws].mean(1),[.025,.975],axis=0).T.tolist()}
    for a in arms:
        for ref in ['whole-synthetic-mixed-count','whole-synthetic-pairs','automatic-sum']:
            d=macro[a]-macro[ref]
            results[a]['vs_'+ref]={'difference_mape':d.mean(0).tolist(),'ci95':np.quantile(d[draws].mean(1),[.025,.975],axis=0).T.tolist()}
    initial={k:[] for k in plates}
    for r in first:
        y0=np.array([float(r['actual_ml']),float(r['actual_g'])])
        p0=np.array([float(r['intact-sum_ml']),float(r['intact-sum_g'])])
        initial[r['id']].append(100*abs(p0-y0)/y0)
    diff=macro['intact-sum']-np.stack([np.mean(initial[k],axis=0) for k in plates])
    results['intact-sum']['recapture_minus_first']={'difference':diff.mean(0).tolist(),
              'ci95':np.quantile(diff[draws].mean(1),[.025,.975],axis=0).T.tolist()}
    return results


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    train,first,_,_=source.load(fold_pool=True)
    held,pixels,plan=extra(first)
    rec=read_json(masks.OUTPUT/'results.json')
    prev=read_json(parts.OUTPUT/'results.json')
    assert rec['source']==sha256(masks.__file__) and rec['parent']==sha256(parts.OUTPUT/'results.json')
    assert prev['source']==sha256(parts.__file__) and prev['whole_model']==sha256(whole.__file__)
    plan.update(parent=sha256(masks.OUTPUT/'results.json'),localization=rec['source'],whole=prev['whole_model'],
           food_quantity=prev['source'],tuning_on_new_images=0,primary_metric='average per photo within each dish then equal-weight dishes',
           reuses_physical_dishes=True,configs={k:d['locks'] for k,d in rec['setups'].items()})
    atomic_json(OUTPUT/'capture-lock.json',plan)
    print('Additional verified photos',len(held),Counter(r['id'] for r in held),flush=True)
    cache=OUTPUT/'features'
    cache.mkdir(exist_ok=True)
    with patch.object(parts.vision,'OUTPUT',cache):
        new,_,_=parts.vision.encode(held,pixels)
    with patch.object(masks,'OUTPUT',OUTPUT):
        proposals=masks.bank(held,pixels)
    path=parts.OUTPUT/'features'/'patches.npz'
    assert sha256(path)==read_json(path.with_name('features.json'))['sha256']
    with np.load(path) as z:
        np.testing.assert_array_equal(z['paths'][:len(train)],[r['path'] for r in train])
        old=z['patches'][:len(train)].astype('f4')
        moments=parts.training_stats(parts.unit(old),z['boxes'][:len(train)])
    held_x=parts.unit(new)
    result={}
    for setup,locked in rec['setups'].items():
        base=prev['setups'][setup]
        records=[]
        for folds,specs in zip(locked['locks'],base['protocols'],strict=True):
            assert folds['scenes']==specs['scenes']
            fit=masks.eligible(train,set(specs['fit_ids']))
            q=[i for i,r in enumerate(held) if r['id'] in specs['scenes']]
            model=parts.fit_detector(moments,train,fit)
            gallery=model[-1]
            controls=whole.predict(np.concatenate((old[fit],new[q])),len(fit),[train[i] for i in fit],[{} for j in q])
            for t,j in enumerate(q):
                row=held[j]
                heat=parts.score_map(held_x[j],model)
                local=[k[1] for k in parts.regions(heat,model[0],specs['rule'])]
                entire=[k[0] for k in masks.choose(masks.candidates(proposals[j],heat,model[0]),folds['rule'])]
                entire=entire or local[:1]
                values={a:v[t] for a,v in controls.items()}
                for a,labels in [('intact-sum',entire),('automatic-sum',local)]:
                    values[a]=sum(gallery[k] for k in labels)
                expected=[r['label'] for r in row['items']]
                y=np.array([[r['volume_ml'],r['mass_g']] for r in row['items']]).sum(0)
                records.append({'id':row['id'],'photo':row['path'],'view':row['angle'],'pair':row['pair'],
                    'actual_ml':y[0],'actual_g':y[1],'expected':'|'.join(expected),'intact_labels':'|'.join(entire),
                    'count_correct':len(entire)==len(expected),'all_names_correct':Counter(entire)==Counter(expected),
                    **{a+'_'+u:float(v[k]) for a,v in values.items() for k,u in enumerate(('ml','g'))}})
        dest=OUTPUT/(setup+'-predictions.csv')
        save_csv(dest,records)
        with (masks.OUTPUT/(setup+'-predictions.csv')).open(encoding='utf8',newline='') as f:
            original=list(csv.DictReader(f))
        result[setup]={'ledger':sha256(dest),'scores':score(records,list(values),original),
            'photos':len(records),'dishes':len(set(r['id'] for r in records)),'correct_count':sum(r['count_correct'] for r in records),
            'correct_names':sum(r['all_names_correct'] for r in records)}
        atomic_json(OUTPUT/'results.json',{'source':sha256(__file__),'lock':sha256(OUTPUT/'capture-lock.json'),'setups':result})
        print(setup,result[setup]['scores']['intact-sum'],flush=True)


if __name__=='__main__':
    run()
