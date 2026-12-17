"""Relate measurable box overlap to failures without changing the locked single-image estimator."""

from collections import Counter
import csv
from pathlib import Path

import numpy as np

from . import ecustfd_mixed_inputs as source
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

ROOT = Path('research/portionnet')
OUT = ROOT/'ecustfd-two-food-overlap-v1'
PARENT = ROOT/'ecustfd-intact-item-size-v1'


def metrics(rows):
    by = np.array([r['id'] for r in rows])
    def mean(key, weights):
        values = np.array([r[key] for r in rows])
        if weights=='dish':
            return float(np.mean([values[by==k].mean() for k in set(by)]))
        return float(values.mean())
    return {'images':len(rows),'dishes':len(set(by)),'top':sum(r['view']=='top' for r in rows),
            'correct_count':int(sum(r['count_ok'] for r in rows)),'correct_names':int(sum(r['names_ok'] for r in rows)),
            'within20':int(sum(r['volume_ape']<=20 for r in rows)),
            'volume_mape_equal_dish':mean('volume_ape','dish'),'volume_mape_equal_photo':mean('volume_ape','image'),
            'volume_mae_equal_dish':mean('volume_ae','dish'),'oracle_name_median_mape_equal_dish':mean('oracle_name_ape','dish')}


def paired(rows):
    ids=sorted(set(r['id'] for r in rows))
    diffs=[]
    for name in ids:
        a=[r for r in rows if r['id']==name]
        overlap=np.array([r['overlap_fraction'] for r in a])
        if np.ptp(overlap)<.05:
            continue
        # The maximum and minimum may have ties. Average all tied views within the same dish.
        high=[r for r in a if r['overlap_fraction']==overlap.max()]
        low=[r for r in a if r['overlap_fraction']==overlap.min()]
        stats={}
        for key in ('volume_ape','count_ok','names_ok','oracle_name_ape'):
            stats[key]=np.mean([r[key] for r in high])-np.mean([r[key] for r in low])
        diffs.append({'dish':name,'difference_in_overlap':float(np.ptp(overlap)),**stats})
    if not diffs:
        return {'dishes':0}
    arr=np.array([[r[k] for k in ('volume_ape','count_ok','names_ok','oracle_name_ape')] for r in diffs])
    draws=np.random.default_rng(20261204).integers(len(diffs),size=(20000,len(diffs)))
    return {'dishes':len(diffs),'order':['volume_ape','count_ok','names_ok','oracle_name_ape'],
        'difference_high_minus_low':arr.mean(0).tolist(),'ci95':np.quantile(arr[draws].mean(1),[.025,.975],axis=0).T.tolist(),
        'per_dish':diffs}


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    _,files,commit=source.dataset.package()
    book=source.release.labels((source.release.AUDIT/'ecustfd-density.xls').read_bytes())
    fitlocks=read_json(ROOT/'ecustfd-two-food-sum-v1'/'results.json')['setups']
    parent=read_json(PARENT/'results.json')
    results={}
    for s,j in parent['setups'].items():
        path=PARENT/(s+'-predictions.csv')
        assert sha256(path)==j['ledger']
        with path.open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f))
        oracles={}
        for fold in fitlocks[s]['protocols']:
            individuals=[book[k][0] for k in fold['fit_ids']]
            med={c:np.median([r['volume_ml'] for r in individuals if r['food_class']==c]) for c in {r['food_class'] for r in individuals}}
            fallback=np.median([r['volume_ml'] for r in individuals])
            for k in fold['scenes']:
                oracles[k]=sum(med.get(r['food_class'],fallback) for r in book[k])
        samples=[]
        missing=[]
        for row in rows:
            photo=row['photo']
            xml='Annotations/'+Path(photo).stem+'.xml'
            w,h,objects=source.release.boxes(files[xml])
            regions=[r for r in objects if r['name'] not in source.release.COINS]
            key=row['id']
            names=[r['name'] for r in regions]
            truth=[r['food_class'] for r in book[key]]
            if len(regions)!=2 or Counter(names)!=Counter(truth):
                missing.append({'path':photo,'annotated':names,'worksheet':truth})
                continue
            a,b=np.array([r['bbox_xyxy'] for r in regions])
            area=lambda box:float((box[2:]-box[:2]).prod())
            frac=float(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()/min(area(a),area(b)))
            guess=row['selected_labels'].split('|')
            v=sum(r['volume_ml'] for r in book[key])
            assert v==float(row['actual_ml'])
            error=abs(float(row['selected_ml'])-v)
            samples.append({'id':key,'photo':photo,'view':row['view'],'overlap_fraction':frac,
                 'group':'none' if frac==0 else ('under-quarter' if frac<.25 else 'quarter-or-more'),
                 'count_ok':int(len(guess)==len(truth)),'names_ok':int(Counter(guess)==Counter(truth)),
                 'volume_ape':100*error/v,'volume_ae':error,'oracle_name_ape':100*abs(oracles[key]-v)/v})
        groups={str(k):metrics([r for r in samples if r['group']==k]) for k in sorted({r['group'] for r in samples})}
        portions={k:metrics([r for r in samples if r['names_ok']==flag]) for k,flag in [('names-correct',1),('names-mismatch',0)]}
        disputed={r['path'] for r in missing}
        disputed_ids={r['id'] for r in rows if r['photo'] in disputed}
        sensitivity={}
        for label,keep in [('original',lambda r:True),('exclude_name_conflict',lambda r:r['photo'] not in disputed),
                           ('exclude_whole_disputed_dish',lambda r:r['id'] not in disputed_ids)]:
            selected=[r for r in rows if r['cohort']=='repeat' and keep(r)]
            ids=np.array([r['id'] for r in selected])
            truth=np.array([float(r['actual_ml']) for r in selected])
            forecast=np.array([float(r['selected_ml']) for r in selected])
            d=100*abs(forecast-truth)/truth
            sensitivity[label]={'photos':len(selected),'dishes':len(set(ids)),
                           'volume_mape_equal_dish':float(np.mean([d[ids==k].mean() for k in set(ids)])),
                           'both_named':sum(Counter(r['selected_labels'].split('|'))==Counter(r['expected'].split('|')) for r in selected)}
        file=OUT/(s+'-photographs.csv')
        save_csv(file,samples)
        results[s]={'groups':groups,'name_subsets':portions,'raw_annotations_not_matched':missing,'repeat_sensitivity':sensitivity,
            'paired':paired(samples),'paired_side_only':paired([r for r in samples if r['view']=='side']),'ledger':sha256(file)}
        print(s,groups,'paired',results[s]['paired']['dishes'],results[s]['paired'].get('difference_high_minus_low'),flush=True)
    atomic_json(OUT/'results.json',{'input':sha256(PARENT/'results.json'),'source':sha256(__file__),'commit':commit,
        'annotation_access':'diagnosis only, never fed to recognition or quantity model','setups':results})


if __name__=='__main__':
    run()
