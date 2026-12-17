"""Decompose the change in prediction when the same dish is digitally obscured."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from . import prepare_ecustfd_portions as release
from .common import atomic_json, read_json, sha256

ROOT=Path('research/portionnet')
SRC=ROOT/'ecustfd-controlled-occlusion-v1'
OUT=ROOT/'ecustfd-occlusion-error-parts-v1'


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    ledger=SRC/'predictions.csv'
    assert sha256(ledger)==read_json(SRC/'results.json')['ledger']
    with ledger.open(encoding='utf8',newline='') as f:
        records=list(csv.DictReader(f))
    book=release.labels((release.AUDIT/'ecustfd-density.xls').read_bytes())
    splits=read_json(ROOT/'ecustfd-two-food-sum-v1'/'results.json')['setups']['per-dish-exclusion']['protocols']
    typical={}
    for fold in splits:
        fit=[book[k][0] for k in fold['fit_ids']]
        med={c:np.median([[r['volume_ml'],r['mass_g']] for r in fit if r['food_class']==c],axis=0)
               for c in {r['food_class'] for r in fit}}
        for s in fold['scenes']:
            typical[s]=med
    sources={r['photo']:r for r in records if r['condition']=='original'}
    assert len(sources)==28
    def terms(row):
        pred=np.array([float(row['prediction_ml']),float(row['prediction_g'])])
        names=row['guessed'].split('|')
        assert all(names)
        med=typical[row['id']]
        mean=np.mean([med[k] for k in names],axis=0)
        return len(names),mean,pred-len(names)*mean,pred
    result={}
    raw=[]
    for arm in sorted({r['condition'] for r in records}):
        rows=[r for r in records if r['condition']==arm]
        by=sorted({r['id'] for r in rows})
        draws=np.random.default_rng(6204).integers(len(by),size=(20000,len(by)))
        errors={}
        contributions=[]
        counts=Counter()
        for row in rows:
            ref=sources[row['photo']]
            n0,a0,r0,p0=terms(ref)
            n,a,r,p=terms(row)
            delta_count=(n-n0)*(a+a0)/2
            delta_type=(a-a0)*(n+n0)/2
            delta_resid=r-r0
            np.testing.assert_allclose(p-p0,delta_count+delta_type+delta_resid,atol=1.e-10)
            y=np.sum([[v['volume_ml'],v['mass_g']] for v in book[row['id']]],axis=0)
            np.testing.assert_allclose(y,[float(row['volume_ml']),float(row['mass_g'])])
            labels_changed=Counter(row['guessed'].split('|'))!=Counter(ref['guessed'].split('|'))
            counts['same_list']+=not labels_changed
            counts['count_changed']+=n!=n0
            counts['same_count_but_different_names']+=n==n0 and labels_changed
            counts['more']+=n>n0
            counts['less']+=n<n0
            predictions={'occluded':p,'restore_count_only':n0*a+r,'restore_average_item_only':n*a0+r,
              'restore_names_and_count':n0*a0+r,'restore_individual_size_adjustment_only':n*a+r0,'original':p0}
            for k,forecast in predictions.items():
                errors.setdefault(k,[]).append(abs(forecast-y)*100/y)
            contributions.append([delta_count,delta_type,delta_resid,p-p0])
            raw.append({'dish':row['id'],'photo':row['photo'],'condition':arm,'count_difference':n-n0,
                        'signed_change_from_count_ml_g':delta_count.tolist(),'signed_change_from_names_ml_g':delta_type.tolist(),
                        'signed_change_from_size_ml_g':delta_resid.tolist()})
        agg=lambda vals:np.stack([np.mean([v for row,v in zip(rows,vals) if row['id']==d],axis=0) for d in by])
        mean_abs=abs(np.array(contributions)).mean(0)
        samples={k:agg(v) for k,v in errors.items()}
        summary={}
        for k,v in samples.items():
            dif=v-samples['occluded']
            summary[k]={'mape_ml_g':v.mean(0).tolist(),'difference_vs_occluded':dif.mean(0).tolist(),
                           'paired_ci95':np.quantile(dif[draws].mean(1),[.025,.975],axis=0).T.tolist()}
        result[arm]={'list_changes':dict(counts),'mean_absolute_reading_shift_ml_g':{
             k:v.tolist() for k,v in zip(('count','average_item','individual_size','full'),mean_abs)},
             'diagnostic_replays':summary}
    atomic_json(OUT/'image-changes.json',raw)
    atomic_json(OUT/'results.json',{'source':sha256(__file__),'ledger':sha256(ledger),'conditions':result})
    for arm in ('food20','food40','background40'):
        print(arm,result[arm]['list_changes'],{k:round(v['mape_ml_g'][0],2) for k,v in result[arm]['diagnostic_replays'].items()},
              result[arm]['mean_absolute_reading_shift_ml_g'])


if __name__=='__main__':
    run()
