"""Test how many independently measured mixed-training plates help recognize the held dish."""

from collections import Counter
import csv

import numpy as np

from . import ecustfd_mixed_training_gallery as extra
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

OUT=extra.OUT.parent/'ecustfd-training-dish-budget-v1'
BUDGETS=(0,1,3,6,13)
SEEDS=16


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    rows,n,first,fit,queries,train,sim,dist,by_key=extra.build()
    locked=read_json(extra.size.OUTPUT/'training-lock.json')['choices']['global-exclusion'][0]
    existing=extra.OUT/'predictions.csv'
    assert sha256(existing)==read_json(extra.OUT/'results.json')['ledger']
    with existing.open(encoding='utf8',newline='') as f:
        prior={r['photo']:r for r in csv.DictReader(f)}
    ids=sorted({rows[i]['id'] for i,_ in queries})
    train_ids={train[i]['id']:train[i] for i in fit}
    fallback=np.median([[r['volume_ml'],r['mass_g']] for r in train_ids.values()],axis=0)
    old=extra.size.gallery(train,fit)
    by_dish={}
    for held in ids:
        blocked=next(r['items'] for r in rows[n:n+first] if r['id']==held)
        available=[i for i in range(n,len(train)) if train[i]['scene']!=held and not any(
            train[i]['label']==it['label'] and (train[i]['mass_g']==it['mass_g'] or train[i]['volume_ml']==it['volume_ml']) for it in blocked)]
        plates=sorted(set(train[i]['scene'] for i in available))
        assert len(plates)==13
        group=[(i,objs) for i,objs in queries if rows[i]['id']==held]
        q_regions=[(k,label) for i,objs in group for label,k in objs if k is not None]
        # Evaluate every mixture with the same frozen crop descriptors and size model.
        regions=[by_key[k] for k,_ in q_regions]
        original=[label for _,label in q_regions]
        class_counts=Counter(r['label'] for r in train_ids.values())
        extra_objects={p:{train[i]['id']:train[i]['label'] for i in available if train[i]['scene']==p} for p in plates}
        answers={}
        def evaluate(picks):
            key=tuple(sorted(picks))
            if key in answers:
                return answers[key]
            selected=[*fit,*[i for i in available if train[i]['scene'] in picks]]
            cats,v=extra.crop.vote(sim,train,selected,regions)
            classified=iter(extra.crop.named(cats,v,original)[locked['recognition']])
            outcomes=[]
            for i,objs in group:
                ref=prior[rows[i]['path']]
                names=[]
                vals=[]
                for default,mask in objs:
                    c=str(next(classified)) if mask is not None else default
                    names.append(c)
                    if c not in old:
                        vals.append(fallback)
                        continue
                    a=extra.size.alternatives(by_key.get(mask),c,old,dist)
                    vals.append(np.array([a['baseline'][t]+s*(a[method][t]-a['baseline'][t]) for t,(method,s) in enumerate(locked['size_rule_ml_g'])]))
                total=np.sum(vals,axis=0)
                if len(picks) in (0,13):
                    column='baseline' if len(picks)==0 else 'more-names'
                    np.testing.assert_allclose(total,[float(ref[column+'_ml']),float(ref[column+'_g'])],atol=1.e-6)
                    assert '|'.join(names)==ref[column+'_labels']
                truth=float(ref['actual_ml'])
                outcomes.append((ref['cohort'],100*abs(total[0]-truth)/truth,Counter(names)==Counter(ref['expected'].split('|'))))
            assert next(classified,None) is None
            result={tag:np.array([[e,flag] for c,e,flag in outcomes if c==tag]).mean(0) for tag in ('first','repeat')}
            answers[key]=result
            return result
        for seed in range(SEEDS):
            rng=np.random.default_rng(4591+seed)
            order=rng.permutation(plates).tolist()
            counts=class_counts.copy()
            rare=[]
            for _ in plates:
                # Pick the plate that contributes most to classes least represented among the training individuals.
                chosen=max((p for p in order if p not in rare),key=lambda p:sum(1/(1+counts[c]) for c in extra_objects[p].values()))
                counts.update(extra_objects[chosen].values())
                rare.append(chosen)
            for scheme,sequence in [('random',order),('rare-first',rare)]:
                for b in BUDGETS:
                    for cohort,a in evaluate(sequence[:b]).items():
                        by_dish[held,seed,scheme,b,cohort]=a
    records=[]
    for (held,seed,scheme,b,cohort),v in by_dish.items():
        records.append({'held':held,'seed':seed,'scheme':scheme,'donor_plates':b,'cohort':cohort,
                        'volume_mape':v[0],'all_names_correct_fraction':v[1]})
    dest=OUT/'plate-level.csv'
    save_csv(dest,records)
    metrics={}
    draws=np.random.default_rng(1772).integers(len(ids),size=(20000,len(ids)))
    for cohort in ('first','repeat'):
        metrics[cohort]={}
        for scheme in ('random','rare-first'):
            summary={}
            for b in BUDGETS:
                cube=np.array([[by_dish[held,s,scheme,b,cohort] for s in range(SEEDS)] for held in ids])
                value=cube.mean(1)
                other=np.array([[by_dish[held,s,'random',b,cohort] for s in range(SEEDS)] for held in ids]).mean(1)
                baseline=np.array([by_dish[held,0,'random',0,cohort] for held in ids])
                summary[str(b)]={'mean_mape_name_fraction':value.mean(0).tolist(),
                        'across_draws_volume_range':[float(cube.mean(0)[:,0].min()),float(cube.mean(0)[:,0].max())],
                        'mape_change_vs_zero_ci95':np.quantile((value-baseline)[draws].mean(1)[:,0],[.025,.975]).tolist(),
                        'mape_change_vs_random_ci95':np.quantile((value-other)[draws].mean(1)[:,0],[.025,.975]).tolist()}
            metrics[cohort][scheme]=summary
    atomic_json(OUT/'results.json',{'source':sha256(__file__),'input':sha256(existing),'ledger':sha256(dest),'seeds':SEEDS,'results':metrics})
    print({c:{s:[round(m[str(b)]['mean_mape_name_fraction'][0],2) for b in BUDGETS] for s,m in d.items()} for c,d in metrics.items()})


if __name__=='__main__':
    run()
