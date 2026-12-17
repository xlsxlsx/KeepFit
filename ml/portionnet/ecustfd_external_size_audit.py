"""Check individual measurements, donor eligibility and handoff between the two new-object experiments."""

from collections import Counter, defaultdict
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256
from . import prepare_ecustfd_portions as release


ROOT = Path('research/portionnet')
FRESH, FEW, COIN = [ROOT/('ecustfd-'+n+'-v1') for n in
                    ('unseen-single-cards','few-shot-measured-classes','external-coin-size')]


def rows(folder):
    p=folder/'predictions.csv'
    res=read_json(folder/'results.json')
    assert sha256(p)==res['ledger']
    with p.open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream)),res


def run():
    table=release.labels((release.AUDIT/'ecustfd-density.xls').read_bytes())
    old,_=rows(FRESH)
    old={r['id']:r for r in old if r['condition']=='original' and r['clean']=='True'}
    coin,metric=rows(COIN)
    assert {r['id'] for r in coin}==set(old) and len(coin)==11
    amounts={}
    for ident in old:
        (food,)=table[ident]
        amounts[ident]=np.array([food['volume_ml'],food['mass_g']])
    for r in coin:
        ident=r['id']
        np.testing.assert_allclose([float(r['true_ml']),float(r['true_g'])],amounts[ident])
        assert old[ident]['label']==table[ident][0]['food_class']==r['true_name']
        for u in ('ml','g'):
            assert float(old[ident]['four_'+u])==float(r['parent_'+u])
    for group,armstats in metric['metrics'].items():
        part=[r for r in coin if group=='all-clean' or (r['class_in_old_gallery']=='True')==(group=='familiar')]
        for arm,m in armstats['scores'].items():
            vals=np.array([[float(r[arm+'_'+u]) for u in ('ml','g')] for r in part])
            y=np.array([amounts[r['id']] for r in part])
            np.testing.assert_allclose(np.mean(abs(vals/y-1)*100,axis=0),m['mape_ml_g'])
    shots,summary=rows(FEW)
    eligible=sorted({r['id'] for r in shots})
    assert len(eligible)==9
    collected=defaultdict(set)
    grouped=defaultdict(list)
    for r in shots:
        ident=r['id']
        ids=r['references'].split('|')
        expected=table[ident][0]['food_class']
        k=int(r['budget'])
        by_class=defaultdict(list)
        for d in ids:
            (other,)=table[d]
            by_class[other['food_class']].append(d)
            if other['food_class']==expected:
                assert d!=ident and np.all(amounts[d]!=amounts[ident])
        assert set(by_class)=={'plum','sachima'} and all(len(v)==k for v in by_class.values())
        assert len(ids)==len(set(ids))
        ordered=tuple(sorted(ids))
        assert ordered not in collected[ident,k]
        collected[ident,k].add(ordered)
        y=amounts[ident]
        np.testing.assert_allclose([float(r['actual_ml']),float(r['actual_g'])],y)
        for arm in ('oracle','measured','parent','names'):
            vals=np.array([float(r[arm+'_'+s]) for s in ('ml','g')])
            if arm=='oracle' or (arm=='measured' and r['after_label'] in by_class):
                label=expected if arm=='oracle' else r['after_label']
                np.testing.assert_allclose(vals,np.median([amounts[d] for d in by_class[label]],axis=0))
            elif arm=='parent':
                np.testing.assert_allclose(vals,[float(old[ident]['four_'+s]) for s in ('ml','g')],atol=.001)
            grouped[ident,k,arm].append(100*abs(vals/y-1))
    for ident,k in product(eligible,(1,2)):
        def options(cls):
            return combinations([d for d in eligible if d!=ident and table[d][0]['food_class']==cls
                        and (cls!=table[ident][0]['food_class'] or np.all(amounts[d]!=amounts[ident]))],k)
        exhaustive={tuple(sorted(a+b)) for a,b in product(options('plum'),options('sachima'))}
        assert collected[ident,k]==exhaustive
    common=[d for d in eligible if collected[d,2]]
    for key,part,k in [('one_all',eligible,1),('one_common',common,1),('two_common',common,2)]:
        stats=summary['scores'][key]
        for arm in ('oracle','measured','parent','names'):
            mean=np.mean([np.mean(grouped[d,k,arm],axis=0) for d in part],axis=0)
            np.testing.assert_allclose(mean,stats[arm]['mape_ml_g'])
    audit={'source':sha256(__file__),'coin_photos':len(coin),'fresh_foods':len(old),'few_shot_subjects':eligible,
           'confirmed_all_eligible_combinations':len(shots),'two_reference_subjects':common,
           'inputs':{p.name:sha256(p/'predictions.csv') for p in (FRESH,FEW,COIN)}}
    atomic_json(FEW/'audit.json',audit)
    print(audit,flush=True)


if __name__=='__main__':
    run()
