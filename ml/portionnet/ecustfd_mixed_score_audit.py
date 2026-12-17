"""Rebuild dish totals from the author's measurements and bootstrap paired errors by dish."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from . import prepare_ecustfd_portions as release
from .common import atomic_json, read_json, sha256


def audit():
    main=Path('research/portionnet/ecustfd-two-food-sum-v1')
    intact=main.parent/'ecustfd-whole-object-masks-v1'
    parents=read_json(main/'results.json')['setups']
    external=read_json(intact/'results.json')['setups'] if (intact/'results.json').is_file() else {}
    workbook=(release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert release.git_hash(workbook)==release.author_release(release.AUDIT)[1]['density.xls']['sha']
    table=release.labels(workbook)
    ids=sorted(k for k,v in table.items() if len(v)==2)
    draws=np.random.default_rng(319).integers(len(ids),size=(30000,len(ids)))
    output={}
    for key,details in parents.items():
        path=main/(key+'-predictions.csv')
        assert sha256(path)==details['ledger']
        with path.open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f))
        for fold in details['protocols']:
            for k in fold['fit_ids']:
                single=table[k]
                assert len(single)==1
                s=single[0]
                for scene in fold['scenes']:
                    for item in table[scene]:
                        assert s['food_class']!=item['food_class'] or (s['mass_g']!=item['mass_g'] and s['volume_ml']!=item['volume_ml'])
        arms=dict(details['results'])
        if key in external:
            alternate=intact/(key+'-predictions.csv')
            assert sha256(alternate)==external[key]['ledger']
            with alternate.open(encoding='utf8',newline='') as f:
                add={r['photo']:r for r in csv.DictReader(f)}
            for r in rows:
                other=add.pop(r['photo'])
                assert r['id']==other['id'] and r['actual_g']==other['actual_g']
                r.update({k:v for k,v in other.items() if k.startswith('intact-sum')})
            assert not add
            arms['intact-sum']=external[key]['result']
        rows.sort(key=lambda r:(r['id'],r['view']))
        assert sorted(Counter(r['id'] for r in rows).items())==[(k,2) for k in ids]
        y=np.array([[sum(i[u] for i in table[r['id']]) for u in ('volume_ml','mass_g')] for r in rows])
        np.testing.assert_allclose(y,[[float(r['actual_ml']),float(r['actual_g'])] for r in rows])
        errors={}
        for name,metric in arms.items():
            p=np.array([[float(r[name+'_'+u]) for u in ('ml','g')] for r in rows])
            diff=abs(p-y)
            np.testing.assert_allclose(diff.mean(0),metric['all']['mae_ml_g'])
            np.testing.assert_allclose(100*diff.sum(0)/y.sum(0),metric['all']['wape_pct'])
            errors[name]=(100*diff/y).reshape(len(ids),2,2).mean(1)
            np.testing.assert_allclose(errors[name].mean(0),metric['all']['mape_pct'])
        comparisons={}
        for name,err in errors.items():
            result={'mape_dish_bootstrap_95':np.quantile(err[draws].mean(1),[.025,.975],axis=0).T.tolist()}
            for ref in ('automatic-sum','whole-synthetic-mixed-count','whole-synthetic-pairs'):
                delta=err-errors[ref]
                result['vs_'+ref]={'paired_dish_mape_change':delta.mean(0).tolist(),
                    'paired_dish_95':np.quantile(delta[draws].mean(1),[.025,.975],axis=0).T.tolist(),
                    'improved_tied_worse_volume':[int((delta[:,0]<-1.e-9).sum()),int((abs(delta[:,0])<=1.e-9).sum()),
                        int((delta[:,0]>1.e-9).sum())]}
            comparisons[name]=result
        output[key]=comparisons
    atomic_json(main/'score-audit.json',{'source':sha256(__file__),'scenes':ids,'n_resamples':len(draws),
            'unit':'paired top and side per measured two-food scene','setups':output})
    print({k:{a:v['mape_dish_bootstrap_95'][0] for a,v in m.items()} for k,m in output.items()})


if __name__=='__main__':
    audit()
