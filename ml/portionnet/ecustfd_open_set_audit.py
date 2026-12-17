"""Reconstruct the two references and the mixing rule without the open-set predictor, then check archived scores."""

import csv
import numpy as np

from . import ecustfd_semantic_ruler as known
from .common import atomic_json,read_json,sha256


OUTPUT=known.OUTPUT.parent/'ecustfd-open-set-portions-v1'


def run():
    parent=known.dataset.OUTPUT
    design=read_json(OUTPUT/'protocol.json')
    target=read_json(OUTPUT/'results.json')
    signed=read_json(parent/'results.json')
    assert sha256(OUTPUT/'protocol.json')==target['design']
    assert sha256(OUTPUT/'single-photo-predictions.csv')==target['ledger']
    assert sha256(parent/'rgb-features.npz')==design['features']
    assert sha256(parent/'predictions.csv')==signed['ledger']
    with (OUTPUT/'single-photo-predictions.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    with (parent/'predictions.csv').open(encoding='utf-8',newline='') as f:
        gold=list(csv.DictReader(f))
    cls=np.asarray([r['label'] for r in csv.DictReader((known.OUTPUT/'held-predictions.csv').read_text(encoding='utf-8').splitlines())])
    with np.load(parent/'rgb-features.npz') as z:
        x=z['visual'].astype(np.float64)
        assert z['names'].tolist()==[r['photo'] for r in gold]
    keys={r['photo']:i for i,r in enumerate(gold)}
    specimens=np.asarray([r['food'] for r in gold])
    y=np.array([[float(r['actual_ml']),float(r['actual_g'])] for r in gold])
    discrepancies=[]
    for fold in design['folds']:
        selected=[r for r in rows if r['held_type']==fold['missing']]
        f=np.flatnonzero(np.isin(specimens,fold['train']))
        q=np.array([keys[r['image']] for r in selected])
        assert not set(fold['train'])&set(fold['queries'])
        assert not set(fold['train'])&set(specimens[q]) and fold['missing'] not in cls[f]
        direct=known.dataset.regress(x,f,q,np.sqrt(y[f]),2.7).clip(0.)**2
        c=known.recognizer(x,f,q,cls)
        np.testing.assert_array_equal(c,[r['nearest_type'] for r in selected])
        names=set(cls[f])
        med={k:np.median(y[f][cls[f]==k],axis=0) for k in names}
        residual=np.log(y[f]/np.stack([med[k] for k in cls[f]]))
        frequent=np.stack([med[k] for k in c])*np.exp(known.dataset.regress(x,f,q,residual,2.7).clip(-.55,.55))
        np.testing.assert_array_equal(~np.isin(cls[q],list(names)),[r['actual_unknown']=='True' for r in selected])
        flag=np.asarray([float(r['p_unknown'])>=.5 for r in selected])
        routed=np.where(flag[:,None],direct,frequent)
        for method,repeated in [('always-class',frequent),('always-direct',direct),('hard-route',routed)]:
            saved=np.array([[float(r[method+'_'+u]) for u in ('ml','g')] for r in selected])
            np.testing.assert_allclose(saved,repeated,rtol=1.e-7,atol=1.e-7)
            discrepancies.append(float(abs(saved-repeated).max()))
    thirds={}
    for status,group in [('True','novel'),('False','familiar')]:
        part=[r for r in rows if r['actual_unknown']==status]
        ids=[keys[r['image']] for r in part]
        np.testing.assert_array_equal(np.sort(ids),np.arange(len(y)))
        p=np.array([[float(r['hard-route_'+u]) for u in ('ml','g')] for r in part])
        np.testing.assert_allclose(abs(p-y[ids]).mean(0),target['outcomes'][group]['hard-route']['mae_ml_g'])
        thirds[group]={'photos':len(part),'distinct_foods':len(set(specimens[ids])),'mean_difference_ml_g':abs(p-y[ids]).mean(0).tolist()}
    atomic_json(OUTPUT/'verification.json',{'source':sha256(__file__),'reference':signed['ledger'],'prediction_hash':target['ledger'],
               'repeated_models':['always-class','always-direct','hard-route'],'held_galleries':len(design['folds']),
               'largest_disagreement_ml_or_g':max(discrepancies),'verified':thirds})
    print(thirds,'maximum difference',max(discrepancies),flush=True)


if __name__=='__main__':
    run()
