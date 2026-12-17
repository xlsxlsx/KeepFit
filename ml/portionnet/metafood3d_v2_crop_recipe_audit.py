"""Audit crop-recipe scores against original objects and recover the cost of incorrect recipe matches."""

from collections import Counter
import csv
import numpy as np

from . import metafood3d_v2_crop_recipe_size as study
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


def run():
    out=study.OUT
    lock=read_json(out/'training-lock.json')
    outcomes=read_json(out/'results.json')
    model=study.model
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    with (study.large.OUTPUT/'confirmed-predictions.csv').open(encoding='utf8',newline='') as f:
        parent=list(csv.DictReader(f))
    assert len(parent)==1020
    base=np.array([[float(r['volume_ml']),float(r['energy_kcal'])] for r in parent])
    truth=np.array([[float(r['true_volume_ml']),float(r['true_energy_kcal'])] for r in parent])
    scale=data.targets[data.train].mean(0)
    np.testing.assert_array_equal(data.targets[np.repeat(data.val,20)],truth)
    for mode in ('confirmed','forced'):
        src=out/(mode+'-predictions.csv')
        with src.open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f))
        assert [r['rgb_member'] for r in rows]==[r['rgb_member'] for r in parent]
        p=np.array([[float(r['volume_ml']),float(r['energy_kcal'])] for r in rows])
        stats=outcomes['outcomes'][lock['choice']+'/matched-angle/'+mode]
        assert sha256(src)==stats['ledger']
        err=abs(p-truth).mean(0)
        np.testing.assert_allclose(err,[stats['metrics']['volume_mae_ml'],stats['metrics']['energy_mae_kcal']])
        np.testing.assert_allclose((err/scale).mean(),stats['metrics']['selection_score'],rtol=1.e-6)
        if mode=='confirmed':
            np.testing.assert_array_equal(p,base)
    feat,area=study.feature_bank(data,bank)
    _,pred,_,ok,raw=study.predict(data,bank,feat,area,data.train,data.val,lock['choice'],base)
    _,codes,_=model.gallery.gallery.prior.prior.workbook(data,data.val)
    actual=np.repeat(codes,20).astype(str)
    named=np.array([bank['codes'][c] if c>=0 else '' for c in pred])
    correct=actual==named
    np.testing.assert_allclose(correct.mean(),outcomes['accuracy'][lock['choice']]['exact'])
    records=[]
    for i,r in enumerate(parent):
        records.append({'rgb_member':r['rgb_member'],'specimen':r['object_id'],'actual_code':actual[i],
            'predicted_code':named[i],'eligible':bool(ok[i]),'actual_ml':truth[i,0],'actual_kcal':truth[i,1],
            **{k+'_'+u:float(a[i,t]) for k,a in {'parent':base,**raw}.items() for t,u in enumerate(('ml','kcal'))}})
    save_csv(out/'reference-comparisons.csv',records)
    result={}
    for label,select in [('correct_eligible',ok&correct),('wrong_eligible',ok&~correct),('all_eligible',ok)]:
        result[label]={'photos':int(select.sum()),'foods':len(Counter(r['object_id'] for i,r in enumerate(parent) if select[i])),
              'mae':{k:abs(v[select]-truth[select]).mean(0).tolist() for k,v in {'parent':base,**raw}.items()}}
    atomic_json(out/'verification.json',{'lock':outcomes['lock'],'source':sha256(__file__),'by_group':result,
            'identical_confirmed_photos':len(parent),'reference_rows':sha256(out/'reference-comparisons.csv')})
    print(result)


if __name__=='__main__':
    run()
