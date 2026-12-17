"""Verify food-mask volume outputs and decide from training-only predictions when to trust the mask."""

import csv
from pathlib import Path

import numpy as np

from . import prepare_ecustfd_portions as release
from .common import atomic_json, read_json, sha256


OUT = Path('research/portionnet/ecustfd-food-outline-ruler-v1')
ARMS = ('coarse', 'mask-box', 'mask-area', 'mask-axes')


def load_rows(file):
    with file.open(encoding='utf8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r['photo'] for r in rows})
    return rows


def assess(rows, truth, cut, strength, require_region=True):
    base = np.array([float(r['coarse_ml']) for r in rows])
    three = np.array([[float(r[m+'_ml']) for m in ARMS[1:]] for r in rows])
    # All three are model outputs from the same single RGB and the same coarse scale marker.
    accept = three.max(1)/three.min(1) <= cut
    if require_region:
        accept &= np.array([int(r['regions'])==1 for r in rows])
    pred = np.where(accept, base+strength*(three[:,1]-base),base)
    ids = np.array([r['id'] for r in rows])
    err = 100*abs(pred/truth-1)
    ref = 100*abs(base/truth-1)
    return ids, err, ref, pred


def summarize(ids, err, ref):
    unique = sorted(set(ids))
    score = np.array([err[ids==i].mean() for i in unique])
    gain = np.array([(ref[ids==i]-err[ids==i]).mean() for i in unique])
    rng = np.random.default_rng(50815)
    draws = rng.integers(len(unique),size=(30000,len(unique)))
    return {'objects':len(unique),'photos':len(ids),'mape':float(score.mean()),'improvement':float(gain.mean()),
            'gain_interval':np.quantile(gain[draws].mean(1),[.025,.975]).tolist(),
            'better_equal_worse':[int((gain>1e-8).sum()),int((abs(gain)<=1e-8).sum()),int((gain< -1e-8).sum())]}


def verify_inputs(rows, measures, published, checks):
    ids = np.array([r['id'] for r in rows])
    units = np.array([[measures[i]['volume_ml'],measures[i]['mass_g']] for i in ids])
    np.testing.assert_array_equal(units,[[float(r['true_ml']),float(r['true_g'])] for r in rows])
    for arm in ARMS:
        pred = np.array([[float(r[arm+'_ml']),float(r[arm+'_g'])] for r in rows])
        loss = 100*abs(pred/units-1)
        by = np.stack([loss[ids==i].mean(0) for i in sorted(set(ids))])
        np.testing.assert_allclose(by.mean(0),published['methods'][arm]['mape_ml_g'])
        np.testing.assert_array_equal((loss<=20).sum(0),published['methods'][arm]['within20'])
        for i,v in zip(sorted(set(ids)),by,strict=True):
            np.testing.assert_allclose(v,published['methods'][arm]['per_specimen'][i])
    for r in rows:
        if checks:
            np.testing.assert_allclose(float(r['coarse_ml']),checks[r['photo']],rtol=0,atol=.001)
    return units[:,0]


def run():
    original = read_json(OUT/'results.json')
    lock = read_json(OUT/'training-lock.json')
    assert original['lock']==sha256(OUT/'training-lock.json') and lock['protocol']==sha256(OUT/'protocol.json')
    assert lock['training-oof']==sha256(OUT/'training-oof.csv')
    measures = {i:v[0] for i,v in release.labels((release.AUDIT/'ecustfd-density.xls').read_bytes()).items() if len(v)==1}
    tr = load_rows(OUT/'training-oof.csv')
    y = verify_inputs(tr, measures, lock['training'], {})
    # Compare a narrow to a broad spread of volume guesses, with a half step as a second control.
    # The default leaves the volume untouched and wins ties. Amounts and food names never gate a test photo.
    options = [(1.,0.)] + [(cut,step) for cut in (1.10,1.25,1.5,2.,1.e9) for step in (.5,1.)]
    tr_scores = []
    for cut,step in options:
        ids,err,ref,pred = assess(tr,y,cut,step)
        record = summarize(ids,err,ref)
        record.update(cut=cut,step=step,changed=int(sum(abs(p-float(r['coarse_ml']))>1e-8 for p,r in zip(pred,tr))))
        tr_scores.append(record)
    chosen = min(tr_scores,key=lambda r:r['mape'])
    atomic_json(OUT/'agreement-lock.json',{'source':sha256(__file__),'training_rows':sha256(OUT/'training-oof.csv'),
        'minimum_mape':chosen, 'trials':tr_scores,'rule':'single detected region and ratio of largest to smallest of the 3 mask volume estimates within cutoff'})
    training_ids = {r['id'] for r in tr}
    assert training_ids==set(read_json(OUT/'protocol.json')['train']) and len(training_ids)==94
    big_cut = float(np.quantile([measures[i]['volume_ml'] for i in sorted(training_ids)],.75))
    evidence = {}
    for group,reference,field in [('old40','ecustfd-coin-edge-refinement-v1/old-held.csv','raw_ml'),
                                  ('new11','ecustfd-external-coin-size-v1/predictions.csv','all-type-ruler_ml')]:
        ref_file = OUT.parent/reference
        source = load_rows(ref_file)
        keyed = {r['photo']:float(r[field]) for r in source}
        file = OUT/(group+'-predictions.csv')
        assert sha256(file)==original['scores'][group]['ledger']
        rs = load_rows(file)
        assert not training_ids.intersection(r['id'] for r in rs)
        t = verify_inputs(rs,measures,original['scores'][group],keyed)
        comparisons={}
        output_rows=[{k:r[k] for k in ('id','photo','regions','true_ml','coarse_ml','mask-area_ml')} for r in rs]
        for key,cut,require in [('both',chosen['cut'],True),('region_only',1.e9,True),('agreement_only',chosen['cut'],False)]:
            ids,e,ref,pred=assess(rs,t,cut,chosen['step'],require)
            result=summarize(ids,e,ref)
            result['changes']=int(sum(abs(p-float(r['coarse_ml']))>1e-8 for p,r in zip(pred,rs)))
            comparisons[key]=result
            for out,value in zip(output_rows,pred,strict=True):
                out[key+'_ml']=float(value)
        dest=OUT/(group+'-agreement.csv')
        with dest.open('w',newline='',encoding='utf8') as sink:
            writer=csv.DictWriter(sink,fieldnames=list(output_rows[0]))
            writer.writeheader()
            writer.writerows(output_rows)
        raw_mask=np.array([float(r['mask-area_ml']) for r in rs])
        e=100*abs(raw_mask/t-1)
        targets=np.array([measures[i]['food_class'] for i in ids])
        slicers={**{k:targets==k for k in sorted(set(targets))}, 'large_train_quartile':t>=big_cut,'below_large':t<big_cut}
        cuts={k:summarize(ids[m],e[m],ref[m]) for k,m in slicers.items() if m.any()}
        evidence[group]={'ledger':sha256(file),'reference':sha256(ref_file),'agreement_ledger':sha256(dest),
                         'auto_agreement':comparisons['both'],'controls':comparisons,
                         'area':summarize(ids,e,ref),'actual_class_and_size_for_scoring':cuts}
    atomic_json(OUT/'audit.json',{'agreement_lock':sha256(OUT/'agreement-lock.json'),'large_threshold_ml':big_cut,'groups':evidence})
    print(chosen,flush=True)
    for name,data in evidence.items():
        print(name,data['area'],data['auto_agreement'],flush=True)
        print({k:[r['objects'],round(r['mape'],3),round(r['improvement'],3)] for k,r in data['actual_class_and_size_for_scoring'].items()},flush=True)


if __name__=='__main__':
    run()
