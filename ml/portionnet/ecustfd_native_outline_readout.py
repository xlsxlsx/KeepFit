"""Replace occupied-grid area with original SAM pixel count, keeping the same food and same coin."""

from collections import defaultdict
import csv

import cv2
import numpy as np

from . import ecustfd_native_sam_areas as native
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

opp,OUT=native.opposite,native.OUT
outline,ruler,joint=opp.outline,opp.ruler,opp.joint
objects=outline.objects


def load_rows(folder, ledger):
    with (folder/ledger).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def rows_and_models():
    old,held,images,_=ruler.data.load(fold_pool=True)
    expected,raw,boxes,sizes=outline.old.arrays(ruler.mixture.OUTPUT/'features')
    assert expected==[r['path'] for r in old+held]
    masks=opp.ext.crop.mask_bank(objects.OUTPUT,old+held,images)
    train_ids=set(read_json(outline.old.OUT/'protocol.json')['eligible_train'])
    tr=[i for i,r in enumerate(old) if r['id'] in train_ids]
    old_test=[i for i,r in enumerate(old) if r['id'] not in train_ids]
    indices=tr+old_test
    photos,new_imgs=opp.images_and_rows(read_json(opp.OUT/'protocol.json')['views'])
    names,p,_,dim=outline.old.arrays(opp.OUT/'features')
    assert names==[r['path'] for r in photos]
    new=read_json(opp.OUT/'rgb-proposals.json')
    assert names==new['plan']['names']
    for path,blob in zip(names,new['plan']['blobs'],strict=True):
        assert opp.ext.release.git_hash(new_imgs[path])==blob
    setup=read_json(opp.OUT/'protocol.json')['views']
    oldrows=[old[i] for i in indices]
    for row,spec in zip(photos,setup,strict=True):
        row['which']=spec['which']
    rows=oldrows+photos
    img=np.concatenate([raw[indices],p])
    w_h=np.concatenate([sizes[indices],dim])
    pix,gram,signal=ruler.vision.landmarks(raw[tr],boxes[tr])
    pos=pix[0,:,-6:]
    bank=np.concatenate([img,np.broadcast_to(pos,(len(img),*pos.shape))],axis=2),gram,signal
    stats=outline.parts.training_stats(outline.parts.unit(raw[tr]),boxes[tr])
    masks=[masks[i] for i in indices]+[objects.unpack(v) for v in new['masks']]
    y=np.array([r['volume_ml'] for r in oldrows]+[1.]*len(photos))
    ranges=(np.arange(len(tr)),np.arange(len(tr),len(oldrows)),np.arange(len(oldrows),len(rows)))
    return rows,outline.parts.unit(img),w_h,bank,stats,masks,y,ranges


def evaluate(data, fit, test, areas, weights):
    rows,x,dims,bank,stats,masks,y,_=data
    order=np.r_[fit,test]
    base=ruler.vision.detect(bank,fit,order)
    original=outline.old.shared.physical_measure(base,dims[order])[:,0]
    inputs=np.tile(original[:,None],(1,len(weights)))
    model=outline.parts.fit_detector(stats,rows,fit)
    rule,_=objects.train_rule(rows,fit,x,stats,masks)
    geometry={}
    for seq,i in enumerate(order):
        heat=outline.parts.score_map(x[i],model)
        found=objects.choose(objects.candidates(masks[i],heat,model[0]),rule)
        dia=float((((base[seq,1,2:]-base[seq,1,:2])*dims[i]).max()))
        path=rows[i]['path']
        info={'id':rows[i]['id'],'photo':path,'regions':len(found),'coin_px':dia,'cells':0,'grid_area_px':0.,'native_area_px':0}
        if len(found)==1:
            mask=found[0][1]
            n=int(mask.sum())
            a=float(n*np.prod(dims[i])/objects.GRID**2)
            b=areas[path][np.packbits(mask).tobytes().hex()]
            for j,weight in enumerate(weights):
                area=(1-weight)*a+weight*b
                inputs[seq,j]=np.log(area**1.5*(25/dia)**3/1000)
            info.update(cells=n,grid_area_px=a,native_area_px=b)
        geometry[i]=info
    f,q=np.arange(len(fit)),np.arange(len(fit),len(order))
    ret=[geometry[i] for i in test]
    for j,weight in enumerate(weights):
        pred=np.exp(ruler.data.dataset.regress(inputs[:,j:j+1],f,q,np.log(y[fit,None]),.6).clip(np.log(1.),np.log(3000.)))[:,0]
        for r,v in zip(ret,pred,strict=True):
            r['area_ml_'+str(weight)]=float(v)
    return ret


def merge(records, frozen, weights):
    for r in records:
        base,coin,area,total,target,regions=frozen[r['photo']]
        assert r['regions']==regions
        np.testing.assert_allclose(r['area_ml_0.0'],area,atol=.001,rtol=0)
        for weight in weights:
            r['joint_ml_'+str(weight)]=coin*r['area_ml_'+str(weight)]/base if regions==1 else coin
        np.testing.assert_allclose(r['joint_ml_0.0'],total,atol=.001,rtol=0)
        r.update(previous_ml=total,true_ml=target,coin_correction_ml=coin-base)
    return records


def summarize(records,w,folds=()):
    ids=np.array([r['id'] for r in records])
    food=sorted(set(ids))
    y=np.array([r['true_ml'] for r in records])
    v=np.array([r['joint_ml_'+str(w)] for r in records])
    base=np.array([r['previous_ml'] for r in records])
    error=100*abs(v/y-1)
    change=100*(abs(base-y)-abs(v-y))/y
    gain=np.array([change[ids==i].mean() for i in food])
    draws=np.random.default_rng(50433).integers(len(food),size=(20000,len(food)))
    return {'mape':float(np.mean([error[ids==d].mean() for d in food])),
            'gain':float(gain.mean()),'gain_ci95':np.quantile(gain[draws].mean(1),[.025,.975]).tolist(),
            'omit_best_gain':float(np.sort(gain)[:-1].mean()),'n':len(records),'foods':len(food),
            'fold_gains':[float(gain[np.isin(food,held)].mean()) for held in folds],
            'within20':int((error<=20).sum())}


def run():
    cv2.setNumThreads(1)
    area_file=OUT/'native-areas.json'
    areas=read_json(area_file)
    assert areas['source']==sha256(native.__file__)
    weight=(0.,.5,1.)
    atomic_json(OUT/'protocol.json',{'source':sha256(__file__),'native_areas':sha256(area_file),'fractions':weight,
                 'training':'choose raw pixel fraction by 94-specimen out-of-fold MAE percent; require 3/4 folds to improve and benefit with most-improved specimen dropped; fallback 0',
                 'fixed_models':[sha256(p/'training-lock.json') for p in (joint.OUT,outline.OUT)],
                 'coin':'coarse coin and confidence-gated frozen proportion adjustment as previously; no food mask -> retain prior output',
                 'native_proposals':'exact same bitmasks and predicted quality as every frozen grid proposal; use full-image pixel count of highest-quality representative'})
    data=rows_and_models()
    rows,_,_,_,_,_,_,(training,oldtest,newtest)=data
    edge_lock=read_json(joint.COIN/'training-lock.json')
    food_lock=read_json(joint.FOOD/'training-lock.json')
    gate=read_json(joint.COIN/'readout-lock.json')['selected']
    controls=joint.align(joint.load(joint.FOOD/'training-oof.csv',food_lock['training-oof']),
                         joint.load(joint.COIN/'training-oof.csv',edge_lock['ledger']),*gate)
    selected=read_json(joint.OUT/'training-lock.json')['selected']
    gold={r['photo']:(r['base_ml'],r['coin_ml'],r['area_ml'],v,r['ml'],r['automatic_regions'])
          for r,v in zip(controls,joint.joined(controls,selected),strict=True)}
    oof=[]
    for tr,va in ruler.folds(rows,training):
        assert not {rows[i]['id'] for i in tr}&{rows[i]['id'] for i in va}
        oof.extend(merge(evaluate(data,tr,va,areas['areas_px'],weight),gold,weight))
    trials={str(w):summarize(oof,w,edge_lock['folds']) for w in weight}
    accepted=[w for w in weight[1:] if trials[str(w)]['gain']>0 and trials[str(w)]['omit_best_gain']>0
              and sum(x>1e-7 for x in trials[str(w)]['fold_gains'])>=3]
    chosen=min(accepted,key=lambda w:trials[str(w)]['mape'],default=0.)
    save_csv(OUT/'training.csv',oof)
    atomic_json(OUT/'training-lock.json',{'protocol':sha256(OUT/'protocol.json'),'chosen':chosen,'stats':trials,
                'training_rows':sha256(OUT/'training.csv')})
    controls=load_rows(joint.OUT,'old40-predictions.csv')
    gold_old={r['photo']:(float(r['base_ml']),float(r['coin_ml']),float(r['area_ml']),float(r['locked_prediction_ml']),
                         float(r['ml']),int(r['automatic_regions'])) for r in controls}
    records=load_rows(opp.OUT,'predictions.csv')
    gold_new={r['photo']:(float(r['coarse']),float(r['coin']),float(r['area']),float(r['joint']),
                         float(r['true_ml']),int(r['automatic_regions'])) for r in records}
    all_test=merge(evaluate(data,training,np.r_[oldtest,newtest],areas['areas_px'],weight),gold_old|gold_new,weight)
    split={r['photo']:r['which'] for r in records}
    for r in all_test:
        r['cohort']=split.get(r['photo'],'old40')
    save_csv(OUT/'predictions.csv',all_test)
    groups={n:[r for r in all_test if r['cohort'] in tags] for n,tags in
            [('old40',['old40']),('initial',['initial']),('opposite',['opposite']),('both',['initial','opposite'])]}
    ties=defaultdict(list)
    for r in groups['both']:
        ties[round(r['previous_ml'],2)].append({k:r[k] for k in ('photo','id','true_ml','cells','coin_px','grid_area_px','native_area_px','joint_ml_1.0')})
    result={k:{str(w):summarize(v,w) for w in weight} for k,v in groups.items()}
    atomic_json(OUT/'results.json',{'selected':chosen,'lock':sha256(OUT/'training-lock.json'),'ledger':sha256(OUT/'predictions.csv'),
                'scores':result,'coincident_original_ml':{str(k):v for k,v in ties.items() if len(v)>1}})
    print('Frozen fraction',chosen,'results', {k:[round(m['mape'],3) for m in v.values()] for k,v in result.items()},flush=True)


if __name__=='__main__':
    run()
