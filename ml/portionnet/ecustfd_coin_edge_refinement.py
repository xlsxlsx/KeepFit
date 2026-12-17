"""Measure the most coin-like closed RGB contour near a frozen patch detector's coin center."""
from pathlib import Path

import cv2
import numpy as np

from . import ecustfd_external_coin_size as old
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = Path('research/portionnet/ecustfd-coin-edge-refinement-v1')
ruler, ext, shared = old.ruler, old.external, old.shared
CHOICES = ((.5,.5),(.5,1.),(.7,.5),(.7,1.))


def ellipse(image, coarse):
    h,w = image.shape[:2]
    dims = np.array([w,h,w,h])
    box = coarse*dims
    cx,cy = .5*(box[:2]+box[2:])
    diameter = max(box[2:]-box[:2])
    pad = int(np.ceil(diameter))
    l,t,r,b = max(0,int(cx)-pad), max(0,int(cy)-pad), min(w,int(cx)+pad), min(h,int(cy)+pad)
    crop = cv2.GaussianBlur(image[t:b,l:r], (5,5), 1.)
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray,24,75)
    edges = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),'u1'))
    _,threshold = cv2.threshold(gray,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    best,answer = 0.,coarse
    for canvas in (edges,threshold,255-threshold):
        contours,_ = cv2.findContours(canvas,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if len(contour)<12:
                continue
            (u,v),(a,d),angle = cv2.fitEllipse(contour)
            short,long_axis = sorted((a,d))
            if not (.28*diameter < long_axis < 1.5*diameter and short>.27*long_axis):
                continue
            dist = np.hypot(l+u-cx,t+v-cy)/diameter
            if dist>.45:
                continue
            xy = contour[:,0,:].astype('f8')-[u,v]
            th = np.deg2rad(angle)
            rot = xy@np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
            radial = np.linalg.norm(rot/[a*.5,d*.5],axis=1)
            residue = np.mean(np.minimum(abs(radial-1),1))
            coverage = min(1., cv2.contourArea(contour)/(.25*np.pi*a*d))
            score = coverage*np.exp(-3*residue-1.2*dist-.5*abs(np.log(long_axis/(.8*diameter))))
            if score>best:
                # Rotate the ellipse back to the frame and use its axis-aligned tight box.
                half = .5*np.sqrt([a*a*np.cos(th)**2+d*d*np.sin(th)**2,
                                   a*a*np.sin(th)**2+d*d*np.cos(th)**2])
                center=np.array([u+l,v+t])
                answer=np.r_[center-half,center+half]/dims
                best=score
    return answer,best


def scores(rows, key):
    ids=np.array([r['id'] for r in rows])
    value=np.array([[r[key+'_err_ml'],r[key+'_err_g'],r[key+'_coin_error'],r[key+'_coin_iou']] for r in rows])
    by=np.stack([value[ids==s].mean(0) for s in sorted(set(ids))])
    return {'objects':len(by),'photos':len(rows),'volume_mape':float(by[:,0].mean()),'mass_mape':float(by[:,1].mean()),
            'coin_diameter_mape':float(by[:,2].mean()),'coin_iou':float(by[:,3].mean()),'by_specimen':by.tolist()}


def fitted(rows, images, bank, sizes, truths, y, fit, test, rules, diagnostics=False):
    order = np.r_[fit,test]
    local = np.arange(len(order))
    f,q=local[:len(fit)],local[len(fit):]
    auto = ruler.vision.detect(bank,fit,order)
    tr=truths[order]
    dimensions=sizes[order]
    new = auto.copy()
    weights = []
    for j,i in enumerate(order):
        im=cv2.imdecode(np.frombuffer(images[rows[i]['path']],'u1'),cv2.IMREAD_COLOR)
        new[j,1],score=ellipse(im,auto[j,1])
        weights.append(score)
    weights=np.array(weights)
    arms={'raw':auto}
    for cut,mix in rules:
        b=auto.copy()
        p=mix*(weights>=cut)[:,None]
        b[:,1]=auto[:,1]+p*(new[:,1]-auto[:,1])
        arms[f'edge-{cut}-{mix}']=b
    if diagnostics:
        for key,slots in [('true-coin',[1]),('true-food',[0]),('true-both',[0,1])]:
            b=auto.copy()
            b[:,slots]=tr[:,slots]
            arms[key]=b
    result=[dict(id=rows[i]['id'],photo=rows[i]['path'],true_ml=y[i,0],true_g=y[i,1],edge_confidence=weights[j])
            for j,i in zip(q,test,strict=True)]
    for key,b in arms.items():
        z=shared.physical_measure(b,dimensions)
        pred=np.exp(ruler.data.dataset.regress(z,f,q,np.log(y[fit]),.6).clip(np.log(1.),np.log(3000.)))
        di=((b[:,1,2:]-b[:,1,:2])*dimensions).max(1)
        real=((tr[:,1,2:]-tr[:,1,:2])*dimensions).max(1)
        overlap=ruler.vision.iou(b[:,1],tr[:,1])
        for s,j,i in zip(result,q,test,strict=True):
            v=pred[j-len(fit)]
            s.update({key+'_ml':v[0],key+'_g':v[1],key+'_err_ml':100*abs(v[0]/y[i,0]-1),
                      key+'_err_g':100*abs(v[1]/y[i,1]-1),key+'_diameter':di[j],key+'_true_diameter':real[j],
                      key+'_coin_error':100*abs(di[j]/real[j]-1),key+'_coin_iou':overlap[j]})
    return result


def run():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    train,held,images,_=ruler.data.load(fold_pool=True)
    paths,patches,boxes,sizes=old.arrays(ruler.mixture.OUTPUT/'features')
    assert paths==[r['path'] for r in train+held]
    n=len(train)
    trusted=set(read_json(old.OUT/'protocol.json')['eligible_train'])
    fit=np.array([i for i,r in enumerate(train) if r['id'] in trusted])
    historical=np.array([i for i,r in enumerate(train) if r['id'] not in trusted])
    assert len(trusted)==94 and len({train[i]['id'] for i in historical})==40
    y=np.array([[r['volume_ml'],r['mass_g']] for r in train])
    old_bank=ruler.vision.landmarks(patches[:n],boxes[:n])
    protocol=OUT/'protocol.json'
    atomic_json(protocol,{'source':sha256(__file__),'training_ids':sorted(trusted),'choices':CHOICES,
                          'rule':'Require lower specimen-level validation volume MAPE and coin diameter MAPE, choose lowest volume MAPE among passing rules. Otherwise retain original. Publish smallest diameter error separately.',
                          'prior_scores':sha256(old.OUT/'results.json')})
    folds=[]
    cv=[]
    for f,q in ruler.folds(train,fit):
        assert not {train[i]['id'] for i in f}&{train[i]['id'] for i in q}
        folds.append(sorted({train[i]['id'] for i in q}))
        cv.extend(fitted(train,images,old_bank,sizes,boxes,y,f,q,CHOICES))
    labels=['raw',*[f'edge-{a}-{b}' for a,b in CHOICES]]
    summary={k:scores(cv,k) for k in labels}
    eligible=[k for k in labels[1:] if all(summary[k][v]<summary['raw'][v] for v in ('volume_mape','coin_diameter_mape'))]
    selected=min(eligible,key=lambda k:summary[k]['volume_mape'],default='raw')
    diameter=min(labels[1:],key=lambda k:summary[k]['coin_diameter_mape'])
    save_csv(OUT/'training-oof.csv',cv)
    lock=OUT/'training-lock.json'
    atomic_json(lock,{'protocol':sha256(protocol),'ledger':sha256(OUT/'training-oof.csv'),'folds':folds,'stats':summary,
                      'selected':selected,'diameter_control':diameter})
    print('Frozen:',selected,diameter, {k:(round(v['volume_mape'],2),round(v['coin_diameter_mape'],2)) for k,v in summary.items()},flush=True)
    rules=[rule for rule,key in zip(CHOICES,labels[1:]) if key in {selected,diameter}]
    eval_keys=list(dict.fromkeys(['raw',selected,diameter,'true-coin','true-food','true-both']))
    oldhold=fitted(train,images,old_bank,sizes,boxes,y,fit,historical,rules,True)
    choices=read_json(ext.OUT/'protocol.json')['specimens']
    freshpaths,p,s= None,None,None
    freshpaths,p,_,s=old.arrays(ext.OUT/'features')
    new_rows=[]
    true=[]
    ix=[]
    for row in choices:
        if row['training_collisions']:
            continue
        k=freshpaths.index('original/'+row['path'])
        ix.append(k)
        w,h,objects=ext.release.boxes((ext.IMAGES/row['xml']).read_bytes())
        food,=[o for o in objects if o['name'] not in ext.release.COINS]
        coin,=[o for o in objects if o['name'] in ext.release.COINS]
        true.append(np.array([food['bbox_xyxy'],coin['bbox_xyxy']])/np.tile([w,h],2))
        images[row['path']]=(ext.IMAGES/row['path']).read_bytes()
        new_rows.append(row)
    complete=train+new_rows
    q=np.arange(n,n+len(ix))
    # Only old training descriptors and labels contribute to the landmark fit.
    pix,gram,signal=old_bank
    loc=np.broadcast_to(pix[0,:,-6:],(len(ix),pix.shape[1],6))
    bank=np.concatenate([pix,np.concatenate([p[ix],loc],axis=2)]),gram,signal
    fresh=fitted(complete,images,bank,np.concatenate([sizes[:n],s[ix]]),np.concatenate([boxes[:n],true]),
                 np.concatenate([y,[[r['volume_ml'],r['mass_g']] for r in new_rows]]),fit,q,rules,True)
    prior={r['id']:r for r in old.read_csv(old.OUT/'predictions.csv')}
    for r in fresh:
        for k,old_arm in [('raw','all-type-ruler'),('true-both','annotated-all-type')]:
            np.testing.assert_allclose(r[k+'_ml'],float(prior[r['id']][old_arm+'_ml']),atol=.0001,rtol=0)
    result={}
    for key,rs in [('old-held',oldhold),('new-held',fresh)]:
        tgt=OUT/(key+'.csv')
        save_csv(tgt,rs)
        stats={m:scores(rs,m) for m in eval_keys}
        gains=np.array(stats['raw']['by_specimen'])[:,0]-np.array(stats[selected]['by_specimen'])[:,0]
        draws=np.random.default_rng(51266).integers(len(gains),size=(30000,len(gains)))
        result[key]={'ledger':sha256(tgt),'scores':stats,'volume_gain_ci95':np.quantile(gains[draws].mean(1),[.025,.975]).tolist()}
        print(key,{a:round(b['volume_mape'],2) for a,b in stats.items()},result[key]['volume_gain_ci95'],flush=True)
    atomic_json(OUT/'results.json',{'lock':sha256(lock),'scores':result})


if __name__=='__main__':
    run()
