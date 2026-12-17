"""Apply the independently validated thickness change to the established single-photo volume estimate."""

from itertools import product
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from . import metafood3d_v2_confirm_surface_depth as confirm
from .common import atomic_json,read_json,sha256


def run():
    surface=confirm.surface
    model,ruler,parent=surface.model,surface.ruler,surface.parent
    data=model.Development.load(model.PREPARED)
    pose=ruler.physical.pose.load(data)
    ids,slots=pose['ids'],pose['slots']
    rgb,outline,_=ruler.physical.visible.visual.rgb_inputs(data)
    depth,_=ruler.physical.visible.visual.checked_moge(ruler.physical.visible.DENSE,data,
                                                       ruler.physical.visible.WEIGHT_SHA256)
    pose_x=np.concatenate((outline,depth),axis=-1).astype('f4')
    features=[rgb[0][ids,slots],outline[ids,slots],depth[ids,slots]]
    native,hull=ruler.scans(data,data.train)
    assets=rgb[0],outline,depth,ids,slots,(native,hull)
    bank=model.gallery.gallery.inputs(data)
    sim=model.gallery.image_scores(data,bank)['three-views']
    appearance,_=model.representations(data)
    _,raw,_=model.gallery.gallery.prior.prior.workbook(data,data.train)
    raw=np.asarray(raw).astype(str)
    big_rule=read_json(parent.OUTPUT/'confirmation.json')['chosen_after_confirmation']
    original=bank['ref'].reshape(-1,2)
    truth=data.targets[ids[:len(original)],0]
    def corrected(fit,held,ref,q,angles):
        found,geom,diag=ruler.forecast(data,assets,fit,held,angles)
        h,new=confirm.direct(data,ids,slots,features,native,fit,held)
        np.testing.assert_array_equal(found,h)
        np.testing.assert_array_equal(h,q)
        shift=(new-diag['thickness']).clip(-.45,.45)
        # Trust a thickness correction only if the independently estimated hull-volume model points the same way.
        agree=(np.log(geom['full'][:,0]/ref)*shift)>0.
        moves={}
        for gate,direction in product(('all','geometry-agrees'),('both','raise','lower')):
            v={'both':shift,'raise':shift.clip(min=0.),'lower':shift.clip(max=0.)}[direction]
            moves[gate,direction]=v if gate=='all' else np.where(agree,v,0.)
        return moves
    def test(seed):
        predictions,folds={},[]
        incumbent=original.copy()
        for f,h in data.folds(seed):
            q=np.flatnonzero(np.isin(ids[:len(incumbent)],h))
            bounds,idx=parent.merge.proposals(data,bank,sim,appearance,raw,f,h,incumbent[q])
            np.testing.assert_array_equal(q,idx)
            if big_rule:
                previous=parent.candidates(bounds,incumbent[q],bank['ref'][np.searchsorted(data.train,f)])
                incumbent[q,0]*=np.exp(previous[tuple(big_rule)])
            if str(seed) in pose:
                angles=pose[str(seed)][q]
            else:
                est=ExtraTreesClassifier(n_estimators=96,min_samples_leaf=4,max_features=.8,n_jobs=4,random_state=17)
                est.fit(pose_x[f].reshape(-1,pose_x.shape[-1]),np.tile(np.arange(model.VIEWS),len(f)))
                angles=est.predict_proba(pose_x[ids[q],slots[q]])
            moves=corrected(f,h,incumbent[q,0],q,angles)
            for k,v in moves.items():
                predictions.setdefault(k,np.zeros(len(incumbent)))[q]=v
            folds.append(q)
        result={}
        for k,v in predictions.items():
            for step in (.125,.5,1.):
                d=abs(incumbent[:,0]*np.exp(step*v)-truth)-abs(incumbent[:,0]-truth)
                result[(*k,step)]={'mean':float(d.mean()),'big':float(d[truth>=np.quantile(truth,.75)].mean()),
                    'wins':int(sum(d[q].mean()<0 for q in folds)),'drop_best':float(np.sort(d.reshape(-1,3).mean(1))[1:].mean())}
        return result
    train=[test(s) for s in (7,53)]
    def accepted(v):
        return v['mean']<0 and v['big']<=0 and v['wins']>=4 and v['drop_best']<0
    keys=list(train[0])
    loss=lambda k:np.mean([t[k]['mean'] for t in train])
    locked=min((k for k in keys if all(accepted(t[k]) for t in train)),key=loss,default=None)
    forced=min(keys,key=loss)
    lock=surface.OUTPUT/'thickness-volume-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'direct_model':sha256(confirm.__file__),'training':[
        {'rule':k,'scores':[t[k] for t in train]} for k in keys],'selected':locked,'nonzero':forced,'confirmation_seed':139})
    third=test(139)
    used=locked if locked and accepted(third[locked]) else None
    source=parent.OUTPUT/'confirmed-predictions.csv'
    assert sha256(source)==read_json(parent.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    anchor=model.open_ledger(source,data)
    rows=np.flatnonzero(np.isin(ids,data.val))
    moves=corrected(data.train,data.val,anchor[:,:,0].reshape(-1),rows,pose['dev'])
    outcomes={}
    for tag,rule in [('locked',used),('nonzero',forced)]:
        p=anchor.copy()
        if rule:
            p[:,:,0]*=np.exp(rule[-1]*moves[rule[:2]].reshape(-1,model.VIEWS))
        dest=surface.OUTPUT/('thickness-volume-'+tag+'.csv')
        model.save_predictions(dest,data,p,data.val)
        np.testing.assert_array_equal(p,model.open_ledger(dest,data))
        outcomes[tag]={'score':model.metrics(data,p,data.val),'paired':model.paired(data,anchor,p),'csv':sha256(dest)}
    atomic_json(surface.OUTPUT/'thickness-volume-results.json',{'lock':sha256(lock),'final_rule':used,
        'third_seed':[{'rule':r,'score':third[r]} for r in {k for k in (forced,locked) if k}],
        'outcomes':outcomes,'historical_test_evaluations':0})
    print(used,forced,{n:r['score'] for n,r in outcomes.items()},flush=True)


if __name__=='__main__':
    run()
