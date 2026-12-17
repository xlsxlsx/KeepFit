"""Apply a recipe correction only below a calibrated upper energy limit learned on held-training predictions."""

import numpy as np

from . import metafood3d_v2_reliable_food_portions as history
from .common import atomic_json, read_json, sha256


large,model=history.large,history.model
OUTPUT=history.OUTPUT.parent/'portionnet-recipe-heat-margin-v1'
LEVELS=(.5,.8,.95)


def proposals(data,bank,sim,fit,held,base):
    changes,_,q=history.changes(data,bank,sim,fit,held,base)
    step=.375*changes['recipe','proven-typical'][:,1]
    ix=np.searchsorted(data.train,fit)
    train_p=bank['ref'][ix,:,1]
    y=data.targets[fit,1].astype(float)
    cap=np.quantile(y,.75)
    # Each training food has three previously held-out views. Keep all views of a food weighted equally.
    error=np.log(y[:,None]/train_p)
    breaks=np.quantile(np.log(train_p),[.25,.5,.75])
    bands=np.searchsorted(breaks,np.log(train_p))
    assigned=np.searchsorted(breaks,np.log(base[:,1]))
    moves={'unprotected':step}
    for level in LEVELS:
        for kind in ('common','size-specific'):
            if kind=='common':
                adjustment=np.quantile(error,level)
            else:
                adjustment=np.asarray([np.quantile(error[bands==i],level) for i in range(4)])[assigned]
            upper=np.maximum(base[:,1],base[:,1]*np.exp(step))*np.exp(adjustment)
            moves[kind+'/'+str(level)]=np.where(upper<cap,step,0.)
    return q,moves


def run():
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    sim=model.gallery.image_scores(data,bank)['three-views']
    raw=bank['ref'].reshape(-1,2)
    ids=bank['ids'][:len(raw)]
    truth=data.targets[ids,1]
    def validate(seed):
        records,folds={},[]
        for fit,held in data.folds(seed):
            loc=np.flatnonzero(np.isin(ids,held))
            q,proposed=proposals(data,bank,sim,fit,held,raw[loc])
            np.testing.assert_array_equal(q,loc)
            for k,step in proposed.items():
                records.setdefault(k,np.full(len(raw),np.nan))[loc]=step
            folds.append(loc)
        result={}
        for k,v in records.items():
            d=abs(raw[:,1]*np.exp(v)-truth)-abs(raw[:,1]-truth)
            high=truth>=np.quantile(truth,.75)
            result[k]={'mean':float(d.mean()),'high':float(d[high].mean()),'fold_wins':int(sum(d[q].mean()<0 for q in folds)),
                'drop_best':float(np.sort(d.reshape(-1,3).mean(1))[1:].mean()),'edited_high':int(np.count_nonzero(v[high]))}
        return result
    def qualifies(r):
        return r['mean']<0 and r['high']<=0 and r['drop_best']<0 and r['fold_wins']>=4
    train=[validate(s) for s in (7,53,139)]
    keys=[k for k in train[0] if k!='unprotected']
    loss=lambda k:np.mean([r[k]['mean'] for r in train])
    choice=min((k for k in keys if all(qualifies(r[k]) for r in train)),key=loss,default=None)
    forced=min(keys,key=loss)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'history_code':sha256(history.__file__),'source_rule':sha256(history.OUTPUT/'training-lock.json'),
             'choice':choice,'forced':forced,'screen':train,'confirmation_seeds':[233,379]})
    checks=[validate(s) for s in (233,379)]
    verified=choice if choice and all(qualifies(r[choice]) for r in checks) else None
    confirm=OUTPUT/'confirmation.json'
    atomic_json(confirm,{'training_lock':sha256(lock),'checks':[{k:r[k] for k in set(filter(None,[choice,forced,'unprotected']))} for r in checks],
                        'verified':verified})
    source=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(source)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    parent=model.open_ledger(source,data)
    _,moves=proposals(data,bank,sim,data.train,data.val,parent.reshape(-1,2))
    high=data.targets[data.val,1]>=np.quantile(data.targets[data.train,1],.75)
    outcomes={}
    for name,k in [('confirmed',verified),('screened',choice),('best-with-margin',forced),('unprotected','unprotected')]:
        p=parent.copy()
        if k:
            p[:,:,1]*=np.exp(moves[k].reshape(len(data.val),model.VIEWS))
        np.testing.assert_array_equal(p[:,:,0],parent[:,:,0])
        d=abs(p[:,:,1]-data.targets[data.val,None,1])-abs(parent[:,:,1]-data.targets[data.val,None,1])
        file=OUTPUT/(name+'-predictions.csv')
        model.save_predictions(file,data,p,data.val)
        np.testing.assert_array_equal(p,model.open_ledger(file,data))
        active=abs(p[:,:,1]-parent[:,:,1])>1.e-8
        outcomes[name]={'metrics':model.metrics(data,p,data.val),'paired':model.paired(data,parent,p),'sha256':sha256(file),
              'edits':int(active.sum()),'high_edits':int(active[high].sum()),'high_change_kcal':float(d[high].mean()),
              'smaller_change_kcal':float(d[~high].mean()),'affected_foods':int(active.any(1).sum())}
    atomic_json(OUTPUT/'results.json',{'confirmation':sha256(confirm),'reference':model.metrics(data,parent,data.val),
              'outcomes':outcomes,'high_foods':int(high.sum()),'historical_test_evaluations':0})
    print(choice,forced,verified,{k:v['metrics']['selection_score'] for k,v in outcomes.items()},flush=True)


if __name__=='__main__':
    run()
