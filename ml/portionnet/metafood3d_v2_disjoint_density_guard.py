"""Require two independent galleries to support a total-energy update on both total and density."""

from itertools import product

import numpy as np

from . import metafood3d_v2_disjoint_portion_advisers as advisers
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


large, model = advisers.large, advisers.model
OUT = large.OUTPUT.parent / 'portionnet-disjoint-density-guard-v1'
GUARDS = tuple(product((0., .25), (0., .1), ('allow','limit')))


def proposals(data, bank, sim, fit, held, base):
    log_base = np.log(base)
    log_density = log_base[:,1] - log_base[:,0]
    panels = []
    for group in advisers.panels(data,bank,fit):
        _,_,name,vote,ix = model.gallery.nearest(data,bank,sim,group,held,'none')
        classes=bank['fit_codes'][np.searchsorted(data.train,group)]
        amounts=np.log(data.targets[group].astype(float))
        energy=np.zeros(len(base))
        density={k:np.zeros(len(base)) for k in product((0.,.25),(0.,.1))}
        for code in np.unique(name):
            donors=amounts[classes==code]
            if len(donors)<2:
                continue
            take=(name==code)&(vote>=.65)
            e=donors[:,1]
            d=e-donors[:,0]
            energy[take]=(np.clip(log_base[take,1],e.min(),e.max())-log_base[take,1]).clip(-.5,.5)
            for (q,tol),arr in density.items():
                low,high=np.quantile(d,[q,1-q])
                arr[take]=np.clip(log_density[take],low-tol,high+tol)-log_density[take]
        panels.append((name,vote,ix,energy,density))
    a,b=panels
    np.testing.assert_array_equal(a[2],b[2])
    agreed=(a[0]==b[0])&(a[1]>=.65)&(b[1]>=.65)&(a[3]*b[3]>0.)
    update=.75*np.where(agreed,np.sign(a[3])*np.minimum(abs(a[3]),abs(b[3])),0.)
    moves={'unrestricted':update}
    for q,tol,action in GUARDS:
        ad,bd=a[4][q,tol],b[4][q,tol]
        supported=(ad*update>0)&(bd*update>0)
        dist=np.minimum(abs(ad),abs(bd))
        v=update if action=='allow' else np.sign(update)*np.minimum(abs(update),dist)
        moves[q,tol,action]=np.where(supported,v,0.)
    return a[2],moves


def cv(data,bank,sim,x,codes,seed):
    base=bank['ref'].reshape(-1,2).copy()
    ids=bank['ids'][:len(base)]
    truth=data.targets[ids,1]
    upper=np.zeros(len(ids),bool)
    moves={k:np.empty(len(ids)) for k in ('unrestricted',*GUARDS)}
    folds=[]
    for fit,held in data.folds(seed):
        i=np.flatnonzero(np.isin(ids,held))
        p=base[i].copy()
        edits,j=large.merge.proposals(data,bank,sim,x,codes,fit,held,p)
        np.testing.assert_array_equal(i,j)
        dv=large.candidates(edits,p,bank['ref'][np.searchsorted(data.train,fit)])['exact','either',.5]
        p[:,0]*=np.exp(dv)
        ix,part=proposals(data,bank,sim,fit,held,p)
        np.testing.assert_array_equal(ix,i)
        upper[i]=truth[i]>=np.quantile(data.targets[fit,1],.75)
        folds.append(i)
        for k in part:
            moves[k][i]=part[k]
    result={}
    for k,d in moves.items():
        delta=abs(base[:,1]*np.exp(d)-truth)-abs(base[:,1]-truth)
        result[k]={'mean':float(delta.mean()),'large':float(delta[upper].mean()),
                   'wins':int(sum(delta[i].mean()<0 for i in folds)),
                   'drop_best_food':float(np.sort(delta.reshape(len(data.train),-1).mean(1))[1:].mean()),
                   'changed_foods':int(len(np.unique(ids[d!=0]))),'changed_photos':int(np.count_nonzero(d)),
                   'fold_mean_kcal':[float(delta[i].mean()) for i in folds]}
    return result


def run():
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    x,proof=model.representations(data)
    sim=model.gallery.image_scores(data,bank)['three-views']
    _,codes,_=model.gallery.gallery.prior.prior.workbook(data,data.train)
    source=read_json(advisers.OUT/'training-lock.json')
    assert source['best_nonzero'][1]==['observed-range',.75,'either']
    OUT.mkdir(parents=True,exist_ok=True)
    proto=OUT/'protocol.json'
    atomic_json(proto,{'source':sha256(__file__),'old_rule':sha256(advisers.OUT/'training-lock.json'),
        'guard':'two disjoint panels separately recognize the same recipe with at least .65 votes and >=2 training objects, agree on signed change to total energy and change to energy divided by predicted volume',
        'options':GUARDS,'training_seeds':[7,53],'confirmation_seed':139,'features':proof,
        'retention':'same five checks as previously, fallback to original volume-only parent; no historical-test lookups'})
    trials=[cv(data,bank,sim,x,codes,seed) for seed in (7,53)]
    best=lambda pool:min(pool,key=lambda k:np.mean([t[k]['mean'] for t in trials]),default=None)
    choice=best([k for k in GUARDS if all(advisers.passes(t[k]) for t in trials)])
    nonzero=best([k for k in GUARDS if all(t[k]['changed_foods']>=5 for t in trials)])
    lock=OUT/'training-lock.json'
    atomic_json(lock,{'protocol':sha256(proto),'selected':choice,'nonzero':nonzero,
                      'trials':[{'rule':k,'scores':[s[k] for s in trials]} for k in ('unrestricted',*GUARDS)]})
    check=cv(data,bank,sim,x,codes,139)
    kept=choice if choice and advisers.passes(check[choice]) else None
    confirm=OUT/'confirmation.json'
    atomic_json(confirm,{'training_lock':sha256(lock),'retained':kept,
                        'scores':[{'rule':k,'stats':s} for k,s in check.items()]})
    anchor=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(anchor)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    base=model.open_ledger(anchor,data)
    indices,moves=proposals(data,bank,sim,data.train,data.val,base.reshape(-1,2))
    np.testing.assert_array_equal(bank['ids'][indices],np.repeat(data.val,model.VIEWS))
    prev=advisers.OUT/'nonzero-energy-only-predictions.csv'
    assert sha256(prev)==read_json(advisers.OUT/'results.json')['scores']['nonzero-energy-only']['sha256']
    historical=model.open_ledger(prev,data)
    y=data.targets[data.val,None,:]
    scale=data.targets[data.train].astype(float).mean(0)
    high=y[:,0,1]>=np.quantile(data.targets[data.train,1],.75)
    draws=np.random.default_rng(12516).integers(len(y),size=(30000,len(y)))
    stats={}
    specimen_rows=[]
    for name,k in [('unrestricted','unrestricted'),('trained',kept),('training-best-nonzero',nonzero)]:
        p=base.copy()
        if k is not None:
            p[:,:,1]*=np.exp(moves[k].reshape(p.shape[:2]))
        if name=='unrestricted':
            np.testing.assert_allclose(p,historical,atol=1.e-9,rtol=0.)
        if name=='trained' and k is None:
            np.testing.assert_array_equal(p,base)
        path=OUT/(name+'-predictions.csv')
        model.save_predictions(path,data,p,data.val)
        np.testing.assert_array_equal(p,model.open_ledger(path,data))
        energy=abs(p[:,:,1]-y[:,:,1])-abs(base[:,:,1]-y[:,:,1])
        per=energy.mean(1)
        for i in np.flatnonzero((p[:,:,1]!=base[:,:,1]).any(1)):
            food=data.objects[data.val[i]]
            specimen_rows.append({'method':name,'id':food['object_id'],'class':food['class_name'],
                'actual_kcal':y[i,0,1],'baseline_mean_kcal':base[i,:,1].mean(),'proposed_mean_kcal':p[i,:,1].mean(),
                'delta_mae_kcal':per[i],'edited':int(np.count_nonzero(p[i,:,1]!=base[i,:,1]))})
        pct=per*50/scale[1]
        stats[name]={'rule':k,'errors_ml_kcal':abs(p-y).mean((0,1)).tolist(),'score_pct':float(100*(abs(p-y)/scale).mean()),
            'delta_kcal':float(per.mean()),'upper_quartile_delta_kcal':float(per[high].mean()),
            'paired_delta_ci95_pp':np.quantile(pct[draws].mean(1),[.025,.975]).tolist(),
            'edited_photos':int(np.count_nonzero(p[:,:,1]!=base[:,:,1])),
            'win_tie_loss_foods':[int((per< -1e-8).sum()),int((abs(per)<=1e-8).sum()),int((per>1e-8).sum())],
            'ledger':sha256(path)}
    save_csv(OUT/'edited-foods.csv',specimen_rows)
    atomic_json(OUT/'results.json',{'confirmation':sha256(confirm),'baseline':sha256(anchor),
                                    'development':stats,'historical_test_evaluations':0})
    print(choice,nonzero,kept,stats,flush=True)


if __name__=='__main__':
    run()
