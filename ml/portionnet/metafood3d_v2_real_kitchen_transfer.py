"""Transfer measured kcal/g from real cafeteria meals into a frozen single-food volume and energy estimator."""

from itertools import product
import numpy as np

from . import metafood3d_v2_reciprocal_nutrients as nutrient
from . import nutrition5k_real_recipe_camera as real_recipe
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=nutrient.OUTPUT.parent/'portionnet-real-kitchen-transfer-v1'


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-8)


def real_advice(data,bank):
    study=real_recipe.study
    plan=read_json(study.full.OUTPUT/'training-pool.json')
    train=sorted(plan['old_training']+plan['new_ids'])
    records,invalid=study.real.food_records(set(train))
    assert not invalid
    y=study.mass.targets(train,records)
    pure=np.array([max(v[0] for v in records[k][1].values())/y[i,0] for i,k in enumerate(train)])
    original=real_recipe.OUTPUT/'food-features.npz'
    if sha256(original)!=read_json(real_recipe.OUTPUT/'features.json')['file']:
        raise ValueError('Real meal embeddings changed.')
    with np.load(original) as z:
        index={k:i for i,k in enumerate(z['ids'].tolist())}
        idx=[index[k] for k in train]
        real=normalize((z['recipe'][idx].astype(float)+z['flipped'][idx].astype(float))/2.)
    gallery=nutrient.family.openfood.prior.prior.recipe
    arr,stamp=gallery.verify_features(data,gallery.IR_FEATURES,768,['recipe_crop'])
    query=normalize(arr[0][bank['ids'],bank['slots']])
    outputs,counts={},{}
    for name,th in [('all',0.),('mostly-one',.80),('single',.995)]:
        ids=np.flatnonzero(pure>=th)
        if len(ids)<12:
            raise ValueError('Too few real training photos for this scope.')
        counts[name]=int(len(ids))
        # Estimate the center solely from weighed source meals.
        center=real[ids].mean(0)
        query_adj=normalize(query-center)
        sim_raw=query@real[ids].T
        sim_adj=query_adj@normalize(real[ids]-center).T
        sims=.5*(sim_raw+sim_adj)
        near=np.argsort(-sims,axis=1)[:,:12]
        strength=np.take_along_axis(sims,near,1)
        weights=np.exp(35*(strength-strength[:,:1]))
        weights/=weights.sum(1,keepdims=True)
        rng=np.random.default_rng(199)
        for key,dens in [(name,y[ids,1]),(name+'-shuffled',rng.permutation(y[ids,1]))]:
            outputs[key]=(np.sum(np.log(dens[near])*weights,1),strength[:,0])
    return outputs,counts,{'food_features':sha256(original),'rendered_features':stamp['sha256'],'real_train_dishes':len(train)}


def forecasts(data,bank,matrices,advice,query_rows,fit,held,reference,grams):
    ix,w,_,_,rows=nutrient.image_bank.nearest(data,bank,matrices['three-views'],fit,held,'none')
    np.testing.assert_array_equal(rows,query_rows)
    density=bank['table'][:,2]/bank['table'][:,0]
    pos=bank['fit_codes']
    use=pos>=0
    density[use]=bank['pergram'][pos[use]]
    values=density[ix]
    order=np.argsort(values,axis=1)
    median=(np.take_along_axis(w,order,1).cumsum(1)<.5).sum(1).clip(max=values.shape[1]-1)
    local=np.log(values[np.arange(len(rows)),order[np.arange(len(rows)),median]])
    tr=np.flatnonzero(np.isin(bank['ids'],fit))
    tq=np.searchsorted(data.train,bank['ids'][tr])
    target=np.log(bank['table'][tq,2]/bank['table'][tq,0])
    records={}
    for name,(ad,near) in advice.items():
        # Correct only the scale and offset of an external diet on the current target training objects.
        xx=ad[tr]-ad[tr].mean()
        slope=float(np.clip((xx@(target-target.mean()))/(xx@xx+3.),0.,2.))
        adjusted=target.mean()+slope*(ad[query_rows]-ad[tr].mean())
        for rule,proposal in [('raw',ad[query_rows]),('calibrated',adjusted)]:
            mix=(local+proposal)/2.
            for gate in ('all','reliable-match'):
                active=np.ones(len(rows),bool) if gate=='all' else near[rows]>=np.quantile(near[tr],.65)
                amount=np.log(grams/reference)+mix
                records[name,rule,gate]=(np.where(active,amount.clip(-.6,.6),0.),
                                         np.where(active,(mix-local).clip(-.6,.6),0.),np.exp(np.where(active,mix,local)))
    return records,np.exp(local)


def run():
    data=Development.load(PREPARED)
    fam=nutrient.family
    bank=fam.openfood.inputs(data)
    mat=nutrient.image_bank.image_scores(data,bank)
    real,counts,sources=real_advice(data,bank)
    assets=fam.mass_model.prepare(data)
    mass_lock=fam.mass_model.OUTPUT/'training-lock.json'
    mass_rule=read_json(mass_lock)['choices']['locked']
    ref=bank['ref'].reshape(-1,2)
    ids=bank['ids'][:len(ref)]
    truth=data.targets[ids,1]
    target_density=(bank['table'][:,2]/bank['table'][:,0]).repeat(3)
    runs,subruns={},{}
    for seed in (7,53):
        trials={}
        folds=[]
        density_delta={}
        for fit,held in data.folds(seed):
            rows=np.flatnonzero(np.isin(ids,held))
            ix,grams=fam.mass_forecast(data,assets,fit,held,bank['ref'],ref[rows],mass_rule,seed)
            np.testing.assert_array_equal(ix,rows)
            p,local=forecasts(data,bank,mat,real,rows,fit,held,ref[rows,1],grams)
            for key,(delta,relative,dens) in p.items():
                density_delta.setdefault(key,np.full(len(ref),np.nan))[rows]=abs(dens-target_density[rows])-abs(local-target_density[rows])
                for label,d in [('mass-product',delta),('density-change',relative)]:
                    trials.setdefault((*key,label),np.full(len(ref),np.nan))[rows]=d
            folds.append(rows)
        for key,d in density_delta.items():
            subruns.setdefault(key,[]).append(float(d.mean()))
        for key,delta in trials.items():
            for fraction in (.125,.375):
                err=abs(ref[:,1]*np.exp(fraction*delta)-truth)-abs(ref[:,1]-truth)
                runs.setdefault((*key,fraction),[]).append({'mean':float(err.mean()),'high':float(err[truth>=np.quantile(truth,.75)].mean()),
                    'folds':sum(float(err[q].mean())<0 for q in folds),'drop_best':float(np.sort(err.reshape(-1,3).mean(1))[1:].mean())})
    candidates=[k for k in runs if not k[0].endswith('-shuffled')]
    eligible=[k for k in candidates if all(r['mean']<0 and r['high']<=0 and r['folds']>=4 and r['drop_best']<0 for r in runs[k])]
    best=lambda k:np.mean([r['mean'] for r in runs[k]])
    rules={'locked':min(eligible,key=best,default=None),'nonzero':min(candidates,key=best)}
    density_rule=min((k for k in subruns if not k[0].endswith('-shuffled')),key=lambda k:np.mean(subruns[k]))
    rule=rules['nonzero']
    rules['shuffled-control']=(rule[0]+'-shuffled',*rule[1:])
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source':sha256(__file__),'inputs':sources,'mass_lock':sha256(mass_lock),
                'counts':counts,'rules':rules,'density_candidate':density_rule,
                'density_cv':[{'key':k,'runs':r} for k,r in subruns.items()],
                'oof_trials':[{'key':k,'runs':r} for k,r in runs.items()],'historical_test_touches':0})
    source=fam.openfood.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(source)!=read_json(source.with_name('results.json'))['results']['locked']['ledger_sha256']:
        raise ValueError('Target reference changed.')
    anchor=open_ledger(source,data)
    base=anchor.reshape(-1,2)
    rows,grams=fam.mass_forecast(data,assets,data.train,data.val,bank['ref'],base,mass_rule,None)
    p,local=forecasts(data,bank,mat,real,rows,data.train,data.val,base[:,1],grams)
    results={}
    for name,k in rules.items():
        v=base.copy()
        if k:
            d=p[k[:3]][0 if k[3]=='mass-product' else 1]
            v[:,1]*=np.exp(k[4]*d)
        v=v.reshape(anchor.shape)
        file=OUTPUT/(name+'-predictions.csv')
        save_predictions(file,data,v,data.val)
        np.testing.assert_array_equal(v,open_ledger(file,data))
        results[name]={'metrics':metrics(data,v,data.val),'paired':paired(data,anchor,v),'sha256':sha256(file)}
    table,_,_=fam.openfood.prior.prior.workbook(data,data.val)
    y=(table[:,2]/table[:,0]).repeat(VIEWS)
    ds={'target-local':float(abs(local-y).mean()),'training-selected-external-blend':float(abs(p[density_rule][2]-y).mean())}
    for n in counts:
        ds['external-only/'+n]=float(abs(np.exp(real[n][0][rows])-y).mean())
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'reference':metrics(data,anchor,data.val),'outputs':results,
                'per_gram_mae':ds,'external_training':sources['real_train_dishes'],'target_train':len(data.train),
                'target_dev':len(data.val),'historical_test_evaluations':0})
    print(rules,ds,{k:r['metrics']['selection_score'] for k,r in results.items()},flush=True)


if __name__=='__main__':
    run()
