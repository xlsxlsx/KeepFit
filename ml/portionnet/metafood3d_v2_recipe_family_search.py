"""Predict a food family from a photo before consulting external recipe descriptions and measured grams."""

from itertools import product

import numpy as np

from . import metafood3d_v2_gap_mass_blend as mass_model
from . import metafood3d_v2_open_recipe_gallery as openfood
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=openfood.OUTPUT.parent/'portionnet-recipe-family-search-v1'
METHODS=('closed-mix','all-text','two-digit','three-digit','three-digit-adapted','family-no-text')
GATES=('all','family-confident','density-agreement','protect-high')
STEPS=(.125,.5,1.)


def precompute(bank):
    with np.load(openfood.OUTPUT/'catalogue.npz') as z:
        text=z['text']
    known=bank['fit_codes']
    text_center=text.mean(0)
    # All preprocessing here uses only the independent external catalogue.
    embeddings=openfood.normalize(text-text_center)
    similarity=embeddings[known.clip(0)]@embeddings.T
    similarity[known<0]=0
    codes=bank['codes'].tolist()
    groups={}
    for prefix in (2,3):
        family_ids,fid=np.unique([c[:prefix] for c in codes],return_inverse=True)
        groups[prefix]=(fid,[np.flatnonzero(fid==j) for j in range(len(family_ids))])
    return similarity,groups


def estimate(data,bank,external,fit,held,ref_query,hide=None):
    similarity,groups=external
    f=np.searchsorted(data.train,np.sort(fit))
    ids=bank['ids']
    h=np.flatnonzero(np.isin(ids,held))
    closed=openfood.observations(data,bank,fit,h,ref_query,hide)
    score=bank['visual'][np.ix_(h,f)].copy()
    code=bank['fit_codes'][f]
    if hide is not None:
        score[code[None,:]==hide[:,None]]=-10.
    ix=np.argsort(-score,axis=1)[:,:12]
    sim=np.take_along_axis(score,ix,axis=1)
    weight=np.exp(48*(sim-sim[:,:1]))
    weight/=weight.sum(1,keepdims=True)
    donor=f[ix]
    available=bank['fit_codes'][donor]>=0
    weight=weight*available
    denom=weight.sum(1)
    weight/=denom[:,None].clip(1.e-7)
    outputs={'closed-mix':closed['mix'],'all-text':closed['external']}
    for name in METHODS[2:]:
        outputs[name]=closed['mix'].copy()
    physical=np.log(bank['pergram'])
    confidence=np.zeros(len(h))
    for i,row in enumerate(h):
        if denom[i]<=1.e-7:
            continue
        for prefix in (2,3):
            family,indices=groups[prefix]
            codes=bank['fit_codes'][donor[i]].clip(min=0)
            by_family=np.bincount(family[codes],weights=weight[i],minlength=len(indices))
            active=np.flatnonzero(by_family>0)
            pool={}
            for fid in active:
                keys=indices[fid]
                public=75*bank['text_scores'][row,keys]
                related=similarity[np.ix_(donor[i],keys)].T@weight[i]
                for name,v in [('text',public),('adapted',public+4*related),('blank',np.zeros(len(keys)))]:
                    sorted_ix=np.argsort(-v,kind='stable')[:12] if name!='blank' else np.arange(len(keys))
                    logits=v[sorted_ix]
                    w=np.exp(logits-logits.max())
                    average=float(w@physical[keys[sorted_ix]]/w.sum())
                    pool[name]=pool.get(name,0.)+by_family[fid]*average
            if prefix==2:
                outputs['two-digit'][i]=pool['text']
            else:
                outputs['three-digit'][i]=pool['text']
                outputs['three-digit-adapted'][i]=pool['adapted']
                outputs['family-no-text'][i]=pool['blank']
                confidence[i]=by_family.max()
    return h,outputs,confidence


def mass_forecast(data,assets,fit,held,ref,query,rule,seed):
    q,_,mass,gap=mass_model.combo.fit_queries(data,assets,fit,held,ref,query,seed)
    table=assets[3][4]
    cutoff=np.quantile(table[np.searchsorted(data.train,fit),0],.75)
    return q,mass['from-parent-portion']*np.exp(mass_model.shift(rule,mass,gap,cutoff,'aligned'))


def propose(method,gate,step,density,reference,grams,confidence,high):
    delta=(np.log(grams/reference)+density[method]).clip(-.55,.55)
    if gate=='family-confident':
        delta=delta*(confidence>=.65)
    elif gate=='density-agreement':
        other=density['closed-mix']+np.log(grams/reference)
        delta=np.where(delta*other>0,np.sign(delta)*np.minimum(abs(delta),abs(other)),0.)
    elif gate=='protect-high':
        delta=np.where((reference>high)&(delta<0),0.,delta)
    return reference*np.exp(step*delta)


def run():
    data=Development.load(PREPARED)
    bank=openfood.inputs(data)
    external=precompute(bank)
    ref=bank['ref']
    flat=ref.reshape(-1,2)
    ids=bank['ids']
    assets=mass_model.prepare(data)
    mass_file=mass_model.OUTPUT/'training-lock.json'
    rule=read_json(mass_file)['choices']['locked']
    table=bank['table']
    true_density=np.repeat(table[:,2]/table[:,0],3)
    energy=table[:,2].repeat(3)
    options={key:[] for key in product(METHODS,GATES,STEPS)}
    pergram={}
    for seed in (7,53):
        oof={m:np.zeros(len(flat)) for m in METHODS}
        missing={m:np.zeros(len(flat)) for m in METHODS}
        mass=np.empty(len(flat))
        confidence=np.empty(len(flat))
        high=np.empty(len(flat))
        folds=[]
        for f,held in data.folds(seed):
            ix=np.flatnonzero(np.isin(ids[:len(flat)],held))
            q,p,prob=estimate(data,bank,external,f,held,flat[ix])
            np.testing.assert_array_equal(ix,q)
            _,absent,_=estimate(data,bank,external,f,held,flat[ix],bank['fit_codes'][np.searchsorted(data.train,ids[ix])])
            qm,mass[ix]=mass_forecast(data,assets,f,held,ref,flat[ix],rule,seed)
            np.testing.assert_array_equal(ix,qm)
            confidence[ix]=prob
            high[ix]=np.quantile(ref[np.searchsorted(data.train,f),:,1],.75)
            for name in METHODS:
                oof[name][ix]=p[name]
                missing[name][ix]=absent[name]
            folds.append(ix)
        pergram[str(seed)]={mode:{m:float(abs(np.exp(v[m])-true_density).mean()) for m in METHODS}
                            for mode,v in [('natural',oof),('code-removed',missing)]}
        for (m,g,step),records in options.items():
            revised=propose(m,g,step,oof,flat[:,1],mass,confidence,high)
            error=abs(revised-energy)-abs(flat[:,1]-energy)
            records.append({'mean':float(error.mean()),'folds':[float(error[q].mean()) for q in folds],
                            'high':float(error[energy>=np.quantile(energy,.75)].mean()),
                            'drop_best':float(np.sort(error.reshape(-1,3).mean(1))[1:].mean())})
    trials=[]
    for (m,g,s),runs in options.items():
        ok=all(r['mean']<0 and r['high']<=0 and r['drop_best']<0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        trials.append({'method':m,'gate':g,'step':s,'eligible':ok,'runs':runs,'mean':float(np.mean([r['mean'] for r in runs]))})
    choices={}
    for mode,methods in [('external-family',METHODS[2:5]),('closed',METHODS[:1])]:
        rows=[r for r in trials if r['method'] in methods]
        choices[mode+'-locked']=min((r for r in rows if r['eligible']),key=lambda r:r['mean'],default=None)
        choices[mode+'-nonzero']=min(rows,key=lambda r:r['mean'])
    density_rule=min(METHODS,key=lambda m:np.mean([r[k][m] for r in pergram.values() for k in ('natural','code-removed')]))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source':sha256(__file__),'sources':bank['proof'],'mass_lock':sha256(mass_file),
        'density_choice':density_rule,'density_train':pergram,'choices':choices,'trials':trials,'dev_labels_in_choice':0})
    source=openfood.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(source)!=read_json(source.with_name('results.json'))['results']['locked']['ledger_sha256']:
        raise ValueError('Frozen reference changed.')
    anchor=open_ledger(source,data)
    query=anchor.reshape(-1,2)
    q,p,confidence=estimate(data,bank,external,data.train,data.val,query)
    qm,grams=mass_forecast(data,assets,data.train,data.val,ref,query,rule,None)
    np.testing.assert_array_equal(q,qm)
    records={}
    for name,r in choices.items():
        new=query.copy()
        if r:
            new[:,1]=propose(r['method'],r['gate'],r['step'],p,query[:,1],grams,confidence,np.quantile(ref[:,:,1],.75))
        new=new.reshape(anchor.shape)
        path=OUTPUT/(name+'-predictions.csv')
        save_predictions(path,data,new,data.val)
        np.testing.assert_array_equal(new,open_ledger(path,data))
        records[name]={'metrics':metrics(data,new,data.val),'paired':paired(data,anchor,new),'sha256':sha256(path)}
    reports={}
    held_table,codes,_=openfood.prior.prior.workbook(data,data.val)
    exists=np.isin(codes,bank['codes'][np.unique(bank['fit_codes'][bank['fit_codes']>=0])])
    gold=held_table[:,2]/held_table[:,0]
    rng=np.random.default_rng(202)
    for group,mask in [('all',np.ones(len(data.val),bool)),('known',exists),('unseen',~exists)]:
        outcomes={}
        sampled=rng.integers(mask.sum(),size=(12000,mask.sum()))
        baseline=abs(np.exp(p['closed-mix']).reshape(-1,VIEWS)-gold[:,None]).mean(1)[mask]
        for m in METHODS:
            losses=abs(np.exp(p[m]).reshape(-1,VIEWS)-gold[:,None]).mean(1)[mask]
            delta=losses-baseline
            outcomes[m]={'mae_kcal_g':float(losses.mean()),'vs_closed':float(delta.mean()),
                         'ci95':np.quantile(delta[sampled].mean(1),[.025,.975]).tolist()}
        reports[group]={'foods':int(mask.sum()),'methods':outcomes}
    side=OUTPUT/'single-photo-density.csv'
    save_csv(side,[{'object_id':data.objects[i]['object_id'],'rgb_member':data.objects[i]['views'][s],
        'kcal_per_gram':float(v),'grams':float(g)} for i,s,v,g in zip(ids[q],bank['slots'][q],np.exp(p[density_rule]),grams,strict=True)])
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'reference':metrics(data,anchor,data.val),'outputs':records,'per_gram':reports,
        'density_choice':density_rule,'density_file':sha256(side),'mass_mae_g':float(abs(grams-held_table[:,0].repeat(VIEWS)).mean()),
        'historical_test_evaluations':0})
    print('Family search',density_rule,reports['all'],{k:v['metrics']['selection_score'] for k,v in records.items()},flush=True)


if __name__=='__main__':
    run()
