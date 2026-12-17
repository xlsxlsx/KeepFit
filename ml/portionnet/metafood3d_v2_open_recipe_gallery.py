"""Train recipe confidence with deliberately missing training codes, then query a full text catalogue."""

from itertools import product
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import metafood3d_v2_food_code_text as catalogue
from . import metafood3d_v2_recipe_code_guard as prior
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=catalogue.OUTPUT
SCHEMES=('known-top','text-rescue','confidence-mix')
STEPS=(.125,.25,.5,1.)


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-8)


def inputs(data):
    file=OUTPUT/'catalogue.npz'
    receipt=read_json(OUTPUT/'catalogue.json')
    if sha256(file)!=receipt['sha256']:
        raise ValueError('External food code catalogue changed.')
    with np.load(file) as z:
        codes,text,pergram=z['codes'],z['text'],z['kcal_g']
    fit_table,fit_codes,h=prior.prior.workbook(data,data.train)
    index={c:i for i,c in enumerate(codes.tolist())}
    # Distinct missing catalogue codes retain a stable ID within the training data.
    unknown={c:-1-i for i,c in enumerate(sorted(set(fit_codes)-set(codes)))}
    y_code=np.array([index[str(c)] if str(c) in index else unknown[str(c)] for c in fit_codes])
    pose=prior.prior.ruler.physical.pose.load(data)
    ids,slots=pose['ids'],pose['slots']
    dino,_,ds=prior.prior.ruler.physical.visible.visual.rgb_inputs(data)
    ir,irs=prior.prior.recipe.verify_features(data,prior.prior.recipe.IR_FEATURES,768,['recipe_crop'])
    cf,cs=prior.prior.recipe.verify_features(data,prior.prior.recipe.CLIP_FEATURES,512,['crop','full'])
    def similarity(x):
        return normalize(x[ids,slots])@normalize(x[data.train].mean(1)).T
    visual=.55*similarity(dino[0])+.45*similarity(ir[0])
    image=normalize(.75*normalize(cf[0][ids,slots])+.25*normalize(cf[1][ids,slots]))
    text_scores=image@text.T
    text_ranks=np.argpartition(-text_scores,12,axis=1)[:,:12]
    text_ranks=np.take_along_axis(text_ranks,np.argsort(-np.take_along_axis(text_scores,text_ranks,axis=1)),axis=1)
    raw=np.take_along_axis(text_scores,text_ranks,1)
    text_weights=np.exp(75*(raw-raw[:,:1]))
    text_weights/=text_weights.sum(1,keepdims=True)
    ext_density=(text_weights*np.log(pergram[text_ranks])).sum(1)
    ref,parents=prior.prior.ruler.physical.parent.training_reference(data)
    return {'ids':ids,'slots':slots,'visual':visual,'text_scores':text_scores,'external_top':text_ranks[:,0],
            'external_similarity':raw[:,0],'external_density':ext_density,'external_margin':raw[:,0]-raw[:,1],
            'pergram':pergram,'codes':codes,'fit_codes':y_code,'table':fit_table,'ref':ref,
            'proof':{'dino':ds,'recipe':irs['sha256'],'clip':cs['sha256'],'train_labels':h,
                     'text_catalogue':receipt['sha256'],'strong_parent':parents}}


def observations(data,bank,fit,query_rows,query_ref,hide=None):
    f=np.searchsorted(data.train,np.sort(fit))
    keys=bank['fit_codes'][f]
    sim=bank['visual'][np.ix_(query_rows,f)].astype(np.float64)
    if hide is not None:
        sim[keys[None,:]==hide[:,None]]=-10.
    ix=np.argsort(-sim,axis=1)[:,:12]
    s=np.take_along_axis(sim,ix,axis=1)
    w=np.exp(48*(s-s[:,:1]))
    w/=w.sum(1,keepdims=True)
    unique,inv=np.unique(keys,return_inverse=True)
    prob=np.zeros((len(ix),len(unique)))
    np.add.at(prob,(np.arange(len(ix))[:,None],inv[ix]),w)
    order=np.argsort(-prob,axis=1)
    winner=unique[order[:,0]]
    best=np.take_along_axis(prob,order[:,:2],axis=1)
    table=bank['table'][f]
    local=np.array([np.median(np.log(table[keys==k,2]/table[keys==k,0])) for k in unique])
    avail=unique>=0
    local[avail]=np.log(bank['pergram'][unique[avail]])
    top=local[order[:,0]]
    mix=prob@local
    spread=np.sqrt((prob*(local[None,:]-mix[:,None])**2).sum(1))
    effective=np.log(table[:,0])-np.log(bank['ref'][f,:,0]).mean(1)
    order_mass=np.argsort(effective[ix],axis=1)
    med=(np.take_along_axis(w,order_mass,axis=1).cumsum(1)<.5).sum(1).clip(max=11)
    mass=np.log(query_ref[:,0])+effective[ix[np.arange(len(ix)),order_mass[np.arange(len(ix)),med]]]
    implied=np.log(query_ref[:,1])-mass
    correct_text_sim=bank['text_scores'][query_rows,winner.clip(0)]
    external=bank['external_density'][query_rows]
    external_top=bank['external_top'][query_rows]
    features=np.column_stack((s[:,0],s[:,0]-s[:,1],s[:,0]-s[:,-1],best[:,0],best[:,0]-best[:,1],
        spread,abs(mix-implied),abs(top-implied),bank['external_similarity'][query_rows],
        bank['external_margin'][query_rows],correct_text_sim,abs(top-external),winner==external_top,
        np.log(query_ref[:,0]),np.log(query_ref[:,1])))
    return {'features':features,'mass':mass,'implied':implied,'top':top,'mix':mix,'external':external,
            'winner':winner,'external_top':external_top}


def calibrator(data,bank,fit,augmented,seed):
    # Nested food-level partitions keep each calibration image out of its voting gallery.
    groups=np.array_split(np.random.default_rng(seed).permutation(fit),4)
    xy=[]
    for held in groups:
        gallery=np.setdiff1d(fit,held)
        rows=np.flatnonzero(np.isin(bank['ids'],held))
        pos=np.searchsorted(data.train,bank['ids'][rows])
        ref=bank['ref'].reshape(-1,2)[rows]
        target=bank['fit_codes'][pos]
        known=np.isin(target,bank['fit_codes'][np.searchsorted(data.train,gallery)])
        def sample(q,r,t,present,hidden):
            out=observations(data,bank,gallery,q,r,hidden)
            # A separate target for "looks like a supported recipe" and "top code is exact".
            return out['features'],np.stack((present,out['winner']==t),axis=1)
        xy.append(sample(rows,ref,target,known,None))
        if augmented:
            eligible=known & ((pos%2)==(seed%2))
            if eligible.any():
                xy.append(sample(rows[eligible],ref[eligible],target[eligible],np.zeros(eligible.sum(),bool),target[eligible]))
    features=np.concatenate([p[0] for p in xy])
    labels=np.concatenate([p[1] for p in xy])
    return [make_pipeline(StandardScaler(),LogisticRegression(C=.12,max_iter=150)).fit(features,labels[:,t]) for t in (0,1)]


def candidate(out,models):
    supported,exact=[m.predict_proba(out['features'])[:,1] for m in models]
    raw=out['implied']
    top=out['top']
    mix=out['mix']
    ext=out['external']
    # The independent text bank can supply an untrained food recipe from the picture alone.
    source={'known-top':np.where(exact>.65,top,raw),
            'text-rescue':np.where(supported<.45,ext,np.where(exact>.65,top,raw)),
            'confidence-mix':supported*(exact*top+(1-exact)*mix)+(1-supported)*ext}
    return {k:(v-raw).clip(-.55,.55) for k,v in source.items()},supported,exact


def run():
    data=Development.load(PREPARED)
    bank=inputs(data)
    ref=bank['ref'].reshape(-1,2)
    ids=bank['ids']
    truth=data.targets[ids[:len(ref)],1]
    trials={k:[] for k in product((False,True),SCHEMES,STEPS)}
    for seed in (7,53):
        oof={}
        folds=[]
        for fit,held in data.folds(seed):
            h=np.flatnonzero(np.isin(ids,held))
            out=observations(data,bank,fit,h,ref[h])
            folds.append(h)
            for aug in (False,True):
                models=calibrator(data,bank,fit,aug,seed+108)
                deltas,_,_=candidate(out,models)
                for m,v in deltas.items():
                    oof.setdefault((aug,m),np.full(len(ref),np.nan))[h]=v
        for (aug,mode,step),runs in trials.items():
            energy=ref[:,1]*np.exp(step*oof[aug,mode])
            delta=abs(energy-truth)-abs(ref[:,1]-truth)
            runs.append({'mean':float(delta.mean()),'folds':[float(delta[h].mean()) for h in folds],
                         'high':float(delta[truth>=np.quantile(truth,.75)].mean()),
                         'drop_best':float(np.sort(delta.reshape(-1,3).mean(1))[1:].mean())})
    records=[]
    for (aug,mode,step),runs in trials.items():
        ok=all(r['mean']<0 and r['drop_best']<0 and r['high']<=0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        records.append({'augmented':aug,'method':mode,'step':step,'runs':runs,'eligible':ok,'mean':float(np.mean([r['mean'] for r in runs]))})
    choices={}
    for aug in (False,True):
        key='with-missing' if aug else 'natural-only'
        pool=[r for r in records if r['augmented']==aug]
        choices[key+'-locked']=min((r for r in pool if r['eligible']),key=lambda r:r['mean'],default=None)
        choices[key+'-nonzero']=min(pool,key=lambda r:r['mean'])
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'sources':bank['proof'],'choices':choices,
        'trials':records,'inner_held_food_splits':4,'dev_labels_in_choice':0,'historical_test_evaluations':0})
    file=prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(file)!=read_json(file.with_name('results.json'))['results']['locked']['ledger_sha256']:
        raise ValueError('Reference ledger changed.')
    anchor=open_ledger(file,data)
    query=anchor.reshape(-1,2)
    h=np.flatnonzero(np.isin(ids,data.val))
    out=observations(data,bank,data.train,h,query)
    routes={}
    for aug in (False,True):
        models=calibrator(data,bank,data.train,aug,115)
        routes[aug]=candidate(out,models)
    predictions={}
    for key,r in choices.items():
        p=query.copy()
        if r:
            p[:,1]*=np.exp(r['step']*routes[r['augmented']][0][r['method']])
        predictions[key]=p.reshape(anchor.shape)
    # Score the frozen predictions and reveal the real recipe and gram values only now.
    table,codes,_=prior.prior.workbook(data,data.val)
    lookup={c:i for i,c in enumerate(bank['codes'])}
    target=np.repeat(np.array([lookup.get(c,-100000) for c in codes]),VIEWS)
    known=np.isin(target,bank['fit_codes'])
    right=out['winner']==target
    gold_density=np.repeat(table[:,2]/table[:,0],VIEWS)
    diagnosis={}
    for key,mask in [('all',np.ones(len(h),bool)),('in-training',known),('absent',~known)]:
        density={k:float(abs(np.exp(out[k][mask])-gold_density[mask]).mean()) for k in ('top','mix','external','implied')}
        outcomes={}
        for method,p in predictions.items():
            prior_loss=abs(query[:,1]-np.repeat(table[:,2],VIEWS))
            error=abs(p.reshape(-1,2)[:,1]-np.repeat(table[:,2],VIEWS))
            outcomes[method]=float((error-prior_loss)[mask].mean())
        diagnosis[key]={'foods':int(mask.sum()//VIEWS),'gallery_exact':float(right[mask].mean()),
            'external_text_exact':float((out['external_top'][mask]==target[mask]).mean()),'density_mae':density,
            'energy_delta_kcal':outcomes}
    for aug,(deltas,supported,exact) in routes.items():
        diagnosis['calibration-'+str(aug)]={'in_library_auc':float(roc_auc_score(known,supported)),
            'top_exact_auc':float(roc_auc_score(right,exact)),'in_library_brier':float(np.mean((supported-known)**2)),
            'mean_known_vs_absent':[float(supported[v].mean()) for v in (known,~known)],
            'flagged_absent_sensitivity':float((supported[~known]<.45).mean()),'flagged_present_fraction':float((supported[known]<.45).mean())}
    results={}
    for key,p in predictions.items():
        path=OUTPUT/(key+'-predictions.csv')
        save_predictions(path,data,p,data.val)
        np.testing.assert_array_equal(p,open_ledger(path,data))
        results[key]={'metrics':metrics(data,p,data.val),'paired':paired(data,anchor,p),'sha256':sha256(path),
                      'photos_edited':int((abs(p[...,1]-anchor[...,1])>1.e-8).sum())}
    atomic_json(OUTPUT/'results.json',{'training_lock_sha256':sha256(lock),'diagnostics':diagnosis,'outputs':results,
        'external_items':len(bank['codes']),'training_codes':len(np.unique(bank['fit_codes'])),
        'reference':metrics(data,anchor,data.val),'historical_test_evaluations':0})
    print('Open-set gallery',diagnosis,{k:v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    run()
