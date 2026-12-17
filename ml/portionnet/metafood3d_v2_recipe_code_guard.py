"""Correct only the food-energy estimate when a one-photo recipe-code range disagrees with it."""

from itertools import product

import numpy as np

from . import metafood3d_v2_shell_mass_recipe as prior
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=prior.OUTPUT.parent/'portionnet-recipe-code-guard-v1'
MODES=('reference-bias','portion-point','portion-interval','confident-code')
GUARDS=('all','protect-large','only-lower')
STEPS=(.125,.25,.5)


def weighted_quantile(values,weights,level):
    order=np.argsort(values)
    for_row=(weights[:,order].cumsum(1)<level).sum(1).clip(0,len(order)-1)
    return values[order[for_row]]


def forecast(data,inputs,fit,held,train_ref,query_ref):
    rgb,recipes,ids,slots,table,codes,survey=inputs
    q=np.flatnonzero(np.isin(ids,held))
    pos=np.searchsorted(data.train,fit)
    a=prior.ruler.gallery(rgb,fit,ids[q],slots[q])
    b=prior.ruler.gallery(recipes,fit,ids[q],slots[q])
    kernel=tuple(.5*(a[i]+b[i]) for i in (0,1))
    weights=prior.ruler.solve(kernel,np.eye(len(fit))).clip(min=0)
    selected=np.argpartition(-weights,11,axis=1)[:,:12]
    subset=np.zeros_like(weights)
    np.put_along_axis(subset,selected,np.take_along_axis(weights,selected,axis=1),axis=1)
    weights=subset/subset.sum(1,keepdims=True)
    mass=np.log(table[pos,0])
    energy_density=np.log(table[pos,2])-mass
    effective=np.log(train_ref[pos]).mean(1)
    # The effective grams per predicted mL are estimated exclusively from other training foods.
    gram_per_estimated_ml=mass-effective[:,0]
    query_mass=np.log(query_ref[:,0])+weighted_quantile(gram_per_estimated_ml,weights,.5)
    implicit=np.log(query_ref[:,1])-query_mass
    keys,inverse=np.unique(codes[pos],return_inverse=True)
    prob=weights@np.eye(len(keys))[inverse]
    local=np.array([np.median(energy_density[inverse==j]) for j in range(len(keys))])
    official=np.array([np.log(survey[k]['kcal_g']) if survey.get(k,{}).get('kcal_g') else local[i] for i,k in enumerate(keys)])
    middles=prob@official
    refs=weighted_quantile(effective[:,1]-mass,weights,.5)
    pick=prob.argmax(1)
    low,high=(weighted_quantile(official,prob,g) for g in (.1,.9))
    shifts={'reference-bias':middles-refs,'portion-point':middles-implicit,
            'portion-interval':np.clip(implicit,low,high)-implicit,
            'confident-code':np.where((prob.max(1)>=.5)|(high-low<=.25),official[pick]-implicit,0.)}
    # Break the food-code pairing inside the fit category while retaining the visual votes and masses.
    perm=prior.ruler.physical.visible.shuffled_group_rows(data,fit)
    wrong_prob=weights@np.eye(len(keys))[inverse[perm]]
    wrong_mid=wrong_prob@official
    wlow,whigh=(weighted_quantile(official,wrong_prob,g) for g in (.1,.9))
    other={'reference-bias':wrong_mid-refs,'portion-point':wrong_mid-implicit,
           'portion-interval':np.clip(implicit,wlow,whigh)-implicit,
           'confident-code':np.where((wrong_prob.max(1)>=.5)|(whigh-wlow<=.25),official[wrong_prob.argmax(1)]-implicit,0.)}
    return q,shifts,other,query_mass,middles,implicit


def apply(energy,delta,step,guard,cut):
    x=delta.clip(-.55,.55)
    if guard=='protect-large':
        x=np.where((energy>cut)&(x<0),0.,x)
    elif guard=='only-lower':
        x=x.clip(max=0.)
    return energy*np.exp(step*x)


def run():
    data=Development.load(PREPARED)
    table,codes,digest=prior.workbook(data,data.train)
    survey,_=prior.usda.survey_foods()
    bg=prior.ruler.physical.pose.load(data)
    rgb,_,rgb_hash=prior.ruler.physical.visible.visual.rgb_inputs(data)
    recipes,recipe_info=prior.recipe.verify_features(data,prior.recipe.IR_FEATURES,768,['recipe_crop'])
    ids,slots=bg['ids'],bg['slots']
    features=rgb[0],recipes[0],ids,slots,table,codes,survey
    ref,proof=prior.ruler.physical.parent.training_reference(data)
    flat=ref.reshape(-1,2)
    truth=data.targets[ids[:len(flat)],1]
    trials={k:[] for k in product(MODES,GUARDS,STEPS)}
    for seed in prior.ruler.physical.pose.SEEDS:
        cross={}
        thresholds=np.empty(len(flat))
        folds=[]
        for fit,held in data.folds(seed):
            q=np.flatnonzero(np.isin(ids[:len(flat)],held))
            rows,change,_,_,_,_=forecast(data,features,fit,held,ref,flat[q])
            np.testing.assert_array_equal(rows,q)
            for k,v in change.items():
                cross.setdefault(k,np.full(len(flat),np.nan))[q]=v
            thresholds[q]=np.quantile(ref[np.searchsorted(data.train,fit),:,1],.75)
            folds.append(q)
        for (mode,guard,step),runs in trials.items():
            pred=apply(flat[:,1],cross[mode],step,guard,thresholds)
            delta=abs(pred-truth)-abs(flat[:,1]-truth)
            by_food=delta.reshape(-1,3).mean(1)
            runs.append({'mean':float(delta.mean()),'folds':[float(delta[i].mean()) for i in folds],
                         'upper_quarter':float(delta[truth>=np.quantile(truth,.75)].mean()),
                         'drop_best':float(np.sort(by_food)[1:].mean())})
    options=[]
    for (mode,guard,step),runs in trials.items():
        passed=all(r['mean']<0 and r['drop_best']<0 and r['upper_quarter']<=0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
        options.append({'mode':mode,'guard':guard,'step':step,'runs':runs,'qualified':passed,'mean':float(np.mean([r['mean'] for r in runs]))})
    choose={name:min((r for r in options if r['qualified'] or name=='nonzero'),key=lambda r:r['mean'],default=None)
            for name in ('locked','nonzero')}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'base':proof,'workbook':digest,
                      'rgb':rgb_hash,'recipe':recipe_info['sha256'],'usda':sha256(prior.usda.USDA),
                      'options':options,'choices':choose,'development_labels_in_selection':0})
    p=prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(p)!=read_json(prior.ruler.physical.parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('Anchor changed.')
    base=open_ledger(p,data)
    q,correct,wrong,mass,pergram,implicit=forecast(data,features,data.train,data.val,ref,base.reshape(-1,2))
    results={}
    for name,r in (choose|{'wrong-code-control':choose['nonzero']}).items():
        prediction=base.copy()
        if r:
            shifts=wrong if name=='wrong-code-control' else correct
            prediction[...,1]=apply(base[...,1],shifts[r['mode']].reshape(base.shape[:2]),r['step'],r['guard'],np.quantile(ref[...,1],.75))
        ledger=OUTPUT/(name+'-predictions.csv')
        save_predictions(ledger,data,prediction,data.val)
        np.testing.assert_array_equal(prediction,open_ledger(ledger,data))
        results[name]={'metrics':metrics(data,prediction,data.val),'paired':paired(data,base,prediction),
                       'edited':int((abs(prediction[...,1]-base[...,1])>1.e-7).sum()),'ledger_sha256':sha256(ledger)}
    dev_table,_,_=prior.workbook(data,data.val)
    real=np.repeat(dev_table[:,0],VIEWS)
    energy=np.repeat(dev_table[:,2],VIEWS)
    oracle={'true-density-estimated-grams':float(abs(np.exp(mass)*(energy/real)-energy).mean()),
            'true-grams-photo-code':float(abs(real*np.exp(pergram)-energy).mean()),
            'estimated-grams-and-photo-code':float(abs(np.exp(mass+pergram)-energy).mean()),
            'parent-density-mae-kcal-g':float(abs(np.exp(implicit)-energy/real).mean()),
            'photo-code-density-mae-kcal-g':float(abs(np.exp(pergram)-energy/real).mean()),
            'estimated-mass-mae-g':float(abs(np.exp(mass)-real).mean())}
    atomic_json(OUTPUT/'results.json',{'training_lock_sha256':sha256(lock),'outputs':results,'diagnostic':oracle,
                'historical_test_evaluations':0})
    print('Energy code guard', [(k,v['metrics']['selection_score']) for k,v in results.items()],choose,oracle,flush=True)


if __name__=='__main__':
    run()
