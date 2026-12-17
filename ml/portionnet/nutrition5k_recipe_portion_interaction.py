"""Learn whether the effect of food area depends on its appearance, using one photo at inference."""

import csv
from itertools import product
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import nutrition5k_external_camera as source
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


recipe,study = source.recipe,source.study
kernels = recipe.kernels
OUTPUT = recipe.OUTPUT.parent/'real-recipe-portion-interaction-v1'
AMOUNTS = ('geometry','quantity')
STRENGTHS = (.025,.10,.35)
PANELS = ('direct','grams','density','all')


def normalized_block(part):
    k,q,diag = part
    feature_scale = np.sqrt(1+k.diagonal())
    k = k / feature_scale / feature_scale[:,None]
    q = q / feature_scale / np.sqrt(1+diag)[:,None]
    typical = np.mean(k.diagonal()).clip(.000001)
    return k/typical,q/typical


def readout(parts, choices, head, y):
    form,ridge = choices['shape'][head][1:]
    k,q = kernels.kernels(parts,kernels.HEADS[head])[form]
    _,branch,*alpha = choices['food'][head]
    if alpha:
        food,test = kernels.kernels(parts,(branch,))[form]
        w = alpha[0]
        k,q = (1-w)*k+w*food,(1-w)*q+w*test
    k = k.copy()
    k.flat[::len(k)+1] += ridge
    root = np.sqrt(y)
    def fit(train,test):
        offset = root.mean()
        coef = cho_solve(cho_factor(train,check_finite=False),root-offset,check_finite=False)
        return (offset+test@coef).clip(0.)**2
    return k,q,fit


def compare(x,f,q,actual,dates,setup,logic='matched'):
    parts = kernels.kernel_parts(x,f,q)
    food,test = normalized_block(parts['mirror-average'])
    if logic=='wrong-food':
        # Shuffle training recipe descriptors within date, preserving the distribution of portions.
        rng = np.random.default_rng(2841)
        idx = np.arange(len(f))
        for day in np.unique(dates[f]):
            loc = np.flatnonzero(dates[f]==day)
            idx[loc] = rng.permutation(loc)
        food,test = food[np.ix_(idx,idx)],test[:,idx]
    interactions = {}
    for name in AMOUNTS:
        area,area_test = normalized_block(parts[name])
        if logic=='additive':
            extra,query = .5*(food+area),.5*(test+area_test)
        else:
            extra,query = food*area,test*area_test
        # Match average training variance for product, additive and shuffled controls.
        norm = np.mean(extra.diagonal()).clip(.000001)
        interactions[name] = extra/norm,query/norm
    heads = {}
    for t,head in enumerate(kernels.HEADS):
        k,v,fit = readout(parts,setup,head,actual[f,t])
        heads[head,'original'] = fit(k,v)
        for (branch,(extra,query)),weight in product(interactions.items(),STRENGTHS):
            heads[head,(branch,weight)] = fit(k+weight*extra,v+weight*query)
    def total(key,panel):
        grams,density,direct = [heads[h,key if panel=='all' or panel==h else 'original'] for h in kernels.HEADS]
        return study.mass.edit(direct,grams,density,density,setup['blend'])
    out = {'original':total('original','all')}
    for branch,weight,panel in product(AMOUNTS,STRENGTHS,PANELS):
        out[branch,weight,panel] = total((branch,weight),panel)
    return out


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    plan = read_json(study.full.OUTPUT/'training-pool.json')
    coverage = read_json(study.coverage.OUTPUT/'selection.json')
    train = sorted(plan['old_training']+plan['new_ids'])
    held = coverage['before']+coverage['new_dates']
    assert len(train)==905 and len(set(train+held))==len(train)+len(held)
    x = source.training_features(train+held)
    food_lock = recipe.OUTPUT/'training-lock.json'
    shape_lock = kernels.OUTPUT/'training-lock.json'
    assert sha256(shape_lock)==read_json(food_lock)['old_readout']
    setup = {'shape':read_json(shape_lock)['choices'],'food':read_json(food_lock)['choices'],'blend':coverage['blend']}
    train_records,invalid = study.real.food_records(set(train))
    assert not invalid
    actual = study.mass.targets(train,train_records)
    dates = np.array([study.real.frame_date(k) for k in train+held])
    all_train = np.arange(len(train))
    assert not set(dates[all_train])&set(dates[len(train):])
    training = {}
    for seed in (7,53):
        folds,full = [],{}
        for days in np.array_split(np.random.default_rng(seed).permutation(np.unique(dates[all_train])),5):
            selected = np.isin(dates[all_train],days)
            f,q = all_train[~selected],all_train[selected]
            folds.append(q)
            for k,v in compare(x,f,q,actual,dates,setup).items():
                full.setdefault(k,np.full(len(train),np.nan))[q] = v
        base = np.abs(full['original']-actual[:,2])
        for k,v in full.items():
            if k=='original':
                continue
            delta = abs(v-actual[:,2])-base
            training.setdefault(k,[]).append({'mean':float(delta.mean()),'large':float(delta[actual[:,2]>=np.quantile(actual[:,2],.75)].mean()),
                'improved_folds':sum(float(delta[q].mean())<0 for q in folds),
                'drop_best':float(np.sort(delta)[1:].mean())})
    qualified = [k for k,v in training.items() if all(s['mean']<0 and s['large']<=0 and s['improved_folds']>=4 and s['drop_best']<0 for s in v)]
    loss = lambda k: np.mean([s['mean'] for s in training[k]])
    locked = min(qualified,key=loss,default='original')
    best = min(training,key=loss)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'recipe_lock':sha256(food_lock),'readout_lock':sha256(shape_lock),
                      'train_pool':sha256(study.full.OUTPUT/'training-pool.json'),'setup':setup,'qualified':qualified,
                      'locked':locked,'best_nonzero':best,'cross_validation':[{'option':k,'delta':v} for k,v in training.items()]})
    q = np.arange(len(train),len(train)+len(held))
    matched = compare(x,all_train,q,actual,dates,setup)
    reference = recipe.OUTPUT/'single-photo-kcal.csv'
    assert sha256(reference)==read_json(recipe.OUTPUT/'results.json')['predictions']
    with reference.open(encoding='utf-8',newline='') as f:
        control = {r['dish']:float(r['locked']) for r in csv.DictReader(f)}
    np.testing.assert_allclose(matched['original'],[control[k] for k in held],atol=1.e-8)
    challenge = best if locked=='original' else locked
    out = {'parent':matched['original'],'locked':matched[locked],'force':matched[best]}
    for other in ('wrong-food','additive'):
        out[other] = compare(x,all_train,q,actual,dates,setup,other)[challenge]
    dest = OUTPUT/'single-photo-kcal.csv'
    save_csv(dest,[{'dish':k,**{n:float(v[i]) for n,v in out.items()}} for i,k in enumerate(held)])
    target,invalid = study.real.food_records(set(held))
    valid = np.array([k in target for k in held])
    truth = study.mass.targets([k for k in held if k in target],target)[:,2]
    subset = np.isin(held,coverage['before'])[valid]
    metrics = {}
    for name,group in [('original',subset),('unseen',~subset),('all',np.ones(len(truth),bool))]:
        metrics[name] = {}
        for model,raw in out.items():
            p,y = raw[valid][group],truth[group]
            delta = abs(p-y)-abs(out['parent'][valid][group]-y)
            metrics[name][model] = {**study.real.score(p,y),'ci95_mae_vs_parent':study.real.by_date_ci(delta,dates[q][valid][group]),
                                    'count_better':int((delta<-.000001).sum())}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'ledger':sha256(dest),'scores':metrics,'control_rule':challenge,
               'input_invalid':invalid,'qualified':len(qualified),'train':len(train),'valid_evaluation':len(truth)})
    print(locked,best,metrics['all'],flush=True)


if __name__=='__main__':
    run()
