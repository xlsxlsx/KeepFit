"""Weight large physical calorie errors explicitly and calibrate against independent mass and density heads."""

from itertools import product
import csv
import numpy as np
from scipy.linalg import cho_factor,cho_solve

from . import nutrition5k_whole_dish_kernels as nonlinear
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


study=nonlinear.study
OUTPUT=study.OUTPUT.parent/'real-absolute-kcal-v1'


def weighted(K,Q,y,form,rule):
    # A square-root residual represents fewer kcal on a small plate than on a large plate.
    # Abs(sqrt(yhat)-sqrt(y)) * (sqrt(yhat)+sqrt(y)) is exactly the absolute kcal error.
    truth=np.sqrt(y) if form=='root' else y
    mu=truth.mean()
    residual=truth-mu
    weights=np.ones(len(y))
    for j in range(5):
        alpha=cho_solve(cho_factor(K+.1*np.diag(1./weights),check_finite=False),residual,check_finite=False)
        if rule=='squared' or j==4:
            prediction=(mu+Q@alpha).clip(0.)
            return prediction**2 if form=='root' else prediction
        fit=(mu+K@alpha).clip(0.)
        if form=='root':
            scale=(fit+truth).clip(1.)
        else:
            scale=np.ones(len(fit))
        # A smooth approximation avoids the unbounded weights of 1/|residual| at zero.
        gap=abs(fit-truth)
        floor=np.quantile(gap,.50 if rule=='smooth-median' else .75).clip(.1)
        update=scale/np.sqrt(gap**2+floor**2)
        weights=(update/update.mean()).clip(.16,5.)


def fit_heads(x,f,q,y,config):
    parts=nonlinear.kernel_parts(x,f,q)
    heads={}
    for t,h in enumerate(nonlinear.HEADS):
        _,kind,penalty=config[h]
        K,Q=nonlinear.kernels(parts,nonlinear.HEADS[h])[kind]
        if h=='direct':
            for form,loss in product(('root','raw'),('squared','smooth-median','smooth-upper')):
                heads[form+'/'+loss]=weighted(K,Q,y[:,t],form,loss)
        else:
            root=np.sqrt(y[:,t])
            coeff=cho_solve(cho_factor(K+penalty*np.eye(len(K)),check_finite=False),root-root.mean(),check_finite=False)
            heads[h]=(root.mean()+Q@coeff).clip(0.)**2
    return heads


def guess(heads,kind,blend,gate):
    # Compare means in log-kcal with the same bounded adjustment as the prior.
    direct=heads[kind]
    product=(heads['grams']*heads['density']).clip(.1)
    delta=np.log(product/direct.clip(.1)).clip(-.7,.7)
    if gate=='increase':
        delta=delta.clip(min=0.)
    elif gate=='decrease':
        delta=delta.clip(max=0.)
    return direct*np.exp(blend*delta)


def run():
    cfg=read_json(study.coverage.OUTPUT/'selection.json')
    plan=read_json(study.full.OUTPUT/'training-pool.json')
    params=read_json(nonlinear.OUTPUT/'training-lock.json')['choices']
    assert params['direct'][2]==.1
    train=sorted(plan['old_training']+plan['new_ids'])
    eval_ids=cfg['before']+cfg['new_dates']
    names=train+eval_ids
    bank={}
    for folder in (study.plate.OUTPUT,study.coverage.unseen.OUTPUT,study.coverage.OUTPUT,study.full.OUTPUT):
        path=folder/'features.npz'
        if sha256(path)!=read_json(folder/'feature-source.json')['sha256']:
            raise ValueError('Training or scoring image cache changed.')
        with np.load(path) as z:
            bank.update({k:{m:z[m][i].astype(float) for m in ('global','quantity','geometry')} for i,k in enumerate(z['ids'].tolist())})
    x={m:np.stack([bank[k][m] for k in names]) for m in ('global','quantity','geometry')}
    records,invalid=study.real.food_records(set(train))
    assert not invalid
    y=study.mass.targets(train,records)
    dates=np.array([study.real.frame_date(k) for k in train])
    days=np.unique(dates)
    runs={}
    baseline=('root/squared',.125,'both')
    for seed in (7,53):
        folds=[]
        oof={}
        for group in np.array_split(np.random.default_rng(seed).permutation(days),5):
            q=np.isin(dates,group)
            out=fit_heads(x,np.flatnonzero(~q),np.flatnonzero(q),y[~q],params)
            for k,v in out.items():
                oof.setdefault(k,np.full(len(train),np.nan))[q]=v
            folds.append(q)
        origin=abs(guess(oof,*baseline)-y[:,2])
        variants=product((k for k in oof if k not in ('grams','density')), (.125,.375,.75),('both','increase','decrease'))
        for k in variants:
            delta=abs(guess(oof,*k)-y[:,2])-origin
            by_day=np.array([delta[dates==d].mean() for d in days])
            largest=days[np.argmin([delta[dates==d].sum() for d in days])]
            runs.setdefault(k,[]).append({'mae':float((delta+origin).mean()),'difference':float(delta.mean()),
                'large':float(delta[y[:,2]>=np.quantile(y[:,2],.75)].mean()),'drop_day':float(delta[dates!=largest].mean()),
                'folds_better':sum(float(delta[q].mean())<0 for q in folds),'days_improved':int((by_day<0).sum())})
    eligible=[k for k,tests in runs.items() if all(r['difference']<0 and r['drop_day']<0 and r['large']<=0
                                                 and r['folds_better']>=4 for r in tests)]
    choices={'locked':min(eligible,key=lambda k:np.mean([r['mae'] for r in runs[k]]),default=baseline),
             'training-best':min(runs,key=lambda k:np.mean([r['mae'] for r in runs[k]])),'reference':baseline}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'previous':sha256(nonlinear.OUTPUT/'training-lock.json'),
                'choices':choices,'trials':[{'rule':k,'runs':v} for k,v in runs.items()],'training_dishes':len(train),
                'separate_groupings':[7,53]})
    out=fit_heads(x,np.arange(len(train)),np.arange(len(train),len(names)),y,params)
    pred={k:guess(out,*rule) for k,rule in choices.items()}
    with (nonlinear.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as stream:
        ref={r['dish']:float(r['selected']) for r in csv.DictReader(stream)}
    np.testing.assert_allclose(pred['reference'],[ref[k] for k in eval_ids],atol=1.e-8)
    file=OUTPUT/'single-photo-kcal.csv'
    save_csv(file,[{'dish':k,**{n:v[i] for n,v in pred.items()}} for i,k in enumerate(eval_ids)])
    labels,excluded=study.real.food_records(set(eval_ids))
    valid=np.array([k in labels for k in eval_ids])
    truth=study.mass.targets([k for k in eval_ids if k in labels],labels)[:,2]
    old=np.isin(eval_ids,cfg['before'])[valid]
    date=np.array([study.real.frame_date(k) for k in eval_ids])[valid]
    results={}
    for name,g in [('original',old),('unseen',~old),('all',np.ones(len(truth),bool))]:
        results[name]={}
        for k,p in pred.items():
            v=p[valid][g]
            diff=abs(v-truth[g])-abs(pred['reference'][valid][g]-truth[g])
            results[name][k]={**study.real.score(v,truth[g]),'paired_change_ci95':study.real.by_date_ci(diff,date[g])}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'csv':sha256(file),'scores':results,'excluded':excluded})
    print(choices,results['all']['locked'],flush=True)


if __name__=='__main__':
    run()
