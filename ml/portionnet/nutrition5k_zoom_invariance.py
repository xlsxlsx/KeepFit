"""Let native and zoomed-out RGB views share one dish's loss weight, then test them on new days."""

import csv
import numpy as np
from scipy.linalg import cho_factor,cho_solve

from . import nutrition5k_capture_shift as external
from . import nutrition5k_zoom_features as images
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


model,study,OUTPUT=images.model,images.study,images.OUTPUT
STRENGTHS=(.15,.40)
PANELS=('grams','direct','all')
BASE='native'


def blocks(x,f,all_rows):
    out={}
    for key,features in x.items():
        if key=='recipe':
            continue
        center=features[f].mean(0)
        a=features[all_rows]-center
        k=a@a.T
        scale=k.diagonal()[:len(f)].mean().clip(1.e-8)
        out[key]=k/scale
    return out


def kernel(block,n,kind):
    if kind=='linear':
        return block
    diag=block.diagonal()
    if kind=='quadratic':
        return block+.5*block**2/(1+diag[:,None])/(1+diag[None,:])
    distance=np.maximum(diag[:,None]+diag[None,:]-2*block,0)
    width=np.median(distance[np.triu_indices(n,1)]).clip(.01)
    return block+np.exp(-(3. if kind=='local' else 1.)*distance/width)


def amount_interaction(parts,n):
    def normalized_block(k):
        scale=np.sqrt(1+k.diagonal())
        b=k/(scale[:,None]*scale[None,:])
        return b/b.diagonal()[:n].mean().clip(1.e-6)
    gram=normalized_block(parts['mirror-average'])*normalized_block(parts['geometry'])
    return gram/gram.diagonal()[:n].mean().clip(1.e-6)


def forecasts(x,f,q,pair_row,labels,setup,control=False):
    n=len(f)
    paired=np.flatnonzero(pair_row[f]>=0)
    companion=f[paired] if control else pair_row[f[paired]]
    domain=np.r_[f,companion,q]
    parts=blocks(x,f,domain)
    extra=amount_interaction(parts,n)
    end=n+len(companion)
    heads={}
    for t,(head,branches) in enumerate(model.kernels.HEADS.items()):
        _,kind,penalty=setup['shape'][head]
        system=kernel(sum(parts[b] for b in branches)/len(branches),n,kind)
        _,branch,*mix=setup['food'][head]
        if mix:
            system=(1-mix[0])*system+mix[0]*kernel(parts[branch],n,kind)
        if head=='grams':
            system=system+.35*extra
        root=np.sqrt(labels[f,t])
        mean=root.mean()
        def fit(indices,y,w):
            a=system[np.ix_(indices,indices)].copy()
            a.flat[::len(a)+1]+=penalty/w
            coeff=cho_solve(cho_factor(a,check_finite=False),y-mean,check_finite=False)
            return (mean+system[end:,indices]@coeff).clip(0.)**2
        heads[head,BASE]=fit(np.arange(n),root,np.ones(n))
        for weight in STRENGTHS:
            w=np.ones(end)
            w[paired]=1-weight
            w[n:]=weight
            heads[head,weight]=fit(np.arange(end),np.r_[root,root[paired]],w)
    def blend(panel,weight):
        g,d,p=[heads[h,weight if panel=='all' or panel==h else BASE] for h in model.kernels.HEADS]
        return study.mass.edit(p,g,d,d,setup['blend'])
    out={BASE:blend('all',BASE)}
    out.update({f'{p}/{w}':blend(p,w) for w in STRENGTHS for p in PANELS})
    return out


def run():
    train,held,idx,dates=images.cohorts()
    sel=read_json(OUTPUT/'selection.json')
    paired_ids=sel['paired_training_dishes']+sel['held_dishes']
    assert paired_ids==[train[i] for i in idx]+held and sel['code']==sha256(images.__file__)
    folder=OUTPUT/'paired-features'
    with np.load(folder/'features.npz') as a:
        assert sha256(folder/'features.npz')==read_json(folder/'feature-source.json')['sha256']
        np.testing.assert_array_equal(a['ids'],paired_ids)
        zoom={b:a[b].astype(float) for b in model.source.BRANCHES}
    with np.load(folder/'food-features.npz') as a:
        assert sha256(folder/'food-features.npz')==read_json(folder/'features.json')['file']
        np.testing.assert_array_equal(a['ids'],paired_ids)
        zoom['recipe']=a['recipe'].astype(float)
        zoom['mirror-average']=(zoom['recipe']+a['flipped'].astype(float))/2
    cfg=read_json(study.coverage.OUTPUT/'selection.json')
    phone_ids,phone=external.foreign_features(cfg['before'][0])
    native=model.source.training_features(train+held)
    x={k:np.concatenate((native[k],phone[k][1:],zoom[k])) for k in native}
    n,nh,npair=len(train),len(held),len(idx)
    phone_rows=np.arange(n+nh,n+nh+len(phone_ids)-1)
    start=phone_rows[-1]+1
    pair_row=np.full(n+nh,-1,dtype=int)
    pair_row[np.r_[idx,np.arange(n,n+nh)]]=start+np.arange(len(paired_ids))
    parent=read_json(model.OUTPUT/'training-lock.json')
    assert parent['locked']==['geometry',.35,'grams']
    setup=parent['setup']
    train_records,invalid=study.real.food_records(set(train))
    assert not invalid
    labels=study.mass.targets(train,train_records)
    runs={}
    for seed in (7,53):
        folds=[]
        oof,zout={},{}
        for days in np.array_split(np.random.default_rng(seed).permutation(np.unique(dates)),5):
            held_day=np.isin(dates,days)
            f,q=np.flatnonzero(~held_day),np.flatnonzero(held_day)
            eval_pairs=q[pair_row[q]>=0]
            rows=np.r_[q,pair_row[eval_pairs]]
            preds=forecasts(x,f,rows,pair_row,labels,setup)
            for k,p in preds.items():
                oof.setdefault(k,np.full(n,np.nan))[q]=p[:len(q)]
                zout.setdefault(k,np.full(n,np.nan))[eval_pairs]=p[len(q):]
            folds.append(q)
        for k,p in oof.items():
            d=abs(p-labels[:,2])-abs(oof[BASE]-labels[:,2])
            zd=abs(zout[k][idx]-labels[idx,2])-abs(zout[BASE][idx]-labels[idx,2])
            drift=abs(zout[k][idx]-p[idx])-abs(zout[BASE][idx]-oof[BASE][idx])
            runs.setdefault(k,[]).append({'native_delta':float(d.mean()),'padded_delta':float(zd.mean()),
                 'drift_delta':float(drift.mean()),'large_native':float(d[labels[:,2]>=np.quantile(labels[:,2],.75)].mean()),
                 'native_wins':int(sum(d[v].mean()<0 for v in folds))})
    options=[k for k in runs if k!=BASE]
    stable=[k for k in options if all(v['native_delta']<0 and v['padded_delta']<0 and v['drift_delta']<0
            and v['large_native']<=0 and v['native_wins']>=4 for v in runs[k])]
    joint=lambda k:np.mean([v['native_delta']+v['padded_delta'] for v in runs[k]])
    best=min(options,key=joint)
    locked=min(stable,key=joint,default=BASE)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'parent':sha256(model.OUTPUT/'training-lock.json'),'selection':sha256(OUTPUT/'selection.json'),
                      'native_weight_preserved_per_dish':True,'locked':locked,'best_augmented':best,'qualified':stable,'folds':runs})
    print('Locked rule:',locked,'training-selected augmented comparison:',best,flush=True)
    q=np.r_[np.arange(n,n+nh),pair_row[n:],phone_rows]
    final=forecasts(x,np.arange(n),q,pair_row,labels,setup)
    dup=forecasts(x,np.arange(n),q,pair_row,labels,setup,True)
    for p in dup.values():
        np.testing.assert_allclose(p,dup[BASE],rtol=1.e-9,atol=1.e-7)
    with (model.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as stream:
        baseline={r['dish']:float(r['locked']) for r in csv.DictReader(stream)}
    np.testing.assert_allclose(final[BASE][:nh],[baseline[k] for k in held],rtol=1.e-9,atol=1.e-7)
    rows=[]
    for i,(p,k) in enumerate([*(('native',k) for k in held),*(('padded',k) for k in held),*(('phone',k) for k in phone_ids[1:])]):
        rows.append({'dish':k,'view':p,'base':float(final[BASE][i]),'same_view_repeat':float(dup[best][i]),
                     'locked':float(final[locked][i]),'trained_on_zoom':float(final[best][i])})
    ledger=OUTPUT/'predictions.csv'
    save_csv(ledger,rows)
    known,excluded=study.real.food_records(set(held))
    valid=np.array([i for i,k in enumerate(held) if k in known])
    real=study.mass.targets([held[i] for i in valid],known)[:,2]
    external_results=read_json(model.source.OUTPUT/'results.json')
    targets={r['dish_id']:r['true_kcal'] for r in external_results['rows']}
    phone_y=np.array([targets[k] for k in phone_ids[1:]])
    held_dates=np.array([study.real.frame_date(held[i]) for i in valid])
    old=np.isin([held[i] for i in valid],cfg['before'])
    methods={k:final[v] for k,v in [('base',BASE),('locked',locked),('trained_on_zoom',best)]}
    summaries={}
    for key,mask in [('old',old),('later',~old),('all',np.ones(len(valid),bool))]:
        summaries[key]={}
        for m,p in methods.items():
            a,b=p[valid][mask],p[nh+valid][mask]
            y=real[mask]
            summaries[key][m]={'native':model.source.score(y,a),'padded':model.source.score(y,b),
                              'drift_mae_kcal':float(abs(a-b).mean()),
                              'paired_date_ci95_native':study.real.by_date_ci(abs(a-y)-abs(final[BASE][valid][mask]-y),held_dates[mask]),
                              'paired_date_ci95_padded':study.real.by_date_ci(abs(b-y)-abs(final[BASE][nh+valid][mask]-y),held_dates[mask]),
                              'paired_date_ci95_drift':study.real.by_date_ci(abs(b-a)-abs(final[BASE][nh+valid][mask]-final[BASE][valid][mask]),held_dates[mask])}
    summaries['phone']={k:model.source.score(phone_y,p[2*nh:]) for k,p in methods.items()}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'ledger':sha256(ledger),'paired_training':npair,
        'valid_held':len(valid),'invalid_held':excluded,'phone':len(phone_y),'scores':summaries,
        'repeat_control_max_difference':max(float(abs(p-dup[BASE]).max()) for p in dup.values())})
    print(summaries['all'],summaries['phone'],flush=True)


if __name__=='__main__':
    run()
