"""Add a Recipe1M-pretrained food appearance encoder to the amount-aware single-photo model."""

from pathlib import Path
from itertools import product
import csv
import numpy as np
from PIL import Image
import torch
from scipy.linalg import cho_factor,cho_solve

from . import metafood3d_v2_irclip_large as ir
from . import nutrition5k_whole_dish_kernels as kernels
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


study=kernels.study
OUTPUT=study.OUTPUT.parent/'real-recipe-camera-v1'


@torch.inference_mode()
def image_features(ids,paths,hashes):
    file=OUTPUT/'food-features.npz'
    source=OUTPUT/'features.json'
    if file.exists() and source.exists():
        st=read_json(source)
        if st['hashes']==hashes and sha256(file)==st['file'] and st['source']==sha256(__file__):
            with np.load(file) as z:
                np.testing.assert_array_equal(z['ids'],ids)
                return z['recipe'].astype(float),z['flipped'].astype(float)
    net=ir.load_vision(ir.WEIGHTS,torch.device('cuda'))
    config=read_json(ir.SOURCES/'preprocessor_config.json')
    mean,std=[torch.tensor(config[k],device='cuda')[None,:,None,None] for k in ('image_mean','image_std')]
    results=[[],[]]
    for start in range(0,len(ids),12):
        pictures=[]
        for k in ids[start:start+12]:
            with Image.open(paths[k]) as frame:
                w,h=frame.size
                # One fixed region based on the original rig's plate proposal prior.
                image=frame.convert('RGB').crop((int(.23*w),int(.02*h),int(.98*w),int(.99*h)))
                pictures.append(np.asarray(image.resize((ir.SIZE,ir.SIZE),Image.Resampling.BICUBIC)))
        rgb=torch.as_tensor(np.stack(pictures),device='cuda').permute(0,3,1,2)
        x=((rgb.float()/255.-mean)/std).to(torch.bfloat16)
        for j,b in enumerate((x,x.flip((-1,)))):
            _,v=net(b)
            results[j].append(torch.nn.functional.normalize(v,dim=-1).cpu().numpy())
    a,b=[np.concatenate(v) for v in results]
    np.savez_compressed(file,ids=ids,recipe=a,flipped=b)
    atomic_json(source,{'hashes':hashes,'file':sha256(file),'source':sha256(__file__),'weights':ir.WEIGHT_SHA,
                'notes':'Food embeddings from one fixed camera plate crop, with an optional horizontal flip.'})
    return a.astype(float),b.astype(float)


def infer(x,fit,q,y,prior):
    parts=kernels.kernel_parts(x,fit,q)
    estimates={}
    for t,head in enumerate(kernels.HEADS):
        _,shape,penalty=prior[head]
        K,Q=kernels.kernels(parts,kernels.HEADS[head])[shape]
        root=np.sqrt(y[:,t])
        mu=root.mean()
        def solve(k,c):
            alpha=cho_solve(cho_factor(k+penalty*np.eye(len(fit)),check_finite=False),root-mu,check_finite=False)
            return (mu+c@alpha).clip(0.)**2
        estimates[head,'reference']=solve(K,Q)
        for src,level in product(('recipe','mirror-average'),(.15,.35,.65)):
            kr,qr=kernels.kernels(parts,(src,))[shape]
            estimates[head,src,level]=solve((1.-level)*K+level*kr,(1.-level)*Q+level*qr)
    return estimates


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    plan=read_json(study.full.OUTPUT/'training-pool.json')
    cfg=read_json(study.coverage.OUTPUT/'selection.json')
    head_config=read_json(kernels.OUTPUT/'training-lock.json')['choices']
    train=sorted(plan['old_training']+plan['new_ids'])
    held=cfg['before']+cfg['new_dates']
    names=train+held
    paths={p.parent.name:p for p in study.real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if p.parent.name in set(names)}
    hashes={k:sha256(paths[k]) for k in names}
    bank={}
    for directory in (study.plate.OUTPUT,study.coverage.unseen.OUTPUT,study.coverage.OUTPUT,study.full.OUTPUT):
        receipt=read_json(directory/'feature-source.json')
        if any(hashes[k]!=v for k,v in receipt['hashes'].items()) or sha256(directory/'features.npz')!=receipt['sha256']:
            raise ValueError('Source photographs changed.')
        with np.load(directory/'features.npz') as z:
            bank.update({k:{f:z[f][i].astype(float) for f in ('global','quantity','geometry')} for i,k in enumerate(z['ids'].tolist())})
    x={f:np.stack([bank[k][f] for k in names]) for f in ('global','quantity','geometry')}
    recipe,flipped=image_features(names,paths,hashes)
    x.update({'recipe':recipe,'mirror-average':(recipe+flipped)/2.})
    records,_=study.real.food_records(set(train))
    actual=study.mass.targets(train,records)
    dates=np.array([study.real.frame_date(k) for k in train])
    eval_days=np.array([study.real.frame_date(k) for k in held])
    days=np.unique(dates)
    assert not set(days)&set(eval_days)
    runs={}
    for seed in (7,53):
        folds=[]
        oof={}
        for group in np.array_split(np.random.default_rng(seed).permutation(days),5):
            mask=np.isin(dates,group)
            f,q=np.flatnonzero(~mask),np.flatnonzero(mask)
            heads=infer(x,f,q,actual[f],head_config)
            for key,v in heads.items():
                oof.setdefault(key,np.full(len(train),np.nan))[q]=v
            folds.append(q)
        for key,v in oof.items():
            h=key[0]
            t=list(kernels.HEADS).index(h)
            loss=abs(v-actual[:,t])
            d=loss-abs(oof[h,'reference']-actual[:,t])
            runs.setdefault(key,[]).append({'mae':float(loss.mean()),'diff':float(d.mean()),
                'high':float(d[actual[:,2]>=np.quantile(actual[:,2],.75)].mean()),
                'folds':sum(float(d[q].mean())<0 for q in folds)})
    choices={}
    for head in kernels.HEADS:
        eligible=[k for k,r in runs.items() if k[0]==head and all(v['diff']<0 and v['high']<=0 and v['folds']>=4 for v in r)]
        choices[head]=min(eligible,key=lambda k:np.mean([r['mae'] for r in runs[k]]),default=(head,'reference'))
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'photos':sha256(OUTPUT/'food-features.npz'),
                'old_readout':sha256(kernels.OUTPUT/'training-lock.json'),'choices':choices,
                'folds':[{'key':k,'trials':v} for k,v in runs.items()]})
    heads=infer(x,np.arange(len(train)),np.arange(len(train),len(names)),actual,head_config)
    out={}
    for tag in ('reference','locked','no-flip'):
        selection={h:list(k) for h,k in choices.items()}
        if tag=='no-flip':
            for k in selection.values():
                if k[1]=='mirror-average':
                    k[1]='recipe'
        g,d,p=[heads[(h,'reference') if tag=='reference' else tuple(selection[h])] for h in kernels.HEADS]
        out[tag]=study.mass.edit(p,g,d,d,cfg['blend'])
    with (kernels.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as f:
        reference={r['dish']:float(r['selected']) for r in csv.DictReader(f)}
    np.testing.assert_allclose(out['reference'],[reference[k] for k in held],atol=1.e-8)
    dest=OUTPUT/'single-photo-kcal.csv'
    save_csv(dest,[{'dish':k,**{n:v[i] for n,v in out.items()}} for i,k in enumerate(held)])
    rec,invalid=study.real.food_records(set(held))
    keep=np.array([k in rec for k in held])
    y=study.mass.targets([k for k in held if k in rec],rec)[:,2]
    old=np.isin(held,cfg['before'])[keep]
    scores={}
    for name,g in [('original',old),('unseen',~old),('all',np.ones(len(y),bool))]:
        scores[name]={}
        for m,p in out.items():
            v=p[keep][g]
            delta=abs(v-y[g])-abs(out['reference'][keep][g]-y[g])
            scores[name][m]={**study.real.score(v,y[g]),'ci95_kcal':study.real.by_date_ci(delta,eval_days[keep][g])}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'predictions':sha256(dest),'scores':scores,'invalid':invalid})
    print(choices,scores['all']['locked'],flush=True)


if __name__=='__main__':
    run()
