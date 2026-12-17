"""Test visible instance counts as a single-photograph cue for same-recipe portion sizes."""

import csv
from pathlib import Path

import numpy as np

from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json, read_json, sha256


model = large.model
OUT = large.OUTPUT.parent/'portionnet-count-same-recipe-v1'
FEATURES = OUT.parent/'portionnet-visible-instance-inputs-v1'/'features.csv'
METHODS = ('typical-when-different','area','count','area-and-pieces','one-unit-per-count','shuffled-count',
           'inside-separate','silhouette')
SHUFFLES = {'area-and-pieces':'shuffled-count','count':'shuffled-count-only','one-unit-per-count':'shuffled-one-unit'}
PATHS = ('all-confident','different-counts')
STEPS = (.125,.375)


def load_rows(data,bank):
    fields = ['count','foreground_fraction','largest_fraction','child_count','silhouette_count']
    with FEATURES.open(encoding='utf-8-sig',newline='') as f:
        table = {r['rgb_member']:np.array([float(r[k]) for k in fields]) for r in csv.DictReader(f)}
    paths=[data.objects[i]['views'][int(s)] for i,s in zip(bank['ids'],bank['slots'])]
    assert len(paths)==len(set(paths))
    z=np.stack([table[k] for k in paths])
    assert np.isfinite(z).all() and np.all(z[:,0]>=0) and np.all(z[:,0]==np.floor(z[:,0]))
    assert np.all((z[:,1:3]>=0)&(z[:,1:3]<=1))
    area=np.log(z[:,1].clip(1.e-4))
    count=np.log(z[:,0].clip(1))
    share=np.log((z[:,2]/z[:,1].clip(1.e-4)).clip(.005,1.))
    return np.c_[area,count,share,np.log(z[:,3:].clip(1))],z,paths


def slope(features,log_y,codes):
    # Each measured training object contributes once to within-recipe differences.
    parts,answers=[],[]
    for group in np.unique(codes):
        use=codes==group
        if use.sum()<2:
            continue
        parts.append(features[use]-features[use].mean(0))
        answers.append(log_y[use]-log_y[use].mean(0))
    x,y=np.concatenate(parts),np.concatenate(answers)
    scale=x.std(0).clip(.12)
    x=x/scale
    coef=np.zeros((x.shape[1],2))
    for t in range(2):
        weight=np.ones(len(x))
        for _ in range(4):
            a=x.T*weight
            coef[:,t]=np.linalg.solve(a@x+.15*len(x)*np.eye(x.shape[1]),a@y[:,t])
            weight=np.minimum(1.,.45/abs(y[:,t]-x@coef[:,t]).clip(1.e-8))
    return coef/scale[:,None]


def updates(data,bank,sim,z,fit,held,base):
    cols=np.searchsorted(data.train,fit)
    ntrain=bank['ref'].shape[0]*bank['ref'].shape[1]
    train=z[:ntrain].reshape(len(data.train),-1,z.shape[-1])
    donor=np.median(train[cols],axis=1)
    codes=bank['fit_codes'][cols]
    answers=np.log(data.targets[fit].astype('f8').clip(1.e-6))
    _,_,winner,confidence,q=model.gallery.nearest(data,bank,sim,fit,held,'none')
    query=z[q]
    # Negative control keeps area, responses and category assignments fixed, exchanging only the counts
    # between training foods with similar projected area. Test inference still reads one photograph.
    shuffled=donor.copy()
    for nearby in np.array_split(np.argsort(donor[:,0],kind='stable'),12):
        order=np.random.default_rng(235+int(nearby.min())).permutation(nearby)
        shuffled[nearby,1]=donor[order,1]
    variants={'area':([0],donor),'count':([1],donor),'area-and-pieces':([0,1,2],donor),
              'shuffled-count':([0,1,2],shuffled),'shuffled-count-only':([1],shuffled),
              'inside-separate':([0,3],donor),'silhouette':([0,4],donor)}
    weights={k:slope(x[:,f],answers,codes) for k,(f,x) in variants.items()}
    moves={a:np.zeros_like(base) for a in set(METHODS)|set(SHUFFLES.values())}
    known=np.zeros(len(q),bool)
    different=np.zeros(len(q),bool)
    reference_count=np.zeros(len(q))
    for code in np.unique(winner):
        d=np.flatnonzero(codes==code)
        indices=np.flatnonzero((winner==code)&(confidence>=.7))
        if len(d)<2 or not len(indices):
            continue
        known[indices]=True
        center_count=np.median(donor[d,1])
        reference_count[indices]=np.exp(center_count)
        different[indices]=abs(query[indices,1]-center_count)>=np.log(1.5)
        log_base=np.log(base[indices].clip(1.e-6))
        typical=np.median(answers[d],axis=0)
        moves['typical-when-different'][indices]=typical-log_base
        for name,(f,x) in variants.items():
            # Transport every donor's amount from its visible size/count to the current photo.
            delta=(query[indices][:,f]@weights[name])[:,None,:]-(x[d][:,f]@weights[name])[None,:,:]
            proposal=np.median(answers[d][None,:,:]+np.clip(delta,-1.1,1.1),axis=1)
            moves[name][indices]=proposal-log_base
        fixed=query[indices,1,None,None]-donor[d,1][None,:,None]
        moves['one-unit-per-count'][indices]=np.median(answers[d][None,:,:]+fixed.clip(-1.1,1.1),axis=1)-log_base
        swapped=query[indices,1,None,None]-shuffled[d,1][None,:,None]
        moves['shuffled-one-unit'][indices]=np.median(answers[d][None,:,:]+swapped.clip(-1.1,1.1),axis=1)-log_base
    return {k:v.clip(-.65,.65) for k,v in moves.items()},known,different,q,reference_count


def apply_moves(moves,known,different,spec):
    method,path,step=spec
    mask=different if path=='different-counts' else known
    return np.where(mask[:,None],step*moves[method],0.)


def stable(stats):
    return stats['mean'] < 0 and stats['large'] <= 0 and stats['drop_best'] < 0 and stats['wins']>=4


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    sim=model.gallery.image_scores(data,bank)['three-views']
    appearance,proof=model.representations(data)
    _,codes,_=model.gallery.gallery.prior.prior.workbook(data,data.train)
    parent_rule=tuple(read_json(large.OUTPUT/'confirmation.json')['chosen_after_confirmation'])
    ref=bank['ref'].reshape(-1,2)
    ids=bank['ids'][:len(ref)]
    z,raw,paths=load_rows(data,bank)
    choices=[(m,p,s) for m in METHODS for p in PATHS for s in STEPS
             if m not in ('inside-separate','silhouette') or p=='all-confident']
    def cv(seed):
        parent=ref.copy()
        moves={k:np.zeros_like(ref) for k in choices}
        folds=[]
        for f,h in data.folds(seed):
            loc=np.flatnonzero(np.isin(ids,h))
            previous,r=large.merge.proposals(data,bank,sim,appearance,codes,f,h,ref[loc])
            np.testing.assert_array_equal(loc,r)
            adjustment=large.candidates(previous,ref[loc],bank['ref'][np.searchsorted(data.train,f)])
            parent[loc,0]*=np.exp(adjustment[parent_rule])
            change,known,diff,q,_=updates(data,bank,sim,z,f,h,parent[loc])
            np.testing.assert_array_equal(q,loc)
            for spec in choices:
                moves[spec][loc]=apply_moves(change,known,diff,spec)
            folds.append(loc)
        truth=data.targets[ids]
        stats={}
        for spec,v in moves.items():
            change=abs(parent*np.exp(v)-truth)-abs(parent-truth)
            for t in (0,1):
                d=change[:,t]
                obj=d.reshape(len(data.train),-1).mean(1)
                high=truth[:,t]>=np.quantile(truth[:,t],.75)
                stats[(*spec,t)]={'mean':float(d.mean()),'large':float(d[high].mean()),
                    'drop_best':float(np.sort(obj)[1:].mean()),'wins':int(sum(d[i].mean()<0 for i in folds))}
        print('Object-held training seed',seed,flush=True)
        return stats
    first=[cv(s) for s in (7,53)]
    def mean(k):
        return float(np.mean([r[k]['mean'] for r in first]))
    def choose(t,methods,require):
        opts=[k for k in first[0] if k[-1]==t and k[0] in methods]
        return min((k for k in opts if not require or all(stable(r[k]) for r in first)),key=mean,default=None)
    groups={'count-aware':('count','area-and-pieces','one-unit-per-count'),'area-only':('area',),
            'typical':('typical-when-different',),'inside':('inside-separate',),'outline':('silhouette',)}
    locked={g:[choose(t,opts,True) for t in (0,1)] for g,opts in groups.items()}
    forced={g:[choose(t,opts,False) for t in (0,1)] for g,opts in groups.items()}
    lock=OUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'features':sha256(FEATURES),'parent_rule':parent_rule,
        'source_appearance':proof,'oof_reference':bank['proof'],'uses_test_photos':0,'seeds':[7,53],
        'confirmation_seed':139,'locked':locked,'forced':forced,
        'trials':[{'spec':k,'scores':[r[k] for r in first]} for k in first[0]]})
    third=cv(139)
    verified={g:[k if k and stable(third[k]) else None for k in rules] for g,rules in locked.items()}
    proof_path=OUT/'confirmation.json'
    atomic_json(proof_path,{'lock':sha256(lock),'verified':verified,'scores':[{'spec':k,'score':v} for k,v in third.items()]})
    src=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(src)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    anchor=model.open_ledger(src,data)
    base=anchor.reshape(-1,2)
    moves,known,diff,q,refcount=updates(data,bank,sim,z,data.train,data.val,base)
    np.testing.assert_array_equal(bank['ids'][q],np.repeat(data.val,model.VIEWS))
    # A matched no-count and training-count permutation keep every chosen step and the same eligible photos.
    preferred=forced['count-aware']
    schemes={'confirmed':verified['count-aware'],'forced-count':preferred,'locked-area':verified['area-only'],
          'forced-area':forced['area-only'],'forced-typical':forced['typical'],
          'matched-typical':[('typical-when-different',*k[1:]) for k in preferred],
          'matched-area':[('area',*k[1:]) for k in preferred],
          'matched-shuffled':[(SHUFFLES[k[0]],*k[1:]) for k in preferred]}
    schemes.update({m:[choose(t,(m,),False) for t in (0,1)] for m in
                    ('count','one-unit-per-count','area-and-pieces','inside-separate','silhouette')})
    high=data.targets[data.val]>=np.quantile(data.targets[data.train],.75,axis=0)
    outcomes={}
    for name,specs in schemes.items():
        p=base.copy()
        for t,k in enumerate(specs):
            if k:
                p[:,t]*=np.exp(apply_moves(moves,known,diff,k[:3])[:,t])
        p=p.reshape(anchor.shape)
        delta=abs(p-data.targets[data.val,None])-abs(anchor-data.targets[data.val,None])
        dest=OUT/(name+'-predictions.csv')
        model.save_predictions(dest,data,p,data.val)
        np.testing.assert_array_equal(model.open_ledger(dest,data),p)
        outcomes[name]={'spec':specs,'metrics':model.metrics(data,p,data.val),'paired':model.paired(data,anchor,p),
            'change_large_ml_kcal':[float(delta[high[:,t],:,t].mean()) for t in (0,1)],
            'change_others_ml_kcal':[float(delta[~high[:,t],:,t].mean()) for t in (0,1)],
            'edits':(abs(p-anchor)>1.e-8).sum((0,1)).tolist(),'ledger':sha256(dest)}
    counts=raw[q,0].reshape(anchor.shape[:2])
    details={'covered_photos':int(known.sum()),'different_count_photos':int(diff.sum()),
             'train_count_histogram':{str(int(c)):int((raw[:len(ref),0]==c).sum()) for c in np.unique(raw[:len(ref),0])},
             'dev_count_histogram':{str(int(c)):int((counts==c).sum()) for c in np.unique(counts)},
             'same_count_all_20_views':int((np.ptp(counts,axis=1)==0).sum()),
             'individual_food_with_count_change':int((diff.reshape(anchor.shape[:2]).any(1)).sum())}
    atomic_json(OUT/'results.json',{'training_confirmation':sha256(proof_path),'parent_ledger':sha256(src),
          'parent':model.metrics(data,anchor,data.val),'outcomes':outcomes,'count_diagnostic':details,'historical_test_evaluations':0})
    print('Locked',verified,'results',{k:v['metrics']['selection_score'] for k,v in outcomes.items()},flush=True)


if __name__=='__main__':
    run()
