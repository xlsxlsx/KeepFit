"""Constrain only the estimated volume of large portions; check the chosen recipe bound on a third fold split."""

from itertools import product
import numpy as np
from . import metafood3d_v2_merge_recipe_ranges as merge
from .common import atomic_json,read_json,sha256


model=merge.model
OUTPUT=merge.OUTPUT.parent/'portionnet-large-recipe-volume-v1'


def candidates(moves,parent,training_parent):
    edits={}
    for quantile in (.5,.75):
        large=parent[:,0]>=np.quantile(training_parent[:,:,0],quantile)
        for level,direction in product(merge.SCOPES[:3],('increase','decrease','either')):
            move=moves[level][:,0]
            delta={'increase':move.clip(min=0),'decrease':move.clip(max=0),'either':move}[direction]
            edits[level,direction,quantile]=np.where(large,delta,0.)
    return edits


def run():
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    sim=model.gallery.image_scores(data,bank)['three-views']
    x,proof=model.representations(data)
    _,codes,_=model.gallery.gallery.prior.prior.workbook(data,data.train)
    raw=np.asarray(codes).astype(str)
    parent=bank['ref'].reshape(-1,2)
    ids=bank['ids'][:len(parent)]
    y=data.targets[ids,0]
    def validate(seed):
        moves_by_rule,folds={},[]
        for fit,held in data.folds(seed):
            ix=np.flatnonzero(np.isin(ids,held))
            moves,rows=merge.proposals(data,bank,sim,x,raw,fit,held,parent[ix])
            np.testing.assert_array_equal(ix,rows)
            proposals=candidates(moves,parent[ix],bank['ref'][np.searchsorted(data.train,fit)])
            for k,v in proposals.items():
                moves_by_rule.setdefault(k,np.full(len(parent),np.nan))[ix]=v
            folds.append(ix)
        stats={}
        for k,v in moves_by_rule.items():
            e=abs(parent[:,0]*np.exp(v)-y)-abs(parent[:,0]-y)
            big=y>=np.quantile(y,.75)
            stats[k]={'mean':float(e.mean()),'large':float(e[big].mean()),'drop_best':float(np.sort(e.reshape(-1,3).mean(1))[1:].mean()),
                      'wins':int(sum(e[ix].mean()<0 for ix in folds)),'edits':int((v!=0).sum())}
        return stats
    trials=[validate(s) for s in (7,53)]
    def stable(r):
        return r['mean']<0 and r['large']<=0 and r['drop_best']<0 and r['wins']>=4
    keys=list(trials[0])
    valid=[k for k in keys if all(stable(r[k]) for r in trials)]
    order=lambda k:np.mean([r[k]['mean'] for r in trials])
    selected=min(valid,key=order,default=None)
    best_effort=min(keys,key=order)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'input':proof,'underlying_rule':sha256(merge.__file__),
        'seeds_for_choice':[7,53],'held_back_seed':139,'chosen':selected,'nonzero':best_effort,
        'trials':[{'rule':k,'scores':[t[k] for t in trials]} for k in keys]})
    confirmation=validate(139)
    checked=selected if selected and stable(confirmation[selected]) else None
    confirmation_path=OUTPUT/'confirmation.json'
    atomic_json(confirmation_path,{'lock':sha256(lock),'chosen_after_confirmation':checked,'scores':[
        {'rule':k,'score':confirmation[k]} for k in set(filter(None,[selected,best_effort]))]})
    source=model.gallery.gallery.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    assert sha256(source)==read_json(source.with_name('results.json'))['results']['locked']['ledger_sha256']
    anchor=model.open_ledger(source,data)
    base=anchor.reshape(-1,2)
    moves,_=merge.proposals(data,bank,sim,x,raw,data.train,data.val,base)
    proposals=candidates(moves,base,bank['ref'])
    out={}
    large=data.targets[data.val,0]>=np.quantile(data.targets[data.train,0],.75)
    for name,choice in [('confirmed',checked),('selected-two-seeds',selected),('nonzero',best_effort)]:
        v=base.copy()
        if choice:
            v[:,0]*=np.exp(proposals[choice])
        v=v.reshape(anchor.shape)
        diff=abs(v-data.targets[data.val,None,:])-abs(anchor-data.targets[data.val,None,:])
        path=OUTPUT/(name+'-predictions.csv')
        model.save_predictions(path,data,v,data.val)
        np.testing.assert_array_equal(v,model.open_ledger(path,data))
        np.testing.assert_array_equal(v[:,:,1],anchor[:,:,1])
        out[name]={'metrics':model.metrics(data,v,data.val),'change':model.paired(data,anchor,v),
               'volume_change_ml_large':float(diff[large,:,0].mean()),'volume_change_ml_other':float(diff[~large,:,0].mean()),
               'changed_photos':int((abs(v[:,:,0]-anchor[:,:,0])>1.e-8).sum()),'sha256':sha256(path)}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'confirmation':sha256(confirmation_path),'scores':out,
                                      'large_foods':int(large.sum()),'historical_test_evaluations':0})
    print(selected,best_effort,checked,{k:v['metrics']['selection_score'] for k,v in out.items()},flush=True)


if __name__=='__main__':
    run()
