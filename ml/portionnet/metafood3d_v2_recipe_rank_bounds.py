"""Use within-recipe ordering only to correct single-photo estimates outside plausible sizes."""

from itertools import product
import numpy as np

from . import metafood3d_v2_within_recipe_appearance as model
from .common import atomic_json,read_json,sha256


OUTPUT = model.OUTPUT.parent/'portionnet-recipe-rank-bounds-v1'


def bounds(data,bank,sim,x,fit,held,base):
    cols = np.searchsorted(data.train,fit)
    _,_,winner,confidence,rows = model.gallery.nearest(data,bank,sim,fit,held,'none')
    reference = x[fit].mean(1)
    y = np.log(data.targets[fit].astype(float))
    codes = bank['fit_codes'][cols]
    beta = model.fit_differences(x[fit],codes,y,False,1.)
    query = x[bank['ids'][rows],bank['slots'][rows]] @ beta
    donor = reference @ beta
    log_base = np.log(base)
    estimates = {}
    for margin in (.15,.35):
        deltas = {m:np.zeros_like(log_base) for m in ('order','range-only')}
        for code in np.unique(winner):
            ix = np.flatnonzero(winner==code)
            donors = np.flatnonzero(codes==code)
            if len(donors)<2:
                continue
            for t in (0,1):
                center = log_base[ix,t]
                diff = query[ix,t,None]-donor[donors,t][None,:]
                levels = y[donors,t]
                low = np.where(diff>margin,levels[None,:],-np.inf).max(1)
                high = np.where(diff< -margin,levels[None,:],np.inf).min(1)
                use = low<=high
                deltas['order'][ix,t] = np.where(use,center.clip(low,high)-center,0.)
                deltas['range-only'][ix,t] = center.clip(levels.min(),levels.max())-center
        for name,delta in deltas.items():
            for conf in (.50,.75):
                estimates[name,margin,conf] = np.where(confidence[:,None]>=conf,delta.clip(-.50,.50),0.)
    return rows,estimates


def run():
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    sim = model.gallery.image_scores(data,bank)['three-views']
    visuals,provenance = model.representations(data)
    ref = bank['ref'].reshape(-1,2)
    ids = bank['ids'][:len(ref)]
    y = data.targets[ids]
    trials = {}
    for seed in (7,53):
        moves,folds = {},[]
        for fit,held in data.folds(seed):
            idx = np.flatnonzero(np.isin(ids,held))
            rows,proposals = bounds(data,bank,sim,visuals,fit,held,ref[idx])
            np.testing.assert_array_equal(rows,idx)
            folds.append(rows)
            for k,v in proposals.items():
                moves.setdefault(k,np.full_like(ref,np.nan))[rows] = v
        for k,v in moves.items():
            for t,step in product((0,1),(.25,.75)):
                err = abs(ref[:,t]*np.exp(step*v[:,t])-y[:,t])-abs(ref[:,t]-y[:,t])
                trials.setdefault((*k,t,step),[]).append({'mae_change':float(err.mean()),
                    'large':float(err[y[:,t]>=np.quantile(y[:,t],.75)].mean()),
                    'drop_best':float(np.sort(err.reshape(-1,3).mean(1))[1:].mean()),
                    'wins':int(sum(err[idx].mean()<0 for idx in folds))})
    rules = {}
    for name in ('order','range-only'):
        for tag in ('locked','force'):
            specs = []
            for t in (0,1):
                candidates = [k for k,v in trials.items() if k[0]==name and k[-2]==t and
                    (tag=='force' or all(r['mae_change']<0 and r['large']<=0 and r['wins']>=4 and r['drop_best']<0 for r in v))]
                specs.append(min(candidates,key=lambda k:np.mean([r['mae_change'] for r in trials[k]]),default=None))
            rules[name+'-'+tag] = specs
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'encoder':provenance,'parent_code':sha256(model.__file__),
            'rules':rules,'trials':[{'choice':k,'runs':v} for k,v in trials.items()]})
    source = model.gallery.gallery.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    assert sha256(source)==read_json(source.with_name('results.json'))['results']['locked']['ledger_sha256']
    parent = model.open_ledger(source,data)
    ref = parent.reshape(-1,2)
    _,proposals = bounds(data,bank,sim,visuals,data.train,data.val,ref)
    outcomes = {}
    for name,specs in rules.items():
        p = ref.copy()
        for t,k in enumerate(specs):
            if k:
                p[:,t] *= np.exp(k[-1]*proposals[k[:3]][:,t])
        v = p.reshape(parent.shape)
        dest = OUTPUT/(name+'-predictions.csv')
        model.save_predictions(dest,data,v,data.val)
        np.testing.assert_array_equal(v,model.open_ledger(dest,data))
        outcomes[name] = {'metrics':model.metrics(data,v,data.val),'change':model.paired(data,parent,v),
                         'edited_photos':(abs(p-ref)>1.e-8).sum(0).tolist(),'prediction_sha256':sha256(dest)}
    # Retrospective slice uses the measured reference portions solely for evaluation.
    _,train_codes,_ = model.gallery.gallery.prior.prior.workbook(data,data.train)
    _,val_codes,_ = model.gallery.gallery.prior.prior.workbook(data,data.val)
    known, inside = [],[]
    for i,code in enumerate(val_codes):
        donors = data.targets[data.train[train_codes==code]]
        known.append(len(donors)>0)
        inside.append(len(donors)>=2 and ((donors.min(0)<=data.targets[data.val[i]])&
                                          (data.targets[data.val[i]]<=donors.max(0))).all())
    def score(mask):
        mask = np.asarray(mask)
        diff = abs(parent[mask]-data.targets[data.val[mask],None,:]).mean(axis=(0,1))
        denom = data.targets[data.train].astype(float).mean(0)
        return {'foods':int(mask.sum()),'volume_ml':float(diff[0]),'kcal':float(diff[1]),
                'score_pct':float(100*(diff/denom).mean())}
    slices = {k:score(m) for k,m in [('all',np.ones(len(known),bool)),('known_recipe',known),
             ('both_in_range',inside),('remaining',~np.asarray(inside))] if np.any(m)}
    np.testing.assert_allclose(slices['all']['score_pct'],100*model.metrics(data,parent,data.val)['selection_score'],rtol=1.e-6)
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'outcomes':outcomes,
                'true_recipe_and_true_range_diagnostic':slices,'historical_test_evaluations':0})
    print({k:v['metrics']['selection_score'] for k,v in outcomes.items()},slices,flush=True)


if __name__=='__main__':
    run()
