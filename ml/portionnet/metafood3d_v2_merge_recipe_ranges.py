"""Test whether widening a photographic portion reference to related food codes helps bounds correction."""

import numpy as np

from . import metafood3d_v2_recipe_rank_bounds as ranking
from .common import atomic_json,read_json,sha256


model = ranking.model
OUTPUT = ranking.OUTPUT.parent/'portionnet-merge-recipe-ranges-v1'
SCOPES = ('exact','first-six','first-four','shuffled-four')


def family_keys(scopes,raw):
    codes = np.asarray(raw).astype(str)
    if scopes=='exact':
        return codes
    prefix = 6 if scopes=='first-six' else 4
    unique,inv = np.unique(codes,return_inverse=True)
    keys = np.array([u[:prefix] for u in unique])
    if scopes=='shuffled-four':
        keys = np.random.default_rng(1361).permutation(keys)
    return keys[inv]


def proposals(data,bank,sim,x,raw,fit,held,base):
    cols = np.searchsorted(data.train,fit)
    _,_,winner,confidence,rows = model.gallery.nearest(data,bank,sim,fit,held,'none')
    codes = bank['fit_codes'][cols]
    y = np.log(data.targets[fit].astype(float))
    coef = model.fit_differences(x[fit],codes,y,False,1.)
    query = x[bank['ids'][rows],bank['slots'][rows]] @ coef
    donor = x[fit].mean(1) @ coef
    parent = np.log(base)
    keys,first = np.unique(codes,return_index=True)
    vote = first[np.searchsorted(keys,winner)]
    moves = {}
    for scope in SCOPES:
        family = family_keys(scope,raw[cols])
        assigned = family[vote]
        update = np.zeros_like(base)
        for group in np.unique(assigned):
            q = np.flatnonzero((assigned==group)&(confidence>=.75))
            d = np.flatnonzero(family==group)
            if len(d)<2 or not len(q):
                continue
            for t in (0,1):
                diff = query[q,t,None]-donor[d,t][None,:]
                vals = y[d,t][None,:]
                low = np.where(diff>.15,vals,-np.inf).max(1)
                high = np.where(diff<-.15,vals,np.inf).min(1)
                old = parent[q,t]
                update[q,t] = np.where(low<=high,old.clip(low,high)-old,0.).clip(-.50,.50)
        moves[scope] = .25*update
    return moves,rows


def run():
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    sim = model.gallery.image_scores(data,bank)['three-views']
    x,proof = model.representations(data)
    _,raw,_ = model.gallery.gallery.prior.prior.workbook(data,data.train)
    raw = np.asarray(raw).astype(str)
    parent = bank['ref'].reshape(-1,2)
    ids = bank['ids'][:len(parent)]
    truth = data.targets[ids]
    trials = {k:[[],[]] for k in SCOPES}
    for seed in (7,53):
        oof = {k:np.empty_like(parent) for k in SCOPES}
        folds = []
        for fit,held in data.folds(seed):
            loc = np.flatnonzero(np.isin(ids,held))
            moves,rows = proposals(data,bank,sim,x,raw,fit,held,parent[loc])
            np.testing.assert_array_equal(loc,rows)
            folds.append(rows)
            for k,v in moves.items():
                oof[k][rows] = v
        for k,v in oof.items():
            err = abs(parent*np.exp(v)-truth)-abs(parent-truth)
            for t in (0,1):
                d = err[:,t]
                trials[k][t].append({'mean':float(d.mean()),'upper':float(d[truth[:,t]>=np.quantile(truth[:,t],.75)].mean()),
                                   'wins':int(sum(d[ix].mean()<0 for ix in folds)),'drop_best':float(np.sort(d.reshape(-1,3).mean(1))[1:].mean())})
    choice = []
    for t in (0,1):
        ok = [k for k in SCOPES[:-1] if all(v['mean']<0 and v['upper']<=0 and v['drop_best']<0 and v['wins']>=4 for v in trials[k][t])]
        choice.append(min(ok,key=lambda k:np.mean([v['mean'] for v in trials[k][t]]),default=None))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'input':proof,'reference_trial':sha256(ranking.OUTPUT/'training-lock.json'),
               'fixed_rule':{'similarity_vote':.75,'order_margin':.15,'adjustment':.25},'choices':choice,'trials':trials})
    src = model.gallery.gallery.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    assert sha256(src)==read_json(src.with_name('results.json'))['results']['locked']['ledger_sha256']
    anchor = model.open_ledger(src,data)
    base = anchor.reshape(-1,2)
    moves,_ = proposals(data,bank,sim,x,raw,data.train,data.val,base)
    outcomes = {}
    for k,spec in {**{k:[k,k] for k in SCOPES},'locked':choice}.items():
        p = base.copy()
        for t,name in enumerate(spec):
            if name:
                p[:,t] *= np.exp(moves[name][:,t])
        v = p.reshape(anchor.shape)
        file = OUTPUT/(k+'-predictions.csv')
        model.save_predictions(file,data,v,data.val)
        np.testing.assert_array_equal(v,model.open_ledger(file,data))
        outcomes[k] = {'metrics':model.metrics(data,v,data.val),'vs_reference':model.paired(data,anchor,v),
                       'edits':(abs(v-anchor)>1.e-8).sum((0,1)).tolist(),'sha256':sha256(file)}
    np.testing.assert_allclose(outcomes['exact']['metrics']['selection_score'],
                read_json(ranking.OUTPUT/'results.json')['outcomes']['order-force']['metrics']['selection_score'])
    _,val_codes,_ = model.gallery.gallery.prior.prior.workbook(data,data.val)
    val_codes = np.asarray(val_codes).astype(str)
    grouping = {}
    denom = data.targets[data.train].astype(float).mean(0)
    err = (abs(anchor-data.targets[data.val,None,:])/denom).mean((1,2))*100
    exact = None
    for level in ('exact','first-six','first-four'):
        families = family_keys(level,np.r_[raw,val_codes])
        train_keys,held_keys = np.split(families,[len(raw)])
        mask = []
        for i,key in enumerate(held_keys):
            donors = data.targets[data.train[train_keys==key]]
            mask.append(len(donors)>=2 and ((data.targets[data.val[i]]>=donors.min(0))&(data.targets[data.val[i]]<=donors.max(0))).all())
        m = np.asarray(mask)
        if exact is None:
            exact = m
        added = m&~exact
        grouping[level] = {'covered':int(m.sum()),'covered_score':float(err[m].mean()),'added_vs_exact':int(added.sum()),
                            'added_score':float(err[added].mean()) if added.any() else None}
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'outcomes':outcomes,'measured_ranges':grouping,'historical_test_evaluations':0})
    print(choice,{k:v['metrics']['selection_score'] for k,v in outcomes.items()},grouping,flush=True)


if __name__=='__main__':
    run()
