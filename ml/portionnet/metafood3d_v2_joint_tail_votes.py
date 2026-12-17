"""Vote on both physical estimates using forests with disjoint split-building and measuring foods."""

from itertools import product

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json, read_json, sha256


model = large.model
OUT = large.OUTPUT.parent / 'portionnet-joint-tail-votes-v1'
RULES = tuple(product(('joint', 'marginal'), (.55, .70), (.06, .15), ('both', 'energy', 'volume')))


def votes(features, y, fit, ids, slots, base):
    """Every tree takes independent, disjoint sets of specimens to split and populate leaves."""
    assert not np.intersect1d(fit, ids).size
    rng = np.random.default_rng(27716)
    query = features[ids, slots]
    high = np.zeros((len(query), 3))
    low = np.zeros_like(high)
    for _ in range(96):
        structure, donors = np.array_split(rng.permutation(fit), 2)
        fit_x = features[structure, rng.integers(features.shape[1], size=len(structure))]
        z = np.log(y[structure])
        z = (z-z.mean(0))/z.std(0)
        tree = DecisionTreeRegressor(min_samples_leaf=7, max_features=.40, random_state=int(rng.integers(2**31)))
        tree.fit(fit_x, z)
        d_leaf = tree.apply(features[donors, rng.integers(features.shape[1], size=len(donors))])
        q_leaf = tree.apply(query)
        for leaf in np.unique(q_leaf):
            mask = q_leaf == leaf
            reference = y[donors[d_leaf == leaf]]
            if not len(reference):
                reference = y[donors]
            above = reference[None] > base[mask,None]
            below = reference[None] < base[mask,None]
            for event, table in ((above,high), (below,low)):
                table[mask,:2] += event.mean(1)
                table[mask,2] += event.all(2).mean(1)
    return high/96, low/96


def corrected(base, probabilities, rule):
    if rule is None:
        return base.copy()
    kind, threshold, step, targets = rule
    high, low = probabilities
    part = slice(2,3) if kind == 'joint' else slice(0,2)
    sign = (high[:,part] > threshold).astype(int) - (low[:,part] > threshold).astype(int)
    use = np.array([targets != 'energy', targets != 'volume'])
    return base * np.exp(step * sign * use)


def summary(truth, base, adjusted, ids, folds, scale, high):
    errors = abs(adjusted-truth)
    delta = errors-abs(base-truth)
    composite = (100*delta/scale).mean(1)
    by_food = np.array([composite[ids==i].mean() for i in np.unique(ids)])
    same = ((truth[:,0]-base[:,0])*(truth[:,1]-base[:,1])>0)
    edited = np.any(base!=adjusted, axis=1)
    return {'mean_errors':errors.mean(0).tolist(), 'score':float((100*errors/scale).mean()),
            'delta_mae':delta.mean(0).tolist(), 'delta_score':float(composite.mean()),
            'high_delta':[float(delta[high[:,t],t].mean()) for t in (0,1)],
            'drop_best':float(np.sort(by_food)[1:].mean()),
            'fold_wins':sum(float(composite[ix].mean()) < 0 for ix in folds),
            'edited_photos':int(edited.sum()), 'edited_foods':int(np.unique(ids[edited]).size),
            'both_residuals_agree':int(same.sum()),'all_photos':len(ids),
            'signed_log_error_corr':float(np.corrcoef(np.log(truth/base).T)[0,1]),
            'both_errors_same_direction_on_edits':int(same[edited].sum()),
            'per_food_improved_tied_worse':[int((by_food<-1e-7).sum()),int((abs(by_food)<=1e-7).sum()),int((by_food>1e-7).sum())]}


def passes(stats):
    return (stats['delta_score']<0 and stats['drop_best']<0 and stats['fold_wins']>=4 and
            max(stats['delta_mae'])<=0 and max(stats['high_delta'])<=0 and stats['edited_foods']>=6)


def run():
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    features, proof = model.representations(data)
    sim = model.gallery.image_scores(data,bank)['three-views']
    _, codes, _ = model.gallery.gallery.prior.prior.workbook(data,data.train)
    types = np.asarray(codes).astype(str)
    choice = tuple(read_json(large.OUTPUT/'confirmation.json')['chosen_after_confirmation'])
    assert choice == ('exact','either',.5)
    train_truth = data.targets[data.train].astype(float)
    scales = train_truth.mean(0)
    OUT.mkdir(exist_ok=True,parents=True)
    protocol=OUT/'protocol.json'
    atomic_json(protocol,{'source':sha256(__file__), 'features':proof,'parent_rule':choice,'rules':RULES,
                          'seeds_for_choice':[7,53],'confirmation':139,'trees':96,'seed':27716,
                          'fit':'one view per training object per tree. Disjoint halves supply tree splits and empirical labels',
                          'selected_kind':'joint; a separately fitted marginal comparison uses the identical observations',
                          'gate':'Both endpoints and their high quartiles must not worsen, joint score improves in 4/5 folds, after removing best food and with >=6 changed foods on each partition'})
    base0=bank['ref'].reshape(-1,2).astype(float)
    ids=bank['ids'][:len(base0)]
    slots=bank['slots'][:len(base0)]
    np.testing.assert_array_equal(np.unique(ids),data.train)

    def validate(seed):
        base=base0.copy()
        probs=[np.full((len(ids),3),np.nan) for _ in range(2)]
        high=np.zeros_like(base,dtype=bool)
        folds=[]
        for fit,held in data.folds(seed):
            idx=np.flatnonzero(np.isin(ids,held))
            moves,ref=large.merge.proposals(data,bank,sim,features,types,fit,held,base0[idx])
            np.testing.assert_array_equal(idx,ref)
            correction=large.candidates(moves,base0[idx],bank['ref'][np.searchsorted(data.train,fit)])[choice]
            base[idx,0]*=np.exp(correction)
            high[idx]=data.targets[ids[idx]]>=np.quantile(data.targets[fit],.75,axis=0)
            hi,lo=votes(features,data.targets,fit,ids[idx],slots[idx],base[idx])
            probs[0][idx],probs[1][idx]=hi,lo
            folds.append(idx)
        assert all(np.isfinite(p).all() for p in probs)
        return {k:summary(data.targets[ids],base,corrected(base,probs,k),ids,folds,scales,high) for k in RULES}

    trials=[validate(s) for s in (7,53)]
    def pick(kind, guarded):
        rules=[k for k in RULES if k[0]==kind and all(r[k]['edited_foods']>=6 for r in trials)]
        if guarded:
            rules=[k for k in rules if all(passes(r[k]) for r in trials)]
        return min(rules,key=lambda k:np.mean([r[k]['delta_score'] for r in trials]),default=None)
    chosen=pick('joint',True)
    tried=pick('joint',False)
    marginal=pick('marginal',False)
    atomic_json(OUT/'training-lock.json',{'protocol':sha256(protocol),'chosen':chosen,'best_attempt':tried,'marginal':marginal,
             'trials':[{'rule':k,'runs':[r[k] for r in trials]} for k in RULES]})
    third=validate(139)
    kept=chosen if chosen and passes(third[chosen]) else None
    atomic_json(OUT/'confirmation.json',{'lock':sha256(OUT/'training-lock.json'),'retained':kept,
               'checked':[{'rule':k,'result':third[k]} for k in dict.fromkeys([chosen,tried,marginal]) if k]})
    ledger=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(ledger)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    anchor=model.open_ledger(ledger,data)
    base=anchor.reshape(-1,2)
    rows=np.flatnonzero(np.isin(bank['ids'],data.val))
    ids=bank['ids'][rows]
    slots=bank['slots'][rows]
    np.testing.assert_array_equal(ids,np.repeat(data.val,anchor.shape[1]))
    hi,lo=votes(features,data.targets,data.train,ids,slots,base)
    high=data.targets[ids]>=np.quantile(train_truth,.75,axis=0)
    out={}
    for tag,rule in [('parent',None),('selected',kept),('best-training-attempt',tried),('marginal-control',marginal)]:
        updated=corrected(base,(hi,lo),rule)
        stats=summary(data.targets[ids],base,updated,ids,[],scales,high)
        if tag!='parent':
            path=OUT/(tag+'-predictions.csv')
            model.save_predictions(path,data,updated.reshape(anchor.shape),data.val)
            np.testing.assert_array_equal(model.open_ledger(path,data),updated.reshape(anchor.shape))
            stats['ledger']=sha256(path)
        out[tag]=stats
    atomic_json(OUT/'results.json',{'parent':sha256(ledger),'confirmation':sha256(OUT/'confirmation.json'),
                'development':out,'historical_test_evaluations':0})
    print('rules',kept,tried,marginal,flush=True)
    print({k:(v['score'],v['edited_photos'],v['mean_errors']) for k,v in out.items()},flush=True)


if __name__ == '__main__':
    run()
