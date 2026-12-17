"""Learn portion differences between distinct foods sharing a recipe, discounting changes with camera angle."""

from itertools import product
import numpy as np
from scipy.linalg import solve

from . import metafood3d_v2_reciprocal_gallery as gallery
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = gallery.OUTPUT.parent/'portionnet-within-recipe-appearance-v1'


def representations(data):
    visual = gallery.gallery.prior.prior.ruler.physical.visible.visual
    dino, outline, proof = visual.rgb_inputs(data)
    recipe = gallery.gallery.prior.prior.recipe
    food, receipt = recipe.verify_features(data, recipe.IR_FEATURES, 768, ['recipe_crop'])
    rng = np.random.default_rng(672)
    features = [outline[..., :16]]
    for block in (dino[0], food[0]):
        projection = rng.normal(size=(block.shape[-1],96)).astype(np.float32)
        features.append(visual.unit(block) @ projection)
    return np.concatenate(features,axis=-1).astype(float), [proof, receipt['sha256']]


def fit_differences(x, codes, y, shuffle, camera_penalty):
    average = x.mean(1)
    center = average.mean(0)
    scale = x.std(axis=(0,1)).clip(.02)
    features = (average-center)/scale
    # Each food contributes once to the amount fit, regardless of its number of photographs.
    change = features.copy()
    target = y.copy()
    rng = np.random.default_rng(734)
    for code in np.unique(codes):
        mask = codes==code
        change[mask] -= features[mask].mean(0)
        target[mask] -= y[mask].mean(0)
        if shuffle:
            target[mask] = rng.permutation(target[mask])
    angles = ((x-average[:,None])/scale).reshape(-1,x.shape[-1])
    within = change.T @ change
    scatter = angles.T @ angles / x.shape[1]
    ridge = .3 * np.trace(within) / len(within)
    coef = solve(within + camera_penalty*scatter + ridge*np.eye(len(within)),change.T @ target,assume_a='pos')
    return coef/scale[:,None]


def compare(data, bank, sim, visuals, fit, held, base, shuffled=False):
    neighbors, weights, _, confidence, rows = gallery.nearest(data,bank,sim,fit,held,'none')
    use = np.searchsorted(data.train,fit)
    train_amounts = np.log(data.targets[data.train].astype(float))
    residual = train_amounts - np.log(bank['ref']).mean(1)
    query = visuals[bank['ids'][rows],bank['slots'][rows]]
    donor = visuals[data.train].mean(1)
    center = np.einsum('ij,ijk->ik',weights,donor[neighbors])
    y = np.column_stack((train_amounts[use],residual[use]))
    pooled_y = np.einsum('ij,ijk->ik',weights,train_amounts[neighbors])
    pooled_residual = np.einsum('ij,ijk->ik',weights,residual[neighbors])
    proposals, raw = {}, {}
    for penalty in (0.,1.,4.):
        coef = fit_differences(visuals[fit],bank['fit_codes'][use],y,shuffled,penalty)
        difference = (query-center) @ coef
        raw[penalty] = (query @ coef[:,:2],donor @ coef[:,:2])
        for rule,delta in [('amount',pooled_y+difference[:,:2]-np.log(base)),
                           ('residual',pooled_residual+difference[:,2:]),('difference-only',difference[:,2:])]:
            for gate,mask in [('all',np.ones(len(query),bool)),('agreement',confidence>=.65)]:
                proposals[penalty,rule,gate] = np.where(mask[:,None],delta.clip(-.55,.55),0.)
    return proposals, raw, rows


def run():
    data = Development.load(PREPARED)
    bank = gallery.gallery.inputs(data)
    sim = gallery.image_scores(data,bank)['three-views']
    visuals,proof = representations(data)
    parent = bank['ref'].reshape(-1,2)
    ids = bank['ids'][:len(parent)]
    truth = data.targets[ids]
    trials = {}
    for seed in (7,53):
        folds, changes = [], {}
        for fit,held in data.folds(seed):
            loc = np.flatnonzero(np.isin(ids,held))
            proposals,_,rows = compare(data,bank,sim,visuals,fit,held,parent[loc])
            np.testing.assert_array_equal(loc,rows)
            folds.append(loc)
            for k,delta in proposals.items():
                changes.setdefault(k,np.full_like(parent,np.nan))[loc] = delta
        for k,delta in changes.items():
            for step,t in product((.125,.375),(0,1)):
                error = abs(parent[:,t]*np.exp(step*delta[:,t])-truth[:,t])-abs(parent[:,t]-truth[:,t])
                trials.setdefault((*k,step,t),[]).append({'mean':float(error.mean()),
                    'large':float(error[truth[:,t]>=np.quantile(truth[:,t],.75)].mean()),
                    'folds':int(sum(error[ix].mean()<0 for ix in folds)),
                    'drop_best':float(np.sort(error.reshape(-1,3).mean(1))[1:].mean())})
    choices = {}
    for tag in ('locked','force'):
        picks = []
        for t in (0,1):
            valid = [k for k,v in trials.items() if k[-1]==t and (tag=='force' or
                all(r['mean']<0 and r['large']<=0 and r['drop_best']<0 and r['folds']>=4 for r in v))]
            picks.append(min(valid,key=lambda k:np.mean([r['mean'] for r in trials[k]]),default=None))
        choices[tag] = picks
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'visual':proof,'dataset':data.fingerprint,'parent':bank['proof'],
                      'choices':choices,'trials':[{'option':k,'runs':v} for k,v in trials.items()]})
    source = gallery.gallery.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    assert sha256(source)==read_json(source.with_name('results.json'))['results']['locked']['ledger_sha256']
    anchor = open_ledger(source,data)
    base = anchor.reshape(-1,2)
    proposals, slopes, rows = compare(data,bank,sim,visuals,data.train,data.val,base)
    shuffled,_,_ = compare(data,bank,sim,visuals,data.train,data.val,base,True)
    outcomes = {}
    for tag,opts in {**choices,'wrong-within-recipe':choices['force']}.items():
        v = base.copy()
        for t,k in enumerate(opts):
            if k:
                movement = shuffled if tag=='wrong-within-recipe' else proposals
                v[:,t] *= np.exp(k[3]*movement[k[:3]][:,t])
        v = v.reshape(anchor.shape)
        path = OUTPUT/(tag+'-predictions.csv')
        save_predictions(path,data,v,data.val)
        np.testing.assert_array_equal(v,open_ledger(path,data))
        outcomes[tag] = {'score':metrics(data,v,data.val),'change':paired(data,anchor,v),'ledger':sha256(path)}
    # A separate diagnostic asks which of two measured portions sharing a recipe is bigger.
    _, train_codes, _ = gallery.gallery.prior.prior.workbook(data,data.train)
    _, val_codes, _ = gallery.gallery.prior.prior.workbook(data,data.val)
    matched = val_codes[:,None]==train_codes[None,:]
    val_y, train_y = data.targets[data.val],data.targets[data.train]
    ranks = []
    for t in (0,1):
        log_ratio = np.log(val_y[:,None,t]/train_y[None,:,t])
        mask = matched & (abs(log_ratio)>=np.log(1.25))
        a,b = np.nonzero(mask)
        sign = np.sign(log_ratio[a,b])[:,None]
        basic = np.log(base[:,t].reshape(-1,VIEWS)[a])-np.log(bank['ref'][:,:,t]).mean(1)[b,None]
        def accuracy(values):
            ok = sign*values>0
            return {'equal_pair_weight':float(ok.mean()),'equal_query_food_weight':float(np.mean([ok[a==i].mean() for i in np.unique(a)]))}
        row = {'endpoint':t,'pairs':len(a),'query_foods':len(set(a)),'reference':accuracy(basic)}
        for weight,(query,donors) in slopes.items():
            row[str(weight)] = accuracy(query[:,t].reshape(-1,VIEWS)[a]-donors[b,t,None])
        ranks.append(row)
    atomic_json(OUTPUT/'results.json',{'lock':sha256(lock),'reference':metrics(data,anchor,data.val),'outcomes':outcomes,
                                      'same_recipe_ranking':ranks,'historical_test_evaluations':0})
    print({k:v['score']['selection_score'] for k,v in outcomes.items()},ranks,flush=True)


if __name__=='__main__':
    run()
