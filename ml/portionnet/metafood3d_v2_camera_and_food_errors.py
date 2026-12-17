"""Separate persistent errors on a food from changes caused by its viewing direction."""

from itertools import product

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json, read_json, sha256


model = large.model
OUTPUT = large.OUTPUT.parent/'portionnet-camera-and-food-errors-v1'
METHODS = ('camera', 'food', 'both', 'agree', 'joint-head', 'shuffled-camera')


def feature_blocks(data, appearance):
    visible = model.gallery.gallery.prior.prior.ruler.physical.visible
    depth, proof = visible.visual.checked_moge(visible.DENSE, data, visible.WEIGHT_SHA256)
    return appearance[..., 16:], np.concatenate((appearance[..., :16], depth), axis=-1), proof['features_sha256']


def regression(train, query, targets, kind):
    center = train.mean(0)
    scale = train.std(0).clip(.04)
    a = ((train-center)/scale).clip(-5., 5.)
    b = ((query-center)/scale).clip(-5., 5.)
    gram = a @ a.T / a.shape[1]
    cross = b @ a.T / a.shape[1]
    if kind == 'near':
        da, db = np.diag(gram), (b*b).mean(1)
        distance = np.maximum(0., da[:,None]+da[None,:]-2*gram)
        test_distance = np.maximum(0., db[:,None]+da[None,:]-2*cross)
        width = np.median(distance[np.triu_indices_from(distance, 1)]).clip(.02)
        gram = .3*gram + np.exp(-distance/width)
        cross = .3*cross + np.exp(-test_distance/width)
    gram.flat[::len(gram)+1] += 3.
    target_center = targets.mean(0)
    fit = cho_solve(cho_factor(gram,check_finite=False),targets-target_center,check_finite=False)
    return target_center + cross @ fit


def proposals(data, fit, sample_ids, sample_slots, reference, query_ids, query_slots, base, blocks):
    sel = np.flatnonzero(np.isin(sample_ids,fit))
    objects = sample_ids[sel]
    slots = sample_slots[sel]
    order = np.searchsorted(data.train, fit)
    train_log = np.log(reference[order])
    mean_log = train_log.mean(1)
    drift = mean_log[:,None]-train_log
    bias = np.log(data.targets[fit].astype(float))-mean_log
    repeats = train_log.shape[1]
    np.testing.assert_array_equal(objects,np.repeat(fit,repeats))
    scrambled = drift.copy()
    for row in range(len(fit)):
        scrambled[row] = np.roll(drift[row],1+row%(repeats-1),axis=0)
    cam_targets = np.c_[drift.reshape(-1,2),scrambled.reshape(-1,2)]
    joint_target = np.repeat(bias,repeats,axis=0)+drift.reshape(-1,2)
    photo, geometry = blocks
    amount = train_log.reshape(-1,2)
    query_amount = np.log(base)
    semantic = np.c_[photo[objects,slots],amount]
    test_semantic = np.c_[photo[query_ids,query_slots],query_amount]
    geom = np.c_[geometry[objects,slots],amount]
    test_geom = np.c_[geometry[query_ids,query_slots],query_amount]
    changes = {}
    for form in ('linear','near'):
        cam = regression(geom,test_geom,cam_targets,form)
        food = regression(semantic,test_semantic,np.repeat(bias,repeats,axis=0),form)
        both = cam[:,:2]+food
        joint = regression(np.c_[semantic,geom],np.c_[test_semantic,test_geom],joint_target,form)
        changes.update({(form,'camera'):cam[:,:2], (form,'food'):food, (form,'both'):both,
            (form,'agree'):np.where(cam[:,:2]*food>0,both,0.), (form,'joint-head'):joint,
            (form,'shuffled-camera'):cam[:,2:]})
    return changes


def run():
    data = model.Development.load(model.PREPARED)
    bank = model.gallery.gallery.inputs(data)
    sim = model.gallery.image_scores(data,bank)['three-views']
    appearance, record = model.representations(data)
    sem, geom, depth_source = feature_blocks(data,appearance)
    _, codes, _ = model.gallery.gallery.prior.prior.workbook(data,data.train)
    volume_rule = read_json(large.OUTPUT/'confirmation.json')['chosen_after_confirmation']
    sample = bank['ref'].reshape(-1,2)
    train_ids = bank['ids'][:len(sample)]
    train_slots = bank['slots'][:len(sample)]
    truth = data.targets[train_ids]
    def cross_validate(seed):
        holds, all_changes = [], {}
        ref = sample.copy()
        for fit,held in data.folds(seed):
            r = np.flatnonzero(np.isin(train_ids,held))
            bounds, check = large.merge.proposals(data,bank,sim,appearance,codes,fit,held,sample[r])
            np.testing.assert_array_equal(r,check)
            previous = large.candidates(bounds,sample[r],bank['ref'][np.searchsorted(data.train,fit)])
            ref[r,0] *= np.exp(previous[tuple(volume_rule)])
            changes = proposals(data,fit,train_ids,train_slots,bank['ref'],train_ids[r],train_slots[r],sample[r],(sem,geom))
            for k,v in changes.items():
                all_changes.setdefault(k,np.full_like(sample,np.nan))[r] = v.clip(-.40,.40)
            holds.append(r)
        scores = {}
        for k,motion in all_changes.items():
            for endpoint,step in product((0,1),(.125,.375,.75)):
                p = ref[:,endpoint]*np.exp(step*motion[:,endpoint])
                change = abs(p-truth[:,endpoint])-abs(ref[:,endpoint]-truth[:,endpoint])
                high = truth[:,endpoint]>=np.quantile(truth[:,endpoint],.75)
                scores[(*k,endpoint,step)] = {'mean':float(change.mean()),'high':float(change[high].mean()),
                    'drop_best':float(np.sort(change.reshape(-1,3).mean(1))[1:].mean()),
                    'wins':int(sum(change[ids].mean()<0 for ids in holds))}
        return scores
    screen = [cross_validate(s) for s in (7,53)]
    def passes(r):
        return r['mean']<0 and r['high']<=0 and r['drop_best']<0 and r['wins']>=4
    locked, forced = [], []
    for endpoint in (0,1):
        trials = [k for k in screen[0] if k[2]==endpoint and k[1]!='shuffled-camera']
        loss = lambda k: np.mean([r[k]['mean'] for r in screen])
        locked.append(min((k for k in trials if all(passes(r[k]) for r in screen)),key=loss,default=None))
        forced.append(min(trials,key=loss))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'depth':depth_source,'features':record,'reference':bank['proof'],
        'baseline_recipe_rule':volume_rule,'selection':locked,'best_nonzero':forced,'confirmation_seed':139,
        'options':[{'rule':k,'scores':[r[k] for r in screen]} for k in screen[0]]})
    third = cross_validate(139)
    confirmed = [k if k and passes(third[k]) else None for k in locked]
    checkpoint = OUTPUT/'confirmation.json'
    atomic_json(checkpoint,{'lock':sha256(lock),'confirmed':confirmed,
        'third':[{'rule':k,'score':third[k]} for k in set(filter(None,locked+forced))]})
    source = large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(source)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    parent = model.open_ledger(source,data)
    original = model.gallery.gallery.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    assert sha256(original)==read_json(original.with_name('results.json'))['results']['locked']['ledger_sha256']
    raw = model.open_ledger(original,data).reshape(-1,2)
    q = np.flatnonzero(np.isin(bank['ids'],data.val))
    changes = proposals(data,data.train,train_ids,train_slots,bank['ref'],bank['ids'][q],bank['slots'][q],raw,(sem,geom))
    outcomes = {}
    for name,spec in [('confirmed',confirmed),('two-seeds',locked),('training-best',forced),
                      ('camera-only',[('near','camera',t,.375) for t in (0,1)]),
                      ('wrong-camera',[('near','shuffled-camera',t,.375) for t in (0,1)])]:
        p = parent.reshape(-1,2).copy()
        for t,k in enumerate(spec):
            if k:
                p[:,t] *= np.exp(k[3]*changes[k[:2]][:,t].clip(-.40,.40))
        p = p.reshape(parent.shape)
        file = OUTPUT/(name+'-predictions.csv')
        model.save_predictions(file,data,p,data.val)
        np.testing.assert_array_equal(p,model.open_ledger(file,data))
        outcomes[name] = {'score':model.metrics(data,p,data.val),'paired':model.paired(data,parent,p),'hash':sha256(file),
                        'mean_within_object_std_ml_kcal':p.std(1).mean(0).tolist()}
    refs = data.targets[data.val].astype(float)
    denom = data.targets[data.train].astype(float).mean(0)
    typical = parent.mean(1)
    residual = typical-refs
    spread = np.square(parent-typical[:,None]).mean((0,1))
    persistent = np.square(residual).mean(0)
    np.testing.assert_allclose(spread+persistent,np.square(parent-refs[:,None]).mean((0,1)))
    oracle = {}
    for name,values in [('original',parent),('remove-angle',np.broadcast_to(typical[:,None],parent.shape)),
                       ('remove-object-bias',refs[:,None]+parent-typical[:,None])]:
        # Only the post-hoc decomposition uses other development views or true quantities.
        e=abs(values-refs[:,None]).mean((0,1))
        oracle[name]={'volume_ml':float(e[0]),'energy_kcal':float(e[1]),'score_pct':float(100*(e/denom).mean())}
    per_food = abs(residual)
    top = np.argsort(-(per_food/denom).mean(1))[:5]
    atomic_json(OUTPUT/'results.json',{'confirmation':sha256(checkpoint),'sources':{'volume_rule':sha256(source),'raw':sha256(original)},
        'baseline':model.metrics(data,parent,data.val),'outcomes':outcomes,'oracle_decomposition':oracle,
        'persistent_fraction_of_mean_squared_error':(persistent/(persistent+spread)).tolist(),
        'largest_persistent_errors':[{'name':data.objects[data.val[i]]['object_id'],'true':refs[i].tolist(),
                  'mean_prediction':typical[i].tolist(),'signed_errors':residual[i].tolist()} for i in top],
        'baseline_mean_within_object_std_ml_kcal':parent.std(1).mean(0).tolist(),'historical_test_evaluations':0})
    print('Confirmed',confirmed,'training-best',forced,{n:v['score']['selection_score'] for n,v in outcomes.items()},oracle,flush=True)


if __name__=='__main__':
    run()
