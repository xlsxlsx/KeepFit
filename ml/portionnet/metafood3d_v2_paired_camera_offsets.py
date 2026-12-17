"""Estimate four sum-to-zero camera offsets from within-specimen pairs, then route from one RGB."""

from itertools import combinations, product
from pathlib import Path

import numpy as np

from . import metafood3d_v2_angle_endpoints as angles
from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json, read_json, sha256


OUT = Path('research/portionnet/portionnet-paired-camera-offsets-v1')
model = large.model
SEEDS = (7, 37, 139)
RULES = list(product(('pooled', 'median-edge'), (.25, .5, 1.)))


def offsets(log_values, directions, mode):
    # Each difference comes from two photos of the same food. Remove that food's level exactly.
    pairs = list(combinations(range(4),2))
    groups = {pair:[] for pair in pairs}
    for logy, tags in zip(log_values, directions, strict=True):
        for i,j in combinations(range(len(tags)),2):
            l,r=int(tags[i]),int(tags[j])
            if l!=r:
                pair=tuple(sorted((l,r)))
                diff=float(logy[i]-logy[j])
                groups[pair].append(diff if l<r else -diff)
    assert all(groups.values())
    design=np.stack([np.eye(4)[a]-np.eye(4)[b] for a,b in pairs])
    if mode=='pooled':
        means=np.array([np.mean(groups[e]) for e in pairs])
    else:
        means=np.array([np.median(groups[e]) for e in pairs])
    weights=np.sqrt([len(groups[e]) for e in pairs])
    # Null space is the all-ones vector. The minimum-norm solution centers a full turn at zero.
    coefs=np.linalg.lstsq(design*weights[:,None],means*weights,rcond=None)[0]
    assert abs(coefs.sum())<1.e-9
    return coefs,{str(e):len(groups[e]) for e in pairs}


def shuffled(labels):
    rng=np.random.default_rng(51231)
    return np.stack([rng.permutation(row) for row in labels])


def trial(reference, truth, estimate, folds):
    diff=(abs(estimate-truth)-abs(reference-truth)).mean(1)
    upper=truth[:,0]>=np.quantile(truth[:,0],.75)
    return {'change_ml':float(diff.mean()),'high_change_ml':float(diff[upper].mean()),
            'without_best_ml':float(np.sort(diff)[1:].mean()),
            'fold_changes_ml':[float(diff[ids].mean()) for ids in folds],
            'wins':sum(bool(diff[ids].mean()<0) for ids in folds)}


def safe(s):
    return s['change_ml']<0 and s['high_change_ml']<=0 and s['without_best_ml']<0 and s['wins']>=4


def run():
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    n=len(data.train)
    ref=bank['ref'][:,:,0].astype(float)
    assert ref.shape==(n,3)
    angle_lock=read_json(angles.OUTPUT/'training-lock.json')
    train_cache=angles.OUTPUT/'training-oof.npz'
    assert sha256(train_cache)==angle_lock['training_oof_sha256']
    with np.load(train_cache) as z:
        np.testing.assert_array_equal(data.train,z['ids'])
        slots=z['slots']
        np.testing.assert_array_equal(slots,bank['slots'][:n*3].reshape(n,3))
        cached={seed:z[f'{seed}-prob'] for seed in SEEDS[:2]}
    centers=np.asarray(angle_lock['bank_centers'])
    idx=angles.bank_labels(centers)
    true_bands=idx[slots]
    wrong_bands=shuffled(true_bands)
    sim=model.gallery.image_scores(data,bank)['three-views']
    features,proof=model.representations(data)
    _,codes,_=model.gallery.gallery.prior.prior.workbook(data,data.train)
    codes=np.asarray(codes).astype(str)
    large_rule=tuple(read_json(large.OUTPUT/'confirmation.json')['chosen_after_confirmation'])
    rgb,outline,_=angles.specialist.kernels.rgb_inputs(data)
    geo,receipt=angles.specialist.kernels.checked_moge(angles.specialist.sources.DENSE,data,angles.specialist.sources.WEIGHT_SHA256)
    inputs=(rgb,outline,geo)
    OUT.mkdir(exist_ok=True,parents=True)
    atomic_json(OUT/'protocol.json',{'source':sha256(__file__),'angle_train':sha256(train_cache),'appearance':proof,
                'geometry':receipt['features_sha256'],'normalization':'four camera coefficients sum to zero, quarter-turn regions with frozen centers',
                'train_outputs':'three historical OOF raw volumes per training item; evaluate changes on top of the fold-specific large-volume parent',
                'inference':'one RGB via the existing four-way view recognizer; no correct test camera input',
                'controls':'permute the three camera labels independently within each training food; known-view diagnostic',
                'options':RULES,'choose_on':SEEDS[:2],'confirm_on':SEEDS[2],
                'retention':'mean and worst quartile improve, best removed still improves, >=4/5 better folds in all partitions; fallback zero',
                'test_count':0})
    def cv(seed):
        corrected=np.empty_like(ref)
        motion={mode:np.zeros_like(ref) for mode in ('pooled','median-edge')}
        all_probs=np.empty((*ref.shape,4))
        folds=[]
        for fit,held in data.folds(seed):
            held=np.sort(held)
            fi=np.searchsorted(data.train,fit)
            hi=np.searchsorted(data.train,held)
            folds.append(hi)
            if seed in cached:
                prob=cached[seed][hi]
            else:
                full=angles.pose(inputs,fit,held,centers)
                prob=full[np.arange(len(hi))[:,None],slots[hi]]
            all_probs[hi]=prob
            base=bank['ref'][hi].reshape(-1,2)
            moves,rows=large.merge.proposals(data,bank,sim,features,codes,fit,held,base)
            np.testing.assert_array_equal(bank['ids'][rows],np.repeat(held,3))
            p=large.candidates(moves,base,bank['ref'][fi])[large_rule]
            corrected[hi]=ref[hi]*np.exp(p.reshape(-1,3))
            for mode in motion:
                coeff,_=offsets(np.log(ref[fi]),true_bands[fi],mode)
                motion[mode][hi]=-prob@coeff
        truth=data.targets[data.train,0,None]
        acc=float((all_probs.argmax(2)==true_bands).mean())
        return {k:trial(corrected,truth,corrected*np.exp(k[1]*motion[k[0]]),folds) for k in RULES},acc
    first,second=[cv(s) for s in SEEDS[:2]]
    rank=lambda k:np.mean([first[0][k]['change_ml'],second[0][k]['change_ml']])
    approved=[k for k in RULES if safe(first[0][k]) and safe(second[0][k])]
    tentative=min(approved,key=rank,default=None)
    attempt=min(RULES,key=rank)
    atomic_json(OUT/'training-lock.json',{'protocol':sha256(OUT/'protocol.json'),'candidate':tentative,'best_nonzero':attempt,
                'results':[{'key':k,'partitions':[first[0][k],second[0][k]]} for k in RULES],
                'pose_accuracy':[first[1],second[1]]})
    confirm,acc=cv(SEEDS[2])
    kept=tentative if tentative and safe(confirm[tentative]) else None
    atomic_json(OUT/'confirmation.json',{'lock':sha256(OUT/'training-lock.json'),'chosen':kept,'pose_accuracy':acc,
                'candidates':[{'key':k,'results':confirm[k]} for k in RULES]})
    rp=angles.OUTPUT/'predictions.npz'
    assert sha256(rp)==read_json(angles.OUTPUT/'results.json')['predictions_sha256']
    with np.load(rp) as z:
        np.testing.assert_array_equal(z['ids'],data.val)
        prob=z['photo_route_prob']
    parent_path=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(parent_path)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    primary=model.open_ledger(parent_path,data)
    kcal_dir=OUT.parent/'portionnet-disjoint-density-guard-v1'
    kcal_path=kcal_dir/'trained-predictions.csv'
    assert sha256(kcal_path)==read_json(kcal_dir/'results.json')['development']['trained']['ledger']
    guard=model.open_ledger(kcal_path,data)
    np.testing.assert_array_equal(guard[:,:,0],primary[:,:,0])
    reports={}
    y=data.targets[data.val,None,:].astype(float)
    scale=data.targets[data.train].astype(float).mean(0)
    for name,key,labels,route in [('confirmed',kept,true_bands,prob),('best-nonzero',attempt,true_bands,prob),
                    ('wrong-directions',attempt,wrong_bands,prob),('known-direction-diagnostic',attempt,true_bands,np.eye(4)[idx])]:
        pred=guard.copy()
        coeff,edges=offsets(np.log(ref),labels,key[0] if key else 'pooled')
        if key:
            pred[:,:,0]*=np.exp(-key[1]*(route@coeff))
        path=OUT/(name+'-predictions.csv')
        model.save_predictions(path,data,pred,data.val)
        np.testing.assert_array_equal(pred,model.open_ledger(path,data))
        err=abs(pred-y).mean((0,1))
        delta=((abs(pred-y)-abs(guard-y))/scale).mean((1,2))*100
        draws=np.random.default_rng(51226).integers(len(delta),size=(30000,len(delta)))
        reports[name]={'mae_ml_kcal':err.tolist(),'score_pct':float((100*err/scale).mean()),
            'score_pct_original_energy':float((100*np.array([err[0],abs(primary[...,1]-y[...,1]).mean()])/scale).mean()),
            'delta_pp':float(delta.mean()),'delta_ci95_pp':np.quantile(delta[draws].mean(1),[.025,.975]).tolist(),
            'mean_intra_food_sd_ml':float(pred[:,:,0].std(1).mean()),'camera_log_bias':coeff.tolist(),'pairs':edges,
            'ledger':sha256(path)}
    atomic_json(OUT/'results.json',{'confirmation':sha256(OUT/'confirmation.json'),'parents':[sha256(parent_path),sha256(kcal_path)],
                'pose_dev_accuracy':float((prob.argmax(-1)==idx).mean()),'bank_centers':centers.tolist(),'scores':reports})
    print('Four camera offsets',kept,attempt,{k:round(v['score_pct'],5) for k,v in reports.items()},flush=True)


if __name__=='__main__':
    run()
