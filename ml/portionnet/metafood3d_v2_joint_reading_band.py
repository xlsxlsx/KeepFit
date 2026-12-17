"""Identify incompatible predicted volume and energy in narrowly supported photographic recipes."""

from itertools import product

import numpy as np
from scipy.stats import spearmanr

from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


model=large.model
OUT=large.OUTPUT.parent/'portionnet-joint-reading-band-v1'
AXES=('volume','energy','covariance','half')
RULES=list(product((.25,.50),(.70,.85),AXES,(.25,.75)))
AXIS=np.array([-1.,1.])


def variance(x):
    return np.cov(x.reshape(-1,2).T)+.01*np.eye(2)


def allocations(cov):
    beta=cov@AXIS/(AXIS@cov@AXIS)
    # A correction to the ratio is shared without moving either endpoint against that correction.
    energy=float(np.clip(beta[1],0,1))
    return {'volume':np.array([-1.,0.]),'energy':np.array([0.,1.]),
            'covariance':np.array([energy-1.,energy]),'half':np.array([-.5,.5])}


def bands(data,bank,similarity,fit,held,parent):
    _,_,winner,vote,rows=model.gallery.nearest(data,bank,similarity,fit,held,'none')
    pos=np.searchsorted(data.train,fit)
    codes=bank['fit_codes'][pos]
    log_y=np.log(data.targets[fit].astype(float))
    ratios=log_y@AXIS
    residual=np.log(bank['ref'][pos])-log_y[:,None,:]
    cov=variance(residual)
    qratio=np.log(parent)@AXIS
    table=np.zeros((len(parent),5))
    global_band=np.quantile(ratios,[.10,.90])
    generic=(np.clip(qratio,*global_band)-qratio).clip(-.8,.8)
    for code in np.unique(winner):
        i=np.flatnonzero(codes==code)
        if len(i)<3:
            continue
        j=np.flatnonzero(winner==code)
        low,high=ratios[i].min(),ratios[i].max()
        # Keep a tolerance even if all donor entries have identical tabulated density.
        margin=.10
        diff=(np.clip(qratio[j],low-margin,high+margin)-qratio[j]).clip(-.8,.8)
        # Pool covariance per training object; shrink sparse recipes towards the global residual covariance.
        local=(len(i)*variance(residual[i])+10*cov)/(len(i)+10)
        table[j]=np.column_stack((np.full(len(j),len(i)),np.full(len(j),high-low),diff,
                 np.full(len(j),allocations(local)['covariance'][1]),qratio[j]-np.median(ratios[i])))
    return table,vote,winner,rows,generic,allocations(cov)['covariance'][1]


def delta(table,vote,rule,control=None):
    width,certainty,axis,step=rule
    keep=(table[:,0]>=3)&(table[:,1]<=width)&(vote>=certainty)
    distance=table[:,2]
    share=table[:,3]
    if control:
        distance,share=control
    if axis!='covariance':
        share={'energy':1.,'volume':0.,'half':.5}[axis]
    energy=step*keep*distance*share
    volume=energy-step*keep*distance
    return np.column_stack((volume,energy))


def validation(data,bank,similarity,appearance,codes,rule,seed):
    ref=bank['ref'].reshape(-1,2)
    ids=bank['ids'][:len(ref)]
    scale=data.targets[data.train].mean(0,dtype='f8')
    y=data.targets[ids]
    top=y>=np.quantile(data.targets[data.train],.75,axis=0)
    scores={k:[] for k in RULES}
    flags=[]
    for fit,held in data.folds(seed):
        ix=np.flatnonzero(np.isin(ids,held))
        parent=ref[ix].copy()
        changes,loc=large.merge.proposals(data,bank,similarity,appearance,codes,fit,held,parent)
        np.testing.assert_array_equal(loc,ix)
        prev=large.candidates(changes,parent,bank['ref'][np.searchsorted(data.train,fit)])
        parent[:,0]*=np.exp(prev[rule])
        tab,vote,winner,rows,_,_=bands(data,bank,similarity,fit,held,parent)
        np.testing.assert_array_equal(rows,ix)
        for k in RULES:
            corrected=parent*np.exp(delta(tab,vote,k))
            scores[k].append((ix,abs(corrected-y[ix])-abs(parent-y[ix])))
        flags.append((ix,tab,vote,winner,parent))
    summarize={}
    for k,parts in scores.items():
        diff=np.zeros_like(ref)
        for ix,d in parts:
            diff[ix]=d
        per=(diff/scale).mean(1)
        summarize[k]={'pp':float(100*per.mean()),'wins':int(sum(per[ix].mean()<0 for ix,_ in parts)),
            'large':[float(diff[top[:,t],t].mean()) for t in (0,1)],
            'drop_best':float(np.sort(per.reshape(-1,3).mean(1))[1:].mean()),'edits':int(np.any(diff!=0,axis=1).sum())}
    return summarize,flags


def stable(s):
    return s['wins']>=4 and s['pp']<0 and s['drop_best']<0 and max(s['large'])<=0


def groups(parent,truth,code_correct,table,vote,rule,scale,ids):
    width,confidence=rule[:2]
    eligible=(table[:,0]>=3)&(table[:,1]<=width)&(vote>=confidence)
    flag=eligible & (abs(table[:,2])>1.e-9)
    log_delta=abs(np.log(parent/truth)@AXIS)
    photo_error=100*(abs(parent-truth)/scale).mean(1)
    cutoff=np.quantile(photo_error,.75)
    out={}
    for name,mask in [('flag',flag),('eligible_unflagged',eligible&~flag),('all_unflagged',~flag)]:
        if not mask.any():
            out[name]={'photos':0}
            continue
        out[name]={'photos':int(mask.sum()),'foods':int(len(set(ids[mask]))),'correct_recipe_pct':float(100*code_correct[mask].mean()),
                'mean_abs_log_density_error':float(log_delta[mask].mean()),'score_pct':float(photo_error[mask].mean()),
                'fraction_top_quarter_pct':float(100*(photo_error[mask]>=cutoff).mean()),
                'mae_ml_kcal':abs(parent[mask]-truth[mask]).mean(0).tolist()}
    return out,flag


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data=model.Development.load(model.PREPARED)
    bank=model.gallery.gallery.inputs(data)
    similarity=model.gallery.image_scores(data,bank)['three-views']
    appearance,_=model.representations(data)
    _,codes,_=model.gallery.gallery.prior.prior.workbook(data,data.train)
    parent_rule=tuple(read_json(large.OUTPUT/'confirmation.json')['chosen_after_confirmation'])
    scores,train_diag=[],[]
    scale=data.targets[data.train].mean(0,dtype='f8')
    diagnostic=(.50,.70,'covariance',.25)
    ids=bank['ids'][:bank['ref'].shape[0]*3]
    train_codes=bank['fit_codes'][np.searchsorted(data.train,ids)]
    for seed in (7,53,139):
        stat,info=validation(data,bank,similarity,appearance,codes,parent_rule,seed)
        scores.append(stat)
        ix=np.concatenate([r[0] for r in info])
        tab,vote,winner,parent=(np.concatenate([r[j] for r in info]) for j in range(1,5))
        train_diag.append(groups(parent,data.targets[ids[ix]],winner==train_codes[ix],tab,vote,diagnostic,scale,ids[ix])[0])
        print('Finished training folds',seed,flush=True)
    ordered=sorted(RULES,key=lambda k:sum(x[k]['pp'] for x in scores[:2]))
    candidate=next((k for k in ordered if all(stable(x[k]) for x in scores[:2])),None)
    confirmed=candidate if candidate and stable(scores[-1][candidate]) else None
    lock=OUT/'training-lock.json'
    atomic_json(lock,{'source':sha256(__file__),'rank_seeds':[7,53],'confirmation_seed':139,
              'parent_rule':parent_rule,'top':ordered[0],'two_seeds':candidate,'confirmed':confirmed,
              'unchanged_reading_warning':diagnostic,'training_groups':train_diag,
              'trials':[{'rule':k,'results':[s[k] for s in scores]} for k in ordered]})
    parent_file=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(parent_file)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    anchor=model.open_ledger(parent_file,data)
    parent=anchor.reshape(-1,2)
    tab,vote,win,rows,glob,gshare=bands(data,bank,similarity,data.train,data.val,parent)
    ids=bank['ids'][rows]
    truth=data.targets[ids]
    # Only this scoring block reads validation recipe answers.
    _,truth_code,_=model.gallery.gallery.prior.prior.workbook(data,data.val)
    code_map=dict(zip(bank['fit_codes'],map(str,codes)))
    equal=np.array([code_map[int(k)] for k in win])==np.repeat(np.array(truth_code).astype(str),20)
    group,flag=groups(parent,truth,equal,tab,vote,diagnostic,scale,ids)
    out={}
    criteria={'confirmed':confirmed,'train-top':ordered[0],**{a:(*diagnostic[:2],a,.25) for a in AXES},
              'without-recipe':diagnostic}
    high=truth>=np.quantile(data.targets[data.train],.75,axis=0)
    for name,k in criteria.items():
        adjust=delta(tab,vote,k,(glob,gshare) if name=='without-recipe' else None) if k else np.zeros_like(parent)
        v=(parent*np.exp(adjust)).reshape(anchor.shape)
        path=OUT/(name+'-predictions.csv')
        model.save_predictions(path,data,v,data.val)
        diff=abs(v.reshape(-1,2)-truth)-abs(parent-truth)
        out[name]={'rule':k,'metrics':model.metrics(data,v,data.val),'paired':model.paired(data,anchor,v),
                'large_diff':[float(diff[high[:,t],t].mean()) for t in (0,1)],'edits':int(np.any(adjust!=0,axis=1).sum()),
                'ledger':sha256(path)}
    file=OUT/'warnings.csv'
    save_csv(file,[{'id':data.objects[o]['object_id'],'photo':data.objects[o]['views'][s],'flag':bool(f),
         'volume_ml':p[0],'energy_kcal':p[1],'actual_ml':t[0],'actual_kcal':t[1],
         'recipe_correct':bool(e),'fit_donors':int(row[0]),'fit_log_range':row[1],'vote':c,
         'observed_log_gap':row[2],'covariance_energy_share':row[3]} for o,s,f,p,t,e,row,c in
         zip(ids,bank['slots'][rows],flag,parent,truth,equal,tab,vote)])
    atomic_json(OUT/'results.json',{'lock':sha256(lock),'warnings':sha256(file),'parent':sha256(parent_file),
              'groups':group,'outcomes':out,'historical_test_evaluations':0})
    print(group,{a:v['metrics']['selection_score'] for a,v in out.items()},flush=True)


if __name__=='__main__':
    run()
