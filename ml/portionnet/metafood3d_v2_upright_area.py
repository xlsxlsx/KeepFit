"""Ablate photo roll and pose-dependent foreshortening separately on the same RGB."""

from argparse import ArgumentParser

import numpy as np

from . import metafood3d_v2_landmark_readout as parent
from . import metafood3d_v2_single_pose_probability as pose
from . import metafood3d_v2_upright_rgb as upright
from . import metafood3d_v2_virtual_scale_readout as visible
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import open_ledger,paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics,save_predictions


OUTPUT=upright.OUTPUT
METHODS=('four-turn-mean','image-upright','area-global','area-shape')
STEPS=(.125,.25,.5,1.)


def load(data):
    artifact=OUTPUT/'rotated-crops.npz'
    meta=read_json(OUTPUT/'features.json')
    if sha256(artifact)!=meta['sha256'] or meta['dataset']!=data.fingerprint:
        raise ValueError('Rotated photo features changed.')
    probabilities=pose.load(data)
    with np.load(artifact) as z:
        for key in ('ids','slots'):
            np.testing.assert_array_equal(z[key],probabilities[key])
        rotated=z['features'].astype(np.float32)
    with np.load(visible.visual.FOREGROUND) as z:
        if z['fingerprint'].item()!=data.fingerprint:
            raise ValueError('Photo segmentation changed.')
        outline=z['features'].astype(np.float64)
    rotations=read_json(pose.POSE)
    if rotations['dataset']!=data.fingerprint:
        raise ValueError('Pose calibration dataset mismatch.')
    roll=np.array(rotations['projected_source_Z_tilt_from_image_up_deg'])
    turns=np.rint(roll/90.).astype(int)%4
    sight=np.array(rotations['rotation_columns_right_up_near'])[:,:,2]
    return probabilities,rotated,outline,turns,sight


def area_curves(views,sight):
    x,y,z=sight.T
    basis=np.column_stack((x,y,z,x*x,y*y,z*z,x*y,x*z,y*z))
    basis-=basis.mean(0)
    centered=views-views.mean(1,keepdims=True)
    projection=basis@np.linalg.solve(basis.T@basis+.3*np.eye(basis.shape[-1]),basis.T)
    return centered@projection


def object_kernel(fitted,query):
    mean=fitted.mean(0)
    a,b=(visible.visual.unit(x-mean) for x in (fitted,query))
    def evaluate(v):
        cos=(v@a.T).clip(-1.,1.)
        return .5*cos+np.exp(3.*(cos-1.))
    return evaluate(a),evaluate(b)


def forecast(data,bank,fit,held,probability):
    prob,rot,outline,turns,sight=bank
    ids,slots=prob['ids'],prob['slots']
    if np.intersect1d(fit,held).size:
        raise ValueError('A held food entered training.')
    f,h=(np.flatnonzero(np.isin(ids,g)) for g in (fit,held))
    fitted_ids=np.unique(ids[f])
    np.testing.assert_array_equal(ids[f],np.repeat(fitted_ids,3))
    expected=np.log1p(data.targets[fitted_ids].astype(np.float64))
    per_turn=probability@np.eye(4)[turns]
    assert len(per_turn)==len(h)
    correct=rot[f,turns[slots[f]]]
    variants={'original':(rot[f,0],rot[h,0]),'four-turn-mean':(rot[f].mean(1),rot[h].mean(1)),
              'image-upright':(correct,np.einsum('nk,nkd->nd',per_turn,rot[h])),
              'wrong-turn':(correct,np.einsum('nk,nkd->nd',np.roll(per_turn,2,axis=1),rot[h])),
              'known-roll-diagnostic':(correct,rot[h,turns[slots[h]]])}
    shape=outline[ids,slots]
    mu,sigma=shape[f].mean(0),shape[f].std(0).clip(.025)
    def standardized(values):
        return ((values-mu)/sigma).clip(-5.,5.)
    a=standardized(shape[f]).reshape(len(fitted_ids),3,-1).mean(1)
    def physical(v):
        dot=v@a.T/a.shape[1]
        dist=(np.square(v).mean(1,keepdims=True)+np.square(a).mean(1)-2*dot).clip(0.)
        return .3*(np.exp(-.5*dist)+.25*dot)
    lk,rk=physical(a),physical(standardized(shape[h]))
    preds={}
    for name,(tr,te) in variants.items():
        train=tr.reshape(len(fitted_ids),3,-1).mean(1)
        gram,cross=object_kernel(train,te.astype(np.float32))
        result,_=visible.visual.readout(gram+lk,cross+rk,expected)
        preds[name]=np.expm1(result.clip(.01,9.3))
    train_feat=rot[f,0].reshape(len(fitted_ids),3,-1).mean(1)
    center=train_feat.mean(0)
    similarity=visible.visual.unit(rot[h,0]-center)@visible.visual.unit(train_feat-center).T
    choices=np.argsort(-similarity,axis=-1)[:,:12]
    s=np.take_along_axis(similarity,choices,axis=1)
    w=np.exp(16*(s-s[:,:1]))
    w/=w.sum(1,keepdims=True)
    curves=area_curves(outline[fitted_ids,:,0],sight)
    common=curves.mean(0)
    local=(curves[choices]*w[...,None]).sum(1)
    shift={'area-global':probability@common,'area-shape':(local*probability).sum(1),
           'wrong-view-area':(np.roll(local,5,axis=1)*probability).sum(1),
           'known-view-area-diagnostic':local[np.arange(len(h)),slots[h]]}
    for name,delta in shift.items():
        preds[name]=preds['original']*np.exp((-1.5*delta).clip(-.5,.5))[:,None]
    return h,preds,shift


def impacts(ref,outputs,truth,indices):
    out={}
    for name in METHODS:
        for step in STEPS:
            est=visible.visual.transfer(ref,outputs['original'],outputs[name],step)
            change=abs(est-truth)-abs(ref-truth)
            out[(name,step)]=[{'mean':float(change[:,t].mean()),'folds':[float(change[i,t].mean()) for i in indices],
                               'upper_quarter':float(change[truth[:,t]>=np.quantile(truth[:,t],.75),t].mean())}
                              for t in (0,1)]
    return out


def train(data,bank,reference,proof):
    k=len(reference)
    true=np.repeat(data.targets[data.train],3,axis=0)
    all_results=[]
    for seed in pose.SEEDS:
        oof={}
        folds=[]
        for fit,held in data.folds(seed):
            ix=np.flatnonzero(np.isin(bank[0]['ids'][:k],held))
            h,forecasts,_=forecast(data,bank,fit,held,bank[0][str(seed)][ix])
            np.testing.assert_array_equal(ix,h)
            folds.append(h)
            for name,v in forecasts.items():
                oof.setdefault(name,np.full_like(reference,np.nan))[h]=v
        if any(not np.isfinite(v).all() for v in oof.values()):
            raise ValueError('Invalid held training forecasts.')
        all_results.append(impacts(reference,oof,true,folds))
    choices={}
    trials=[]
    for t in (0,1):
        for name in METHODS:
            for step in STEPS:
                runs=[record[(name,step)][t] for record in all_results]
                good=all(r['mean']<0 and r['upper_quarter']<=0 and sum(v<0 for v in r['folds'])>=4 for r in runs)
                trials.append({'name':name,'strength':step,'endpoint':t,'qualified':good,'runs':runs,
                               'mean':float(np.mean([r['mean'] for r in runs]))})
    for group,names in [('rotation',METHODS[:2]),('area',METHODS[2:]),('joint',METHODS)]:
        for role in ('locked','best-nonzero'):
            rules=[]
            for t in (0,1):
                selected=[r for r in trials if r['name'] in names and r['endpoint']==t and (r['qualified'] or role=='best-nonzero')]
                rules.append(min(selected,key=lambda v:v['mean'],default=None))
            choices[group+'-'+role]=rules
    atomic_json(OUTPUT/'training-lock.json',{**proof,'choices':choices,'trials':trials,'seeds':list(pose.SEEDS),
                'protocol':'Select each endpoint on two specimen partitions, requiring four improved folds each, better overall and high-quantity MAE.',
                'development_labels_in_selection':0,'historical_test_evaluations':0})
    print('Selected physical corrections', {k:[None if x is None else (x['name'],x['strength']) for x in v] for k,v in choices.items()},flush=True)


def evaluate(data,bank,proof):
    file=OUTPUT/'training-lock.json'
    lock=read_json(file)
    if any(lock[k]!=v for k,v in proof.items()):
        raise ValueError('Locked training and evaluation differ.')
    h,outputs,delta=forecast(data,bank,data.train,data.val,bank[0]['dev'])
    path=parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(path)!=read_json(parent.caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('The incumbent ledger changed.')
    ref=open_ledger(path,data)
    flat=ref.reshape(-1,2)
    out={}
    for name,choices in lock['choices'].items():
        pred=flat.copy()
        for t,r in enumerate(choices):
            if r:
                pred[:,t]=visible.visual.transfer(flat,outputs['original'],outputs[r['name']],r['strength'])[:,t]
        pred=pred.reshape(ref.shape)
        ledger=OUTPUT/(name+'-predictions.csv')
        save_predictions(ledger,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(ledger,data))
        out[name]={'metrics':metrics(data,pred,data.val),'paired':paired(data,ref,pred),'ledger_sha256':sha256(ledger),
            'conditional_scores_pct':{tag:100*metrics(data,pred[:,slots],data.val)['selection_score']
                    for tag,slots in [('slot13',[13]),('either-side',[7,13]),('above',list(range(6,15)))]}}
    truth=data.targets[data.val,None]
    all_angles=bank[2][data.val,:,0]
    shift=(all_angles-all_angles.mean(1,keepdims=True)).ravel()
    shift_errors={'no-correction':abs(shift).mean().item(),**{k:float(abs(v-shift).mean()) for k,v in delta.items()}}
    known_gold=flat*np.exp((-1.5*shift).clip(-.5,.5))[:,None]
    standalone={k:metrics(data,v.reshape(ref.shape),data.val) for k,v in outputs.items()}
    correct=bank[3][bank[0]['slots'][h]]
    posterior=bank[0]['dev']@np.eye(4)[bank[3]]
    result={'lock_sha256':sha256(file),'reference_sha256':sha256(path),'outputs':out,'standalone':standalone,
            'log_area_shift_mae':shift_errors,'four_bins_accuracy':float(np.mean(correct==posterior.argmax(1))),
            'four_bins_constant_accuracy':float(np.bincount(correct).max()/len(correct)),
            'oracle_exact_area_shift_at_full_strength':metrics(data,known_gold.reshape(ref.shape),data.val),
            'historical_test_evaluations':0}
    atomic_json(OUTPUT/'results.json',result)
    print('One-photo physical corrections', {k:v['metrics']['selection_score'] for k,v in out.items()},shift_errors,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('train','evaluate'))
    stage=parser.parse_args().stage
    data=Development.load(PREPARED)
    bank=load(data)
    reference,receipts=parent.training_reference(data)
    proof={'dataset':data.fingerprint,'source_sha256':sha256(__file__),'upstream':receipts,
           'pose_calibration':sha256(pose.POSE),'camera_inference':sha256(pose.OUTPUT/'features.json'),
           'rotation_input':sha256(OUTPUT/'features.json')}
    if stage=='train':
        train(data,bank,reference.reshape(-1,2),proof)
    else:
        evaluate(data,bank,proof)
