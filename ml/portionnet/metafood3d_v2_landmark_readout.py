"""Test the scale between corresponding parts against the same donors' outline and shuffled parts."""

from argparse import ArgumentParser
from itertools import product

import numpy as np

from . import metafood3d_v2_landmark_pairs as matches
from . import metafood3d_v2_single_caption_addon as caption
from . import metafood3d_v2_single_consensus_gain as gain
from . import metafood3d_v2_single_joint_retest as ensemble
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, metrics, save_predictions


OUTPUT = matches.OUTPUT
MODES = ('borrow','outline','landmarks','scrambled','reliable-landmarks')
ROUTES = ('landmarks-over-outline','reliable-landmarks-over-outline','landmarks-direct')
SEEDS = (7,53)
STEPS = (.125,.25,.5,1.)
K = 5


def training_reference(data):
    base, sources, receipts = ensemble.training(data)
    gain_path = gain.OUTPUT/'training-lock.json'
    rule = read_json(gain_path)['decisions']['unit-cap']
    if rule[0]['config'] is not None:
        raise ValueError('The original volume rule changed.')
    volume = ensemble.candidate(base, sources, 0, np.ones(len(ensemble.SOURCES[0])))
    panel = (base[...,1], *gain.evidence(base,sources,1))
    input_file = caption.CAPTION/'training-oof.npz'
    if sha256(input_file) != read_json(caption.CAPTION/'training-lock.json')['training_oof_sha256']:
        raise ValueError('Caption training predictions changed.')
    with np.load(input_file) as z:
        np.testing.assert_array_equal(z['base'],base)
        cap = z['selected'][...,1]
    energy = np.empty_like(cap)
    cfg = read_json(caption.OUTPUT/'training-lock.json')['choices']['locked']
    for fit, held in data.folds(7):
        f,h = (np.searchsorted(data.train,p) for p in (fit,held))
        first = gain.estimate(tuple(v[f] for v in panel), tuple(v[h] for v in panel),
                              data.targets[fit,1], *rule[1]['config'])
        energy[h] = caption.adjustment(first,base[h,:,1],cap[h],cfg['mode'],cfg['strength'],np.quantile(base[f,:,1],.75))
    return np.stack((volume,energy),-1), {**receipts,'caption_oof':sha256(input_file),'gain_lock':sha256(gain_path),
                                         'caption_lock':sha256(caption.OUTPUT/'training-lock.json')}


def observations(bank, rows, fit, mode):
    candidates = bank['donor_rows'][rows]
    keep = np.isin(bank['ids'][candidates],fit)
    if (keep.sum(1)<K).any():
        raise ValueError('Candidate bank is too small for this food-disjoint fold.')
    selected = np.nonzero(keep & (keep.cumsum(1)<=K))[1].reshape(-1,K)
    index = (rows[:,None],selected)
    donors = bank['donor_rows'][index]
    match = bank['matches'][index]
    a, w = (bank[key][rows,None]-bank[key][donors] for key in ('log_sqrt_area','log_width'))
    sorted_score = bank['similarity'][index].astype(np.float64)
    weights = np.exp(12.*(sorted_score-sorted_score[:,:1]))
    weights /= weights.sum(1,keepdims=True)
    features = [a,w]
    # Scale changes measured after canonicalizing the crop are additional to the change in box width.
    if mode not in ('borrow','outline'):
        extra = match[...,1 if mode == 'scrambled' else 0]
        if mode == 'reliable-landmarks':
            extra = extra * ((match[...,3]>=12) & (match[...,2]<=.25))
        features.append(extra)
    return bank['ids'][donors],weights,np.stack(features,-1).clip(-1.2,1.2),match


def slopes(x,y,weights):
    x=x.reshape(-1,x.shape[-1])
    y=y.reshape(-1,y.shape[-1])
    weights=weights.ravel()
    coefficients=[]
    for target in y.T:
        robust=weights.copy()
        for _ in range(4):
            matrix=(x.T*robust)@x + .035*weights.sum()*np.eye(x.shape[-1])
            coefficient=np.linalg.solve(matrix,(x.T*robust)@target)
            robust=weights*np.minimum(1.,.45/np.maximum(abs(target-x@coefficient),1.e-8))
        coefficients.append(coefficient)
    return np.stack(coefficients,1)


def query(data, bank, fit, held):
    if not np.isin(fit,data.train).all() or np.intersect1d(fit,held).size:
        raise ValueError('Training and query specimens must be disjoint.')
    ids=bank['ids']
    f,h=(np.flatnonzero(np.isin(ids,g)) for g in (fit,held))
    truth=np.log(data.targets.astype(np.float64))
    predictions={}
    for mode in MODES:
        donors,w,x,_=observations(bank,f,fit,mode)
        delta=truth[ids[f],None]-truth[donors]
        coefficient=slopes(x,delta,w)
        donors,w,x,_=observations(bank,h,fit,mode)
        predicted=truth[donors]
        if mode != 'borrow':
            predicted=predicted+(x@coefficient).clip(-1.5,1.5)
        predictions[mode]=np.exp((w[...,None]*predicted).sum(1))
    return h,predictions


def corrected(ref, prediction, route, strength, randomized=False):
    mode='scrambled' if randomized else route.split('-over-outline')[0].removesuffix('-direct')
    anchor=ref if route.endswith('-direct') else prediction['outline']
    delta=np.log(prediction[mode]/anchor).clip(-.55,.55)
    return ref * np.exp(delta * strength)


def source(data):
    artifact=OUTPUT/'pairs.npz'
    info=read_json(OUTPUT/'features.json')
    if sha256(artifact)!=info['features_sha256'] or info['dataset']!=data.fingerprint:
        raise ValueError('Local features changed.')
    with np.load(artifact) as z:
        bank=dict(z)
    ids,slots,_=matches.signed_rows(data)
    np.testing.assert_array_equal(ids,bank['ids'])
    np.testing.assert_array_equal(slots,bank['slots'])
    return bank


def train(data,bank,reference,proof):
    ref=reference.reshape(-1,2)
    y=data.targets[bank['ids'][:len(ref)]].astype(np.float64)
    all_records={key:[] for key in product(ROUTES,STEPS,(0,1))}
    direct_results=[]
    for seed in SEEDS:
        folds=[]
        oof={k:np.full_like(ref,np.nan) for k in MODES}
        for fit,held in data.folds(seed):
            h,pred=query(data,bank,fit,held)
            folds.append(h)
            for mode in MODES:
                oof[mode][h]=pred[mode]
        if any(not np.isfinite(x).all() for x in oof.values()):
            raise ValueError('Missing grouped training predictions.')
        direct_results.append({k:abs(p-y).mean(0).tolist() for k,p in oof.items()})
        for (route,step,t),record in all_records.items():
            p=corrected(ref,oof,route,step)
            err=(abs(p-y)-abs(ref-y))[:,t]
            change=[float(err[h].mean()) for h in folds]
            large=float(err[y[:,t]>=np.quantile(y[:,t],.75)].mean())
            record.append({'mean':float(err.mean()),'folds':change,'large':large})
    trials=[]
    for (route,step,t),runs in all_records.items():
        passed=all(r['mean']<0 and r['large']<=0 and sum(x<0 for x in r['folds'])>=4 for r in runs)
        trials.append({'route':route,'step':step,'endpoint':t,'passed':passed,
                       'change':float(np.mean([r['mean'] for r in runs])),'seeds':runs})
    choices={'locked':[],'best-nonzero':[]}
    for t in (0,1):
        ordered=sorted((r for r in trials if r['endpoint']==t),key=lambda r:r['change'])
        choices['locked'].append(next((r for r in ordered if r['passed']),None))
        choices['best-nonzero'].append(ordered[0])
    lock={**proof,'direct_oof_ml_kcal':direct_results,'trials':trials,'choices':choices,'seeds':list(SEEDS),
          'rule':'Mean and upper-quarter absolute error must improve and at least four of five folds must improve in both partitions.',
          'development_labels_in_selection':0,'historical_test_evaluations':0}
    atomic_json(OUTPUT/'training-lock.json',lock)
    print('Selected landmark rules',choices,flush=True)


def evaluate(data,bank,proof):
    path=OUTPUT/'training-lock.json'
    lock=read_json(path)
    if any(lock[k]!=v for k,v in proof.items()):
        raise ValueError('Training lock does not match.')
    h,predictions=query(data,bank,data.train,data.val)
    baseline=caption.OUTPUT/'locked-predictions.csv'
    if sha256(baseline)!=read_json(caption.OUTPUT/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('The fixed comparison ledger changed.')
    ref=open_ledger(baseline,data)
    truth=data.targets[bank['ids'][h]]
    results={}
    for label in ('locked','best-nonzero','same-strength-scrambled'):
        adapted=ref.reshape(-1,2).copy()
        choices=lock['choices']['best-nonzero' if label!='locked' else label]
        for t,rule in enumerate(choices):
            if rule:
                adapted[:,t]=corrected(ref.reshape(-1,2),predictions,rule['route'],
                                       rule['step'],label=='same-strength-scrambled')[:,t]
        adapted=adapted.reshape(ref.shape)
        ledger=OUTPUT/(label+'-predictions.csv')
        save_predictions(ledger,data,adapted,data.val)
        np.testing.assert_array_equal(adapted,open_ledger(ledger,data))
        results[label]={'metrics':metrics(data,adapted,data.val),'paired':paired(data,ref,adapted),'sha256':sha256(ledger)}
    donors,w,x,match=observations(bank,h,data.train,'landmarks')
    similar=data.classes[donors]==data.classes[bank['ids'][h],None]
    desc={'mutual_landmarks_median':float(np.median(match[...,3])), 'same_category_selected_pairs':int(similar.sum()),
          'total_selected_pairs':int(similar.size),'reliable_fraction':float(((match[...,3]>=12)&(match[...,2]<=.25)).mean())}
    diagnostics={k:metrics(data,p.reshape(ref.shape),data.val) for k,p in predictions.items()}
    for k in ('landmarks','scrambled','reliable-landmarks'):
        diagnostics[k]['vs_outline']=paired(data,predictions['outline'].reshape(ref.shape),predictions[k].reshape(ref.shape))
    atomic_json(OUTPUT/'results.json',{'lock_sha256':sha256(path),'reference_sha256':sha256(baseline),'outputs':results,
                                      'standalone':diagnostics,'matches':desc,'reference':metrics(data,ref,data.val),
                                      'development_images':len(truth),'historical_test_evaluations':0})
    print('Landmark dev', {k:v['metrics']['selection_score'] for k,v in results.items()},diagnostics,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('train','evaluate'))
    stage=parser.parse_args().stage
    dataset=Development.load(PREPARED)
    features=source(dataset)
    parent,receipts=training_reference(dataset)
    signed={'dataset':dataset.fingerprint,'source_sha256':sha256(__file__),'upstream':receipts,
            'feature_receipt_sha256':sha256(OUTPUT/'features.json')}
    if stage=='train':
        train(dataset,features,parent,signed)
    else:
        evaluate(dataset,features,signed)
