"""Transfer an old-gallery estimate of how much few measured donors should correct a coin-based size prediction."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from . import ecustfd_external_coin_size as coin
from . import ecustfd_few_shot_measured_classes as few
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = Path('research/portionnet/ecustfd-few-shot-coin-pool-v1')
ALPHAS = np.linspace(0, 1, 5)
METHODS = ('parent','measured','relative','pooled','query_blend','unconditional')
UNITS = ('ml','g')


def correct(global_query, global_donors, amounts, alpha):
    offsets = np.median(np.log(amounts/global_donors), axis=0)
    return global_query * np.exp(alpha * offsets)


def blend(global_query, typical, alpha):
    return global_query * np.exp(alpha*np.log(typical/global_query))


def preparation():
    ruler = coin.ruler
    training, held, _, _ = ruler.data.load(fold_pool=True)
    folder = ruler.mixture.OUTPUT
    paths, x, boxes, sizes = coin.arrays(folder/'features')
    assert paths == [r['path'] for r in training+held]
    ids = set(read_json(folder/'results.json')['setups']['global-exclusion']['protocols'][0]['fit_ids'])
    assert len(ids)==94
    indices = [i for i,r in enumerate(training) if r['id'] in ids]
    bank = ruler.vision.landmarks(x[indices], boxes[indices])
    return [training[i] for i in indices], bank, sizes[indices]


def select(rows,bank,sizes):
    labels = np.array([r['label'] for r in rows])
    ids = np.array([r['id'] for r in rows])
    y = np.array([[r['volume_ml'],r['mass_g']] for r in rows])
    held_ids = sorted(set(ids))
    all_errors = {k:{} for k in (1,2)}
    for name in sorted(set(labels)):
        fit = np.flatnonzero(labels!=name)
        if len(set(ids[labels==name])) < 2:
            continue
        detected = coin.ruler.vision.detect(bank, fit, np.arange(len(rows)))
        z = coin.shared.physical_measure(detected,sizes)
        global_est = np.exp(coin.ruler.data.dataset.regress(z,fit,np.arange(len(rows)),np.log(y[fit]),.6).clip(np.log(1),np.log(3000)))
        one_view = {}
        for j,key in enumerate(sorted(set(ids[labels==name]))):
            group = np.flatnonzero(ids==key)
            desired = ('top','side')[j%2]
            one_view[key] = next((i for i in group if rows[i]['angle']==desired),group[0])
        for key,i in one_view.items():
            donors = [v for k,v in one_view.items() if k!=key and (y[v]!=y[i]).all()]
            for budget in (1,2):
                errors=[]
                for group in combinations(donors,budget):
                    ix = list(group)
                    guess = np.stack([correct(global_est[i],global_est[ix],y[ix],ALPHAS[:,None]),
                                      blend(global_est[i],np.median(y[ix],axis=0),ALPHAS[:,None])])
                    errors.append(100*abs(guess/y[i]-1))
                if errors:
                    all_errors[budget][key]=np.mean(errors,axis=0)
    output, selected = {},{}
    for budget, items in all_errors.items():
        assert set(items)<=set(held_ids)
        matrix=np.stack(list(items.values()))
        mean=matrix.mean(0)
        alpha=ALPHAS[mean.argmin(1)]
        output[str(budget)]={'foods':len(items),'chosen_ml_g':alpha.tolist(),
                            'formula_order':['donor-normalized','query-blend'],
                            'mapes_for_each_alpha':mean.tolist(),'ids':list(items)}
        selected[budget]=alpha
    return output, selected


def summarize(subset):
    by_id=defaultdict(list)
    for r in subset:
        by_id[r['id']].append(r)
    ids=sorted(by_id)
    draws=np.random.default_rng(120523).integers(len(ids),size=(30000,len(ids)))
    errors={}
    out={'foods':len(ids),'combinations':len(subset),'methods':{}}
    for m in METHODS:
        errors[m]=np.stack([np.mean([[100*abs(v[m+'_'+u]/v['true_'+u]-1) for u in UNITS]
                                      for v in by_id[d]],axis=0) for d in ids])
        e=errors[m]
        out['methods'][m]={'mape_ml_g':e.mean(0).tolist(),'ci95':np.quantile(e[draws].mean(1),[.025,.975],axis=0).T.tolist()}
    for m in METHODS:
        delta=errors['measured']-errors[m]
        out['methods'][m]['gain_over_measured_ci95']=np.quantile(delta[draws].mean(1),[.025,.975],axis=0).T.tolist()
    out['per_specimen']={d:{m:errors[m][i].tolist() for m in METHODS} for i,d in enumerate(ids)}
    return out


def run():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    assert sha256(few.OUT/'predictions.csv')==read_json(few.OUT/'results.json')['ledger']
    assert sha256(coin.OUT/'predictions.csv')==read_json(coin.OUT/'results.json')['ledger']
    atomic_json(OUT/'protocol.json',{'source':sha256(__file__),'geometry_ledger':sha256(coin.OUT/'predictions.csv'),
        'recognition_ledger':sha256(few.OUT/'predictions.csv'),'alphas':ALPHAS.tolist(),
        'selection':'minimum specimen-average MAPE by unit and number of references, on the original 94 only; leave whole class out of detector and global regression; one alternating photo per item; exclude same class plus equal volume OR mass',
        'deployment':'start with the global automatic coin ruler; only on a newly predicted class apply a median donor log-ratio correction; otherwise keep former prediction',
        'follow_up':'compare against dropping noisy donor-image measurements entirely and blending just the query coin estimate and the recognized-class amount on EVERY query; train strength separately on old classes without new scores',
        'controls':'unconditional global coin estimate for every input; geometric correction with undamped donor ratios; measured and original names inherited from parent'})
    scores,alpha=select(*preparation())
    atomic_json(OUT/'training-lock.json',{'protocol':sha256(OUT/'protocol.json'),'budgets':scores})
    external=coin.read_csv(coin.OUT/'predictions.csv')
    held={r['id']:r for r in external}
    public=coin.read_csv(few.OUT/'predictions.csv')
    answer=[]
    for r in public:
        q=held[r['id']]
        def global_value(t):
            return np.array([float(t['all-type-ruler_'+u]) for u in UNITS])
        budget=int(r['budget'])
        ids=r['references'].split('|')
        assert q['id'] not in ids and len(ids)==2*budget and len(set(ids))==len(ids)
        for d in ids:
            if held[d]['true_name']==q['true_name']:
                assert all(float(held[d]['true_'+u])!=float(q['true_'+u]) for u in UNITS)
        keep=[held[d] for d in ids if held[d]['true_name']==r['after_label']]
        result={'id':q['id'],'after_label':r['after_label'],'label':q['true_name'],'budget':budget,'references':'|'.join(ids)}
        for u in UNITS:
            result['true_'+u]=float(q['true_'+u])
            result['parent_'+u]=float(r['parent_'+u])
            result['measured_'+u]=float(r['measured_'+u])
        common=global_value(q)
        if keep:
            assert len(keep)==budget
            donor_global=np.stack([global_value(d) for d in keep])
            donor_y=np.array([[float(d['true_'+u]) for u in UNITS] for d in keep])
            np.testing.assert_allclose(np.median(donor_y,axis=0),[result['measured_'+u] for u in UNITS])
            relative=correct(common,donor_global,donor_y,1.)
            pooled=correct(common,donor_global,donor_y,alpha[budget][0])
        else:
            relative=pooled=np.array([result['measured_'+u] for u in UNITS])
        typical=np.array([result['measured_'+u] for u in UNITS])
        query_blend=blend(common,typical,alpha[budget][1])
        for mode, value in [('relative',relative),('pooled',pooled),('query_blend',query_blend),('unconditional',common)]:
            for j,u in enumerate(UNITS):
                result[mode+'_'+u]=float(value[j])
        answer.append(result)
    two_ids={r['id'] for r in answer if r['budget']==2}
    groups={'one_all':[r for r in answer if r['budget']==1],
            'one_common':[r for r in answer if r['budget']==1 and r['id'] in two_ids],
            'two_common':[r for r in answer if r['budget']==2]}
    for name in ('plum','sachima'):
        for budget in (1,2):
            groups[f'{name}_{budget}']=[r for r in answer if r['budget']==budget and r['label']==name]
    result={k:summarize(v) for k,v in groups.items()}
    old=read_json(few.OUT/'results.json')['scores']
    for k,score in result.items():
        for m in ('parent','measured'):
            np.testing.assert_allclose(score['methods'][m]['mape_ml_g'],old[k][m]['mape_ml_g'])
    ledger=OUT/'predictions.csv'
    save_csv(ledger,answer)
    atomic_json(OUT/'results.json',{'training_lock':sha256(OUT/'training-lock.json'),'ledger':sha256(ledger),'scores':result})
    print('Frozen strengths:',alpha,flush=True)
    for k,s in result.items():
        print(k,s['foods'],{a:np.round(v['mape_ml_g'],2).tolist() for a,v in s['methods'].items()},flush=True)


if __name__=='__main__':
    run()
