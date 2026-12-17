"""Test whether an accepted visible coin contour should change volume or just the reported ruler."""
import numpy as np

from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv
from . import ecustfd_coin_edge_refinement as edge


OUT=edge.OUT
OPTIONS=[(t,k) for t in (.5,.7,.8) for k in (.25,.5,1.)]
REF='edge-0.5-1.0'


def read(rows, choice):
    raw=np.array([float(r['raw_ml']) for r in rows])
    if choice is None:
        return raw
    t,k=choice
    alternate=np.array([float(r[REF+'_ml']) for r in rows])
    accepted=np.array([float(r['edge_confidence'])>=t for r in rows])
    return np.where(accepted,raw+k*(alternate-raw),raw)


def effects(rows,choice):
    ids=np.array([r['id'] for r in rows])
    val=np.array([float(r['true_ml']) for r in rows])
    orig=read(rows,None)
    pred=read(rows,choice)
    pct=100*abs(pred-val)/val
    gain=100*(abs(orig-val)-abs(pred-val))/val
    dishes=sorted(set(ids))
    means=np.array([gain[ids==d].mean() for d in dishes])
    draws=np.random.default_rng(5127).integers(len(dishes),size=(30000,len(dishes)))
    return dict(volume_mape=np.mean([pct[ids==d].mean() for d in dishes]).item(), gain_pp=means.mean().item(),
                gain_ci95_pp=np.quantile(means[draws].mean(1),[.025,.975]).tolist(),
                drop_largest_gain=np.sort(means)[:-1].mean().item(), affected_photos=int(np.sum(abs(pred-orig)>1.e-8)),
                gain_by_food=dict(zip(dishes,means.tolist(),strict=True)))


def run():
    record=read_json(OUT/'training-lock.json')
    train_file=OUT/'training-oof.csv'
    assert record['diameter_control']==REF and record['ledger']==sha256(train_file)
    plan=OUT/'readout-protocol.json'
    atomic_json(plan,{'source':sha256(__file__),'training':sha256(train_file),'options':OPTIONS,
                      'selection':'only use refined readout if actual contour passed gate; require mean benefit, 3/4 improved folds and benefit with best food removed, then minimize volume MAPE'})
    raw=edge.old.read_csv(train_file)
    cv=[]
    for opt in OPTIONS:
        val=effects(raw,opt)
        val['improved_folds']=sum(float(np.mean([val['gain_by_food'][d] for d in ds]))>0 for ds in record['folds'])
        cv.append((opt,val))
    good=[(q,v) for q,v in cv if v['gain_pp']>0 and v['drop_largest_gain']>0 and v['improved_folds']>=3]
    best=min(cv,key=lambda q:q[1]['volume_mape'])[0]
    selected=min(good,key=lambda q:q[1]['volume_mape'])[0] if good else None
    lock=OUT/'readout-lock.json'
    atomic_json(lock,{'protocol':sha256(plan),'selected':selected,'best_nonzero':best,'cv':cv})
    results={}
    for name in ('old-held','new-held'):
        path=OUT/(name+'.csv')
        assert sha256(path)==read_json(OUT/'results.json')['scores'][name]['ledger']
        rows=edge.old.read_csv(path)
        selected_pred,best_pred=read(rows,selected),read(rows,best)
        records=[]
        for r,v,b in zip(rows,selected_pred,best_pred,strict=True):
            out={key:r[key] for key in ('id','photo','true_ml','true_g','raw_ml','raw_g','raw_diameter','raw_true_diameter','edge_confidence')}
            out.update(selected_ml=v,selected_g=r['raw_g'],training_best_nonzero_ml=b,
                       independent_coin_diameter=r[REF+'_diameter'])
            records.append(out)
        dest=OUT/(name+'-readout.csv')
        save_csv(dest,records)
        results[name]={'ledger':sha256(dest),'selected':effects(rows,selected),'best_nonzero':effects(rows,best)}
    atomic_json(OUT/'readout-results.json',{'lock':sha256(lock),'scores':results})
    print('Confirmed:',selected,'training-best',best,[(k,v['selected']['volume_mape'],v['best_nonzero']['volume_mape']) for k,v in results.items()])


if __name__=='__main__':
    run()
