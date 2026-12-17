"""Verify locked component predictions by image key and evaluate a combination with the prior energy-only rule."""

import csv
import numpy as np
from . import metafood3d_v2_large_recipe_volume as study
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


def load(path,expected):
    if sha256(path)!=expected:
        raise ValueError(f'Changed ledger: {path}')
    with path.open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    table={(r['object_id'],r['rgb_member']):r for r in rows}
    assert len(table)==len(rows)==1020
    return table


def run():
    out=study.OUTPUT
    root=out.parent
    parent_dir=root/'portionnet-single-caption-addon-v1'
    energy_dir=root/'portionnet-recipe-shell-slopes-v1'
    photo_dir=root/'portionnet-range-from-photo-v1'
    baseline=load(parent_dir/'locked-predictions.csv',read_json(parent_dir/'results.json')['results']['locked']['ledger_sha256'])
    new=load(out/'confirmed-predictions.csv',read_json(out/'results.json')['scores']['confirmed']['sha256'])
    prior=load(energy_dir/'locked-predictions.csv',read_json(energy_dir/'results.json')['results']['locked']['hash'])
    assert baseline.keys()==new.keys()==prior.keys()
    keys=sorted(new)
    def mat(table,names):
        return np.asarray([[float(table[k][name]) for name in names] for k in keys])
    targets=('true_volume_ml','true_energy_kcal')
    outputs=('volume_ml','energy_kcal')
    truth=mat(baseline,targets)
    base=mat(baseline,outputs)
    v=mat(new,outputs)
    e=mat(prior,outputs)
    np.testing.assert_array_equal(truth,mat(new,targets))
    np.testing.assert_array_equal(truth,mat(prior,targets))
    np.testing.assert_array_equal(base[:,0],e[:,0])
    np.testing.assert_array_equal(base[:,1],v[:,1])
    joined=np.column_stack((v[:,0],e[:,1]))
    groups,codes,counts=np.unique([k[0] for k in keys],return_counts=True,return_inverse=True)
    assert len(groups)==51 and (counts==20).all()
    data=study.model.Development.load(study.model.PREPARED)
    denom=data.targets[data.train].astype(float).mean(0)
    draw=np.random.default_rng(116).integers(len(groups),size=(15000,len(groups)))
    summary={}
    for name,p in [('reference',base),('prior-energy',e),('large-volume',v),('volume-plus-prior-energy',joined)]:
        ae=abs(p-truth)
        score=(ae/denom).mean(1)*100
        d=(ae-abs(base-truth))/denom
        per=np.bincount(codes,weights=d.mean(1)*100)/counts
        changed=np.any(abs(p-base)>1.e-8,axis=1)
        summary[name]={'volume_ml':float(ae[:,0].mean()),'energy_kcal':float(ae[:,1].mean()),'score_pct':float(score.mean()),
                 'score_change_ci95_pp':np.quantile(per[draw].mean(1),[.025,.975]).tolist(),
                 'better_tied_worse_foods':[int((per< -1.e-8).sum()),int((abs(per)<=1.e-8).sum()),int((per>1.e-8).sum())],
                 'changed_photos':int(changed.sum()),'changed_foods':int(len(set(codes[changed]))),
                 'drop_best_change_pp':float(np.sort(per)[1:].mean()),
                 'both_within_twenty_photos':int(((ae/truth<=.2).all(1)).sum())}
    dest=out/'combined-with-earlier-energy.csv'
    save_csv(dest,[{**baseline[k],'volume_ml':float(joined[i,0]),'energy_kcal':float(joined[i,1])} for i,k in enumerate(keys)])
    artifacts=read_json(photo_dir/'results.json')
    with (photo_dir/'photo-range-scores.csv').open(encoding='utf-8',newline='') as f:
        assert sha256(photo_dir/'photo-range-scores.csv')==artifacts['scores']
        gate={(r['food'],r['image']):r for r in csv.DictReader(f)}
    assert gate.keys()==new.keys()
    thresholds=read_json(photo_dir/'training-lock.json')['thresholds']
    channels={}
    relative=np.mean(abs(base/truth-1),axis=1)*100
    for r in thresholds:
        key=r['method']+'/'+str(round(100*r['requested_training_fraction']))
        m=np.array([float(gate[k][r['method']])>=r['threshold'] for k in keys])
        baseline_loss=(abs(base-truth)/denom).mean(1)*100
        small=np.argsort((base/denom).mean(1),kind='stable')[:m.sum()]
        assert int(m.sum())==artifacts['methods'][key]['accepted_photos']
        np.testing.assert_allclose(baseline_loss[m].mean(),artifacts['methods'][key]['retained_score_pct'])
        channels[key]={'coverage_pct':float(100*m.mean()),'selected_score_pct':float(baseline_loss[m].mean()),
                 'selected_volume_ml_energy_kcal':abs(base[m]-truth[m]).mean(0).tolist(),
                 'selected_volume_mape_energy_mape_pct':(100*abs(base[m]/truth[m]-1)).mean(0).tolist(),
                 'size_only_at_matched_count_pct':float(baseline_loss[small].mean()),
                 'size_only_at_matched_count_mean_relative_pct':float(relative[small].mean())}
    atomic_json(out/'verification.json',{'source':sha256(__file__),'combined_csv':sha256(dest),'summary':summary,
                 'range_selector_checks':channels,'objects':len(groups),'independent_photos':len(keys),
                 'notes':'Every view is inferred separately; uncertainty is clustered by object.'})
    print(summary,flush=True)


if __name__=='__main__':
    run()
