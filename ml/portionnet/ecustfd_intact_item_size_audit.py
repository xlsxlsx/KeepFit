"""Recompute class-conditioned size predictions, source targets, and large-dish errors."""

import csv
from itertools import combinations

import numpy as np

from . import ecustfd_crop_score_audit as source
from .common import atomic_json, read_json, sha256

OUT = source.ROOT/'ecustfd-intact-item-size-v1'


def run():
    workbook=(source.release.AUDIT/'ecustfd-density.xls').read_bytes()
    book_id=source.release.git_hash(workbook)
    assert book_id==source.release.author_release(source.release.AUDIT)[1]['density.xls']['sha']
    labels=source.release.labels(workbook)
    previous=read_json(source.OUT/'results.json')['setups']
    new=read_json(OUT/'results.json')
    assert new['selection_lock']==sha256(OUT/'training-lock.json')
    selection=read_json(OUT/'training-lock.json')['choices']
    fit=read_json(source.ROOT/'ecustfd-two-food-sum-v1'/'results.json')['setups']
    outcome={}
    for setup,details in new['setups'].items():
        path=OUT/(setup+'-predictions.csv')
        assert sha256(path)==details['ledger']
        with path.open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f))
        prior_path=source.OUT/path.name
        assert sha256(prior_path)==previous[setup]['ledger']
        with prior_path.open(encoding='utf8',newline='') as f:
            baseline={r['photo']:r for r in csv.DictReader(f)}
        assert len(rows)==len(baseline)==len({r['photo'] for r in rows})==108
        thresholds={}
        for split,rule in zip(fit[setup]['protocols'],selection[setup],strict=True):
            assert split['scenes']==rule['scenes']
            train=[labels[obj][0] for obj in split['fit_ids']]
            paired=np.array([[a[k]+b[k] for k in ('volume_ml','mass_g')] for a,b in combinations(train,2)
                             if a['food_class']!=b['food_class']])
            cut=np.quantile(paired,.75,axis=0)
            for scene in split['scenes']:
                thresholds[scene]=cut
            for r in rows:
                if r['id'] not in split['scenes']:
                    continue
                original=baseline[r['photo']]
                truth=np.array([[v['volume_ml'],v['mass_g']] for v in labels[r['id']]]).sum(0)
                np.testing.assert_allclose(truth,[float(r['actual_ml']),float(r['actual_g'])])
                for t,u in enumerate(('ml','g')):
                    start=float(original['selected_'+u])
                    np.testing.assert_allclose(start,float(r['baseline_'+u]))
                    arm,weight=rule['size_rule_ml_g'][t]
                    expected=start+weight*(float(r[arm+'_'+u])-start)
                    np.testing.assert_allclose(expected,float(r['selected_'+u]))
                assert original['selected_labels']==r['selected_labels']==r['baseline_labels']
        verified=0
        y=np.array([[float(r[k]) for k in ('actual_ml','actual_g')] for r in rows])
        ids=np.array([r['id'] for r in rows])
        views=np.array([r['view'] for r in rows])
        known=np.array([r['both_known']=='True' for r in rows])
        cohorts=np.array([r['cohort'] for r in rows])
        estimates={a:np.array([[float(r[a+'_'+u]) for u in ('ml','g')] for r in rows]) for a in details['summary']}
        for arm,subsets in details['summary'].items():
            for cohort,groups in subsets.items():
                for group,reported in groups.items():
                    use=(cohorts==cohort) if cohort!='all' else np.ones(len(rows),bool)
                    if group=='both_known':
                        use &= known
                    elif group=='any_unseen':
                        use &= ~known
                    elif group in ('top','side'):
                        use &= views==group
                    p=estimates[arm]
                    e=abs(p-y)
                    selected_ids=sorted(set(ids[use]))
                    assert len(selected_ids)==reported['dishes']
                    mae=np.stack([e[use & (ids==k)].mean(0) for k in selected_ids])
                    mape=np.stack([(100*e/y)[use & (ids==k)].mean(0) for k in selected_ids])
                    np.testing.assert_allclose(mae.mean(0),reported['mae_ml_g_equal_dish'])
                    np.testing.assert_allclose(mape.mean(0),reported['mape_pct_equal_dish'])
                    np.testing.assert_array_equal((e[use]<=.2*y[use]).sum(0),reported['within_20_photos'])
                    verified+=1
        result={}
        large=y>=np.stack([thresholds[k] for k in ids])
        for cohort in ('first','repeat'):
            result[cohort]={}
            for t,u in enumerate(('ml','g')):
                for size,sel in [('large',large[:,t]),('others',~large[:,t])]:
                    use=(cohorts==cohort)&sel
                    objects=sorted(set(ids[use]))
                    if not objects:
                        continue
                    values={a:np.stack([abs(p[use & (ids==k),t]-y[use & (ids==k),t]).mean()
                                            for k in objects]) for a,p in estimates.items()}
                    d=values['selected']-values['baseline']
                    draws=np.random.default_rng(454).integers(len(d),size=(20000,len(d)))
                    result[cohort][u+'_'+size]={'dishes':objects,'photos':int(use.sum()),
                         'mae':{a:float(v.mean()) for a,v in values.items()},'paired_delta_ci':np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                         'better_or_tied_or_worse':[(d<-1.e-8).sum().item(),(abs(d)<=1.e-8).sum().item(),(d>1.e-8).sum().item()]}
        outcome[setup]={'verified_metric_groups':verified,'thresholds':{k:v.tolist() for k,v in thresholds.items()},'groups':result}
    atomic_json(OUT/'verification.json',{'source':sha256(__file__),'workbook_blob':book_id,'ledger_rows_per_setup':108,
        'large_dish_definition':'Upper quartile of totals of all distinct pairs of different-class original fit singletons, separate for mL and g.',
        'setups':outcome})
    print({k:v['groups']['repeat'] for k,v in outcome.items()})


if __name__=='__main__':
    run()
