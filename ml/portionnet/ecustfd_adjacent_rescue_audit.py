"""Audit adjacent-food rescue against the original food workbook and baseline ledgers."""

from collections import Counter
import csv
from pathlib import Path

import numpy as np

from . import prepare_ecustfd_portions as release
from .common import atomic_json,read_json,sha256


OUT=Path('research/portionnet/ecustfd-adjacent-rescue-v1')
BASE=OUT.parent/'ecustfd-occlusion-completion-v1'


def ledger(path):
    with path.open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def audit_single(labels, book_hash):
    root=OUT/'single'
    declared=read_json(root/'results.json')
    pred=root/'predictions.csv'
    assert sha256(pred)==declared['ledger']
    assert declared['locked_rescue']==sha256(OUT/'training-lock.json')
    records=ledger(pred)
    held=set(declared['held_ids'])
    fit=set(declared['training_ids'])
    assert len(held)==40 and len(fit)==94 and held.isdisjoint(fit)
    assert fit==set(read_json(BASE/'training-lock.json')['eligible_train_ids'])
    assert all(len(labels[k])==1 for k in held|fit)
    assert Counter(labels[k][0]['food_class'] for k in held)==declared['held_classes']
    observed={}
    for arm in ('original','background40','food40'):
        rows=[r for r in records if r['condition']==arm]
        assert len(held)==len(rows) and set(r['id'] for r in rows)==held
        assert all(release.NAME.fullmatch(Path(r['photo']).stem)['specimen'].casefold()==r['id'] for r in rows)
        start=np.array([int(r['baseline_count']) for r in rows])
        flag=np.array([int(r['add']) for r in rows])
        end=np.array([int(r['after_count']) for r in rows])
        candidates=np.array([int(r['candidate_count']) for r in rows])
        np.testing.assert_array_equal(start+flag,end)
        assert np.all((flag==0)|(flag==1)) and np.all(flag<=candidates)
        result={'n':len(rows),'added':int(flag.sum()),'count_correct_old':int((start==1).sum()),
                'count_correct_new':int((end==1).sum()),'any_candidate':int((candidates>0).sum())}
        assert result==declared['scores'][arm]
        observed[arm]={**result,'wrongly_added':[r['id'] for r,f in zip(rows,flag) if f]}
    assert len(records)==120
    atomic_json(root/'verification.json',{'source':sha256(__file__),'workbook_blob':book_hash,
              'predictions':sha256(pred),'verified_rows':len(records),'held_objects':len(held),
              'fit_objects':len(fit),'conditions':observed})


def audit():
    proof=read_json(OUT/'results.json')
    assert proof['lock']==sha256(OUT/'training-lock.json')
    workbook=(release.AUDIT/'ecustfd-density.xls').read_bytes()
    book_hash=release.git_hash(workbook)
    assert release.author_release(release.AUDIT)[1]['density.xls']['sha']==book_hash
    labels=release.labels(workbook)
    if (OUT/'single/results.json').exists():
        audit_single(labels,book_hash)
    checked={}
    for phase,group_size,arms in [('first',28,5),('repeat',80,3)]:
        path=OUT/(phase+'-predictions.csv')
        record=proof['phases'][phase]
        assert sha256(path)==record['ledger']
        samples=ledger(path)
        baseline={(r['photo'],r['condition']):r for r in ledger(BASE/(phase+'-predictions.csv')) if r['repair']=='untreated'}
        assert set(baseline)=={(r['photo'],r['condition']) for r in samples}
        assert len(samples)==len(baseline)==group_size*arms
        conditions={}
        for cond,declared in record['scores'].items():
            subset=[r for r in samples if r['condition']==cond]
            assert len(subset)==len({r['photo'] for r in subset})==group_size
            dishes=np.array([r['id'] for r in subset]); dish_names=sorted(set(dishes))
            assert len(dish_names)==14
            additions=[]
            annotated=[]
            for r in subset:
                assert release.NAME.fullmatch(Path(r['photo']).stem)['specimen'].lower()==r['id']
                truth=labels[r['id']]
                true_names=Counter(v['food_class'] for v in truth)
                assert set(true_names)==set(r['expected'].split('|')) and len(truth)==2
                actual=np.sum([[v['volume_ml'],v['mass_g']] for v in truth],axis=0)
                np.testing.assert_allclose(actual,[float(r['actual_ml']),float(r['actual_g'])])
                src=baseline[r['photo'],cond]
                np.testing.assert_allclose([float(src['prediction_ml']),float(src['prediction_g'])],
                                         [float(r['baseline_ml']),float(r['baseline_g'])])
                assert r['baseline']==src['guessed']
                old=Counter(r['baseline'].split('|'))
                new=Counter(r['rescued'].split('|'))
                assert new==(old+Counter([r['extra']])) if r['extra'] else new==old
                if r['extra']:
                    assert int(r['scored_proposals'])>0
                    additions.append({'photo':r['photo'],'dish':r['id'],'view':r['view'],'added':r['extra'],
                          'candidate_source':r['source'],'initial_names':dict(old),'true_names':dict(true_names),
                          'matches_missing_label':r['extra'] in (true_names-old),'count_initially_short':sum(old.values())<sum(true_names.values()),
                          'new_full_names_exact':new==true_names,'signed_change_absolute_volume_error_ml':
                         abs(float(r['rescued_ml'])-actual[0])-abs(float(r['baseline_ml'])-actual[0])})
                else:
                    np.testing.assert_array_equal([float(r['rescued_'+u]) for u in ('ml','g')],
                                                    [float(r['baseline_'+u]) for u in ('ml','g')])
                annotated.append(true_names)
            summary={}
            by_dish={}
            for arm in ('baseline','rescued'):
                qty=np.array([[float(r[arm+'_ml']),float(r[arm+'_g'])] for r in subset])
                measured=np.array([[sum(v[k] for v in labels[r['id']]) for k in ('volume_ml','mass_g')] for r in subset])
                error=100*abs(qty-measured)/measured
                guess=[Counter(r[arm].split('|')) for r in subset]
                count_good=sum(sum(a.values())==sum(t.values()) for a,t in zip(guess,annotated))
                names_good=sum(a==t for a,t in zip(guess,annotated))
                by_dish[arm]=np.stack([error[dishes==name].mean(0) for name in dish_names])
                stats=declared[arm]
                np.testing.assert_allclose(by_dish[arm].mean(0),stats['per_dish_mape_ml_g'])
                np.testing.assert_array_equal((error<=20).sum(0),stats['within20'])
                assert stats['correct_count']==count_good and stats['both_names']==names_good
                summary[arm]={'correct_count':count_good,'correct_names':names_good,
                              'per_dish_mape_ml_g':by_dish[arm].mean(0).tolist(),
                              'per_photo_mape_ml_g':error.mean(0).tolist()}
            assert len(additions)==declared['additions']
            assert sum(a['count_initially_short'] for a in additions)==declared['added_to_missing']
            change=by_dish['rescued']-by_dish['baseline']
            resamples=np.random.default_rng(1784).integers(len(dish_names),size=(12000,len(dish_names)))
            ci=np.quantile(change[resamples].mean(1),[.025,.975],axis=0).T
            np.testing.assert_allclose(ci,declared['paired_mape_ci95'])
            conditions[cond]={'photos':len(subset),'dishes':dish_names,'scores':summary,'added_items':additions,
                              'added_true_missing_labels':sum(a['matches_missing_label'] for a in additions),
                              'extra_on_originally_full_count':sum(not a['count_initially_short'] for a in additions),
                              'paired_ci95_mape_ml_g':ci.tolist()}
        checked[phase]=conditions
    atomic_json(OUT/'verification.json',{'source':sha256(__file__),'workbook_blob':book_hash,
                'results':sha256(OUT/'results.json'),'verified_rows':sum(x['photos'] for phase in checked.values() for x in phase.values()),
                'phases':checked})
    for p,conditions in checked.items():
        for c,a in conditions.items():
            added=a['added_items']
            print(p,c,len(added),'names',dict(Counter(item['added'] for item in added)),a['added_true_missing_labels'],
                    a['extra_on_originally_full_count'],a['scores']['baseline']['per_dish_mape_ml_g'][0],a['scores']['rescued']['per_dish_mape_ml_g'][0])


if __name__=='__main__':
    audit()
