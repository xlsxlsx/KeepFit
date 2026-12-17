"""Rebuild the crop recognition study's labels, totals and image counts from the author workbook."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from . import prepare_ecustfd_portions as release
from .common import atomic_json, read_json, sha256

ROOT=Path('research/portionnet')
OUT=ROOT/'ecustfd-intact-crop-recognition-v1'


def run():
    book=(release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert release.git_hash(book)==release.author_release(release.AUDIT)[1]['density.xls']['sha']
    labels=release.labels(book)
    data=read_json(OUT/'results.json')['setups']
    split=read_json(ROOT/'ecustfd-two-food-sum-v1'/'results.json')['setups']
    verified={}
    for setup,rec in data.items():
        path=OUT/(setup+'-predictions.csv')
        assert sha256(path)==rec['ledger']
        with path.open(encoding='utf8',newline='') as f:
            rows=list(csv.DictReader(f))
        assert len({r['photo'] for r in rows})==108
        methods=list(rec['summary'])
        for protocol in split[setup]['protocols']:
            train=[labels[k][0] for k in protocol['fit_ids']]
            typical={c:np.median([[s['volume_ml'],s['mass_g']] for s in train if s['food_class']==c],axis=0)
                     for c in {s['food_class'] for s in train}}
            for r in rows:
                if r['id'] not in protocol['scenes']:
                    continue
                mixed=labels[r['id']]
                truth=np.array([[s['volume_ml'],s['mass_g']] for s in mixed]).sum(0)
                np.testing.assert_allclose(truth,[float(r['actual_ml']),float(r['actual_g'])])
                for arm in methods:
                    predicted=r[arm+'_labels'].split('|')
                    assert len(predicted)==len(r['baseline_labels'].split('|'))
                    total=sum(typical[c] for c in predicted)
                    np.testing.assert_allclose(total,[float(r[arm+'_ml']),float(r[arm+'_g'])],atol=1.e-8)
        checked=0
        for arm in methods:
            for cohort in ('first','repeat','all'):
                for group,reference in rec['summary'][arm][cohort].items():
                    sub=[r for r in rows if (cohort=='all' or r['cohort']==cohort) and (
                        group=='all' or r['view']==group or (group=='both_known' and r['both_known']=='True') or
                        (group in ('any_unseen','unseen_present','any_unknown') and r['both_known']=='False'))]
                    if not sub:
                        continue
                    assert len(sub)==reference['photos']
                    by=np.array([r['id'] for r in sub])
                    truth=np.array([[float(r[k]) for k in ('actual_ml','actual_g')] for r in sub])
                    pred=np.array([[float(r[arm+'_'+u]) for u in ('ml','g')] for r in sub])
                    e=abs(pred-truth)
                    np.testing.assert_allclose(np.mean([(100*e/truth)[by==k].mean(0) for k in set(by)],axis=0),
                                        reference['mape_pct_equal_dish'])
                    np.testing.assert_array_equal((e<=.2*truth).sum(0),reference['within_20_photos'])
                    assert sum(Counter(r[arm+'_labels'].split('|'))==Counter(r['expected'].split('|')) for r in sub)==reference['all_names_correct']
                    checked+=1
        verified[setup]={'rows':len(rows),'arms':len(methods),'verified_groups':checked,'ledger':sha256(path)}
    atomic_json(OUT/'score-verification.json',{'source':sha256(__file__),'workbook_blob':release.git_hash(book),'verified':verified})
    print(verified)


if __name__=='__main__':
    run()
