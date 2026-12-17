"""Upper bound on improvement from fixing only photos with multiple visible components."""

import csv
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json, sha256


ROOT = Path('research/portionnet')
OUT = ROOT/'portionnet-visible-instance-inputs-v1'


def run():
    features=OUT/'features.csv'
    assert sha256(features)==read_json(OUT/'result.json')['sha256']
    reference=ROOT/'portionnet-large-recipe-volume-v1'
    ledger=reference/'confirmed-predictions.csv'
    base=read_json(reference/'results.json')['scores']['confirmed']
    assert sha256(ledger)==base['sha256']
    with features.open(encoding='utf8',newline='') as f:
        lookup={r['rgb_member']:r for r in csv.DictReader(f) if r['split']=='val'}
    with ledger.open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
    dataset=Path('data/prepared/metafood3d-v2-reproduction-v1/dataset.json')
    data=read_json(dataset)['objects']
    # Reproduce the float32 target normalization used by the benchmark.
    scale=np.array([r['targets'] for r in data if r['split']=='train'],dtype='f4').mean(0)
    ids=np.array([r['object_id'] for r in rows])
    assert len(lookup)==len(rows)==1020 and set(lookup)=={r['rgb_member'] for r in rows}
    predictions=np.array([[float(r[k]) for k in ('volume_ml','energy_kcal')] for r in rows])
    truth=np.array([[float(r[k]) for k in ('true_volume_ml','true_energy_kcal')] for r in rows])
    e=abs(predictions-truth)
    score=lambda a:float(100*(a.mean(0)/scale).mean())
    np.testing.assert_allclose(score(e),100*base['metrics']['selection_score'],atol=4.e-5)
    count=lambda field:np.array([int(lookup[r['rgb_member']][field]) for r in rows])
    masks={'multiple_whole':count('count')>1,'multiple_nested':count('child_count')>1,
          'could_not_find_or_multiple_nested':count('child_count')!=1,
          'multiple_rgb_islands':count('silhouette_count')>1}
    # Especially favorable bound: allow use of other images to find a suspect object and give its true amounts on every view.
    masks['any_view_multiple_nested_entire_object']=np.isin(ids,ids[masks['multiple_nested']])
    out={}
    for label,mask in masks.items():
        both=e.copy()
        both[mask]=0
        volume=e.copy()
        volume[mask,0]=0
        out[label]={'photos':int(mask.sum()),'objects':len(set(ids[mask])),'original_mae_selected_ml_kcal':e[mask].mean(0).tolist(),
                    'perfect_volume_and_energy_score':score(both),'perfect_volume_only_score':score(volume),
                    'selected_share_of_total_absolute_errors_pct':(100*e[mask].sum(0)/e.sum(0)).tolist()}
    individual=(100*e/scale).mean(1)
    sorted_errors=np.sort(individual)[::-1]
    minimum=int(np.flatnonzero(score(e)-np.cumsum(sorted_errors)/len(rows)<20)[0])+1
    atomic_json(OUT/'error-budget.json',{'source':sha256(__file__),'ledger':sha256(ledger),'features':sha256(features),
         'score_pct':score(e),'normalizers_ml_kcal':scale.tolist(),'outcomes':out,'perfect_oracle_top_photos_minimum_for_sub20':minimum})
    print(score(e),out,minimum,flush=True)


if __name__=='__main__':
    run()
