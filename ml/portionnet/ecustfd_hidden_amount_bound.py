"""Bound single-image relative error when two hidden-amount explanations receive identical pixels."""

from pathlib import Path

import numpy as np

from . import prepare_ecustfd_portions as release
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

ROOT=Path('research/portionnet')
OUT=ROOT/'ecustfd-hidden-amount-bound-v1'


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    book=(release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert release.git_hash(book)==release.author_release(release.AUDIT)[1]['density.xls']['sha']
    groups={k:v for k,v in release.labels(book).items() if len(v)==2}
    plan=read_json(ROOT/'ecustfd-controlled-occlusion-v1'/'intervention.json')['photo_plan']
    # For every plate consider each independently measured item as the potentially hidden one.
    rows=[]
    for name,items in sorted(groups.items()):
        for j,item in enumerate(items):
            other=items[1-j]
            table={'dish':name,'possibly_hidden':item['food_class'],'visible':other['food_class']}
            for u,target in [('ml','volume_ml'),('g','mass_g')]:
                low,high=other[target],other[target]+item[target]
                best=2*low*high/(low+high)
                worst=(high-low)/(high+low)
                assert np.allclose([(best-low)/low,(high-best)/high],[worst,worst])
                # Intervals from the two hypotheses overlap exactly if a single answer can satisfy both.
                assert (1.2*low+.000001>=.8*high)==(worst<=.2+.0000001)
                table.update({f'known_remaining_{u}':low,f'known_total_{u}':high,f'minimax_prediction_{u}':best,
                              f'best_possible_worst_error_pct_{u}':100*worst,f'can_cover_both_at20_{u}':bool(worst<=.2+1.e-12)})
            rows.append(table)
    photo_targets=[(r['photo'],r['target_name']) for r in plan if r['condition']=='original']
    matched=[]
    for photo,food in photo_targets:
        key=release.NAME.fullmatch(Path(photo).stem)['specimen']
        matched.append(next(r for r in rows if r['dish']==key and r['possibly_hidden']==food))
    output={}
    for name,subset in [('each_component_once',rows),('target_with_smaller_apparent_box_in_first_28',matched)]:
        output[name]={'cases':len(subset)}
        for u in ('ml','g'):
            e=[r[f'best_possible_worst_error_pct_{u}'] for r in subset]
            output[name][u]={'min':min(e),'median':float(np.median(e)),'max':max(e),
                     'above20':sum(v>20+1.e-9 for v in e)}
    save_csv(OUT/'two_possible_amounts.csv',rows)
    atomic_json(OUT/'results.json',{'source':sha256(__file__),'workbook':release.git_hash(book),
        'assumption':'same remaining visible pixels and all cues of the hidden item including shadows are unobservable',
        'target':'one prediction must cover both hidden-present and removed hypotheses; worst case, not measured model error',
        'outcomes':output})
    print(output)


if __name__=='__main__':
    run()
