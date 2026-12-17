"""Include every previously unused listed real camera capture of the 11 measured specimens."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_second_frame_confirmation as repeat
from .common import atomic_json, read_json, sha256


OUT=repeat.joint.ROOT/'ecustfd-remaining-single-views-v1'
RAW=repeat.RAW.parent/'remaining-camera-series'


def protocol():
    before=read_json(repeat.OUT/'protocol.json')
    release=repeat.ext.release
    commit, members=release.author_release(release.AUDIT)
    assert commit==before['commit']
    ids={r['id'] for r in before['views']}
    seen={r['jpeg_git_blob'] for p in (repeat.previous.OUT,repeat.OUT) for r in read_json(p/'protocol.json')['views']}
    plan=[]
    for name in sorted(members):
        if not name.startswith('JPEGImages/'):
            continue
        m=release.NAME.fullmatch(Path(name).stem)
        if not m or m['specimen'].lower() not in ids or int(m['pair'])<3:
            continue
        xml='Annotations/'+Path(name).stem+'.xml'
        entry=members[name]
        assert entry['sha'] not in seen and xml in members
        plan.append({'id':m['specimen'].lower(),'view':m['view'].upper(),'pair':int(m['pair']),'which':'series',
                     'path':name,'xml':xml,'jpeg_git_blob':entry['sha'],'xml_git_blob':members[xml]['sha']})
    assert {r['id'] for r in plan}==ids and len(ids)==11 and len(plan)>0
    pairs=defaultdict(list)
    for r in plan:
        pairs[r['id'],r['pair']].append(r['view'])
    assert all(sorted(v)==['S','T'] for v in pairs.values())
    record={**{k:v for k,v in before.items() if k not in ('views','design','source','primary')},
            'parent_protocol':sha256(repeat.OUT/'protocol.json'),'source':sha256(__file__),
            'design':'All author-listed matched T/S photos of these 11 IDs with index >=3. Keep all rows regardless of error or pose confidence. Report identical source blobs, if any.',
            'primary':'existing locked symmetric single-photo model; average all per-photo relative errors within specimen then average specimens',
            'views':plan,'source_blob_repeats':len(plan)-len({r['jpeg_git_blob'] for r in plan}),
            'per_specimen_photos':dict(Counter(r['id'] for r in plan))}
    OUT.mkdir(exist_ok=True,parents=True)
    lock=OUT/'protocol.json'
    if lock.exists():
        assert record==read_json(lock)
    else:
        atomic_json(lock,record)
    return record,members


def run(fetch,lock_only):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan,members=protocol()
    print('Locked',len(plan['views']),'previously unused photographs of',len(plan['per_specimen_photos']),'subjects.',flush=True)
    if lock_only:
        return
    if fetch:
        with patch.object(repeat.ext,'IMAGES',RAW):
            repeat.ext.fetch(plan['views'],plan['commit'],members)
    with patch.object(repeat,'OUT',OUT),patch.object(repeat,'RAW',RAW):
        rows,cls=repeat.execute(plan)
    groups={'all':rows}
    for col in ('food','view'):
        for v in sorted({r[col] for r in rows}):
            groups[v]=[r for r in rows if r[col]==v]
    assert all(r['photo']==s['path'] for r,s in zip(rows,plan['views'],strict=True))
    early=[r for r,s in zip(rows,plan['views'],strict=True) if s['pair']<=7]
    assert len(early)==110 and all(v==10 for v in Counter(r['id'] for r in early).values())
    groups['first_five_complete_pairs']=early
    scores={k:repeat.metrics(v) for k,v in groups.items()}
    # How much of a low mean comes from the much more photographed foods?
    for k,rs in groups.items():
        scores[k]['photo_weighted_symmetric_mape']=float(np.mean([100*abs(r['symmetric_ml']/r['actual_ml']-1) for r in rs]))
    atomic_json(OUT/'results.json',{'protocol':sha256(OUT/'protocol.json'),'classifier':sha256(cls),
                'blind_ledger':sha256(OUT/'blind-predictions.csv'),'ledger':sha256(OUT/'predictions.csv'),
                'correct_camera':sum((r['p_top']>=.5)==(r['view']=='T') for r in rows),'scores':scores})
    print('Finished',[(k,v['photos'],round(v['arms']['symmetric']['mape'],3)) for k,v in scores.items()],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--lock-only',action='store_true')
    args=parser.parse_args()
    run(args.fetch,args.lock_only)
