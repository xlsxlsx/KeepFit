"""Freeze the entire fruit estimator and move each opaque card to a new location per photograph."""

from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_blind_card_gallery as gallery
from . import ecustfd_blind_card_placement as blind
from . import ecustfd_orthogonal_rescue as four
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = Path('research/portionnet/ecustfd-card-position-jitter-v1')
OLD_BLIND, OLD_FOUR, OLD_GALLERY = blind.OUT, four.OUT, gallery.OUT
SEED = 512209
RADIUS = .12


def render():
    schedule = read_json(OUT/'protocol.json')
    release = blind.crop.source.release
    commit, members = release.author_release(release.AUDIT)
    names = sorted(n for n in members if n.startswith('JPEGImages/mix'))
    originals = blind.read_jpegs(names, commit, members)
    plan, variants, images = [], [], {}
    for name in names:
        ident = release.NAME.fullmatch(Path(name).stem)
        raw = cv2.imdecode(np.frombuffer(originals[name], 'u1'), cv2.IMREAD_COLOR)
        h, w = raw.shape[:2]
        for tag, fractions in blind.PLACEMENTS.items():
            image, rect = raw.copy(), None
            if fractions:
                x, y, sw, sh = fractions
                digest = hashlib.sha256(f'{SEED}|{name}|{tag}'.encode()).digest()
                u, v = [int.from_bytes(digest[i:i+8], 'big') / 2**64 for i in (0, 8)]
                left, right = max(sw/2, x-RADIUS), min(1-sw/2, x+RADIUS)
                top, bottom = max(sh/2, y-RADIUS), min(1-sh/2, y+RADIUS)
                cx, cy = left + u*(right-left), top + v*(bottom-top)
                rect = [round((cx-sw/2)*w),round((cy-sh/2)*h),round((cx+sw/2)*w),round((cy+sh/2)*h)]
                a,b,c,d = rect
                assert 0 <= a < c <= w and 0 <= b < d <= h
                image[b:d, a:c] = blind.COLOR
            ok, png = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION,1])
            assert ok
            key = tag+'/'+name
            images[key] = png.tobytes()
            variants.append({'path':key,'photo':name, 'condition':tag,'id':ident['specimen'].lower(),
                             'view':{'T':'top','S':'side'}[ident['view'].upper()], 'food':[0,0,1,1], 'coin':[0,0,1,1]})
            plan.append({'key':key, 'photo':name, 'condition':tag, 'shape_hw':[h,w], 'rect':rect,
                         'raw_jpg_blob':members[name]['sha'], 'rendered_png_blob':release.git_hash(images[key])})
    assert schedule['seed'] == SEED and schedule['radius_fraction_of_frame'] == RADIUS
    old = read_json(OLD_BLIND/'render-lock.json')['rows']
    for r,o in zip(plan, old, strict=True):
        assert r['key']==o['key']
        assert (r['rendered_png_blob']==o['rendered_png_blob']) == (r['condition']=='original')
    atomic_json(blind.OUT/'render-lock.json',{'procedure':sha256(OUT/'protocol.json'),'rows':plan})
    return variants, images, plan


def by_key(folder, filename):
    with (folder/filename).open(encoding='utf8', newline='') as stream:
        return {(r['photo'],r['condition']):r for r in csv.DictReader(stream)}


def verify(outputs, original, baseline):
    """Reconcile unmodified photos and report paired dish-level uncertainty for the final estimator."""
    ids = sorted({r['id'] for r in outputs.values()})
    rng = np.random.default_rng(2051205)
    draws = rng.integers(len(ids), size=(30000,len(ids)))
    def errors(part, model):
        return np.array([[np.mean([100*abs(float(r[model+'_'+col])-float(r['actual_'+col]))/float(r['actual_'+col])
                                   for r in part if r['id']==d]) for col in ('ml','g')] for d in ids])

    group = [v for k,v in outputs.items() if k[1]!='original']
    old_group = [v for k,v in original.items() if k[1]!='original']
    for k,v in outputs.items():
        ref=original[k]
        for col in ('actual_ml','actual_g','expected','cohort'):
            assert v[col]==ref[col]
        if k[1]=='original':
            for arm in gallery.ARMS:
                assert v[arm]==ref[arm]
                for unit in ('ml','g'):
                    np.testing.assert_allclose(float(v[arm+'_'+unit]),float(ref[arm+'_'+unit]),atol=.001,rtol=0)
    parent, extended = [errors(group,m) for m in ('parent','more_names')]
    direct = errors([v for k,v in baseline.items() if k[1]!='original'], 'baseline')
    old_extended=errors(old_group, 'more_names')
    bands=Counter(r['band'] for r in group)
    assert len(group)==432 and set(bands)=={'clear','light','moderate','heavy'}
    summary={}
    for name, pair in [('final',extended),('final_minus_old_location',extended-old_extended),
                       ('benefit_of_other_names',parent-extended),('benefit_vs_direct',direct-extended)]:
        summary[name]={'point_ml_g':pair.mean(0).tolist(),
                       'ci95_ml_g':np.quantile(pair[draws].mean(1), [.025,.975],axis=0).T.tolist()}
    summary['counts_by_band']=dict(bands)
    summary['checked_originals']=len(outputs)-len(group)
    return summary


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    left, upper, expanded = (OUT/s for s in ('left-right','four-edges','more-names'))
    for folder in (left,upper,expanded):
        folder.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/'protocol.json',{'source':sha256(__file__),'seed':SEED,'radius_fraction_of_frame':RADIUS,
        'placement':'independent uniforms around the four old centers bounded to keep paper in frame, same size and color',
        'prior_model_locks':[sha256(p/'training-lock.json') for p in (blind.rescue.OUT,OLD_FOUR,OLD_GALLERY)],
        'experiment_inputs':[sha256(m.__file__) for m in (blind,four,gallery)],
        'primary':'14-dish macro volume MAPE over four shifted cards per photo; all food and paper groups kept'})
    with patch.object(blind,'OUT',left), patch.object(four,'OUT',upper), patch.object(gallery,'OUT',expanded), patch.object(blind,'render',render):
        variants, images, plan = render()
        predictions = blind.replay.predict(variants,images,left/'frozen-baseline')
        records = blind.recover(variants,images,predictions)
        scores = blind.score(records,plan)
        save_csv(left/'predictions.csv',records)
        atomic_json(left/'results.json',{'ledger':sha256(left/'predictions.csv'),'scores':scores})
        print('Replayed baseline and two-edge detector',flush=True)
        del variants, images
        train, _, folds, refs, model, gate = four.prepare()
        scores = four.mixed_test(train,folds,refs,model,gate)
        atomic_json(upper/'results.json',{'mixed_ledger':sha256(upper/'mixed-predictions.csv'),'scores':scores})
        gallery.run()
    result = verify(by_key(expanded,'predictions.csv'),by_key(OLD_GALLERY,'predictions.csv'),by_key(left,'predictions.csv'))
    result['ledger'] = sha256(expanded/'predictions.csv')
    atomic_json(OUT/'verification.json',result)
    print('Audited jittered cards',result,flush=True)


if __name__=='__main__':
    run()
