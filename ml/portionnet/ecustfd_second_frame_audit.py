"""Audit the locked second frames and rerun inference with opaque filenames, IDs and view tags."""

from collections import Counter, defaultdict
import csv
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
from shutil import rmtree

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from . import ecustfd_opposite_view_readout as previous
from . import prepare_ecustfd_portions as release
from .common import atomic_json, read_json, sha256


ROOT = Path('research/portionnet')
OUT = ROOT/'ecustfd-second-frame-confirmation-v1'
RAW = Path('data/raw/ecustfd-resized-author-v1')
ARMS = ('joint','symmetric','supervised')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def image_checks(first, second):
    commit, members = release.author_release(release.AUDIT)
    assert commit == first['commit'] == second['commit']
    workbook = (release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert release.git_hash(workbook) == members['density.xls']['sha']
    labels = release.labels(workbook)
    previous_blobs = {r['jpeg_git_blob'] for r in first['views']}
    assert len(previous_blobs) == 22
    assert not previous_blobs.intersection(r['jpeg_git_blob'] for r in second['views'])
    pairs, truth, pictures = [], {}, []
    for a,b in zip(first['views'],second['views'],strict=True):
        assert (a['id'],a['view'])==(b['id'],b['view'])
        second_name = a['path'].replace('(1).JPG','(2).JPG')
        assert second_name != a['path'] and second_name == b['path']
        im2 = None
        canvases = []
        for item in (a, b):
            folder = {'initial':'remaining-single-specimens','opposite':'opposite-single-views','second':'second-single-views'}[item['which']]
            photo, xml = [(RAW/folder/item[k]).read_bytes() for k in ('path','xml')]
            assert release.git_hash(photo)==item['jpeg_git_blob']==members[item['path']]['sha']
            assert release.git_hash(xml)==item['xml_git_blob']==members[item['xml']]['sha']
            w,h,boxes = release.boxes(xml)
            obj, = [r for r in boxes if r['name'] not in release.COINS]
            measured, = labels[item['id']]
            assert obj['name']==measured['food_class']
            im = np.asarray(Image.open(BytesIO(photo)).convert('RGB'))
            assert im.shape == (h,w,3)
            canvases.append(im)
            if item is b:
                im2 = photo
                truth[item['path']] = measured['volume_ml'],measured['food_class'],item['view']
        x,y=canvases
        assert x.shape==y.shape
        d=np.abs(x.astype('i2')-y)
        # Binning removes most isolated JPEG/block perturbations.
        lo = [cv2.resize(v,(192,144),interpolation=cv2.INTER_AREA).astype(float) for v in (x,y)]
        pairs.append({'id':b['id'],'view':b['view'],'width_height':[w,h],
                      'raw_mean_absolute_rgb':float(d.mean()),
                      'fraction_identical_rgb_pixels':float(np.all(d==0,axis=2).mean()),
                      'lowres_mean_absolute_rgb':float(np.abs(lo[0]-lo[1]).mean()),
                      'lowres_rgb_correlation':float(np.corrcoef(lo[0].ravel(),lo[1].ravel())[0,1])})
        pictures.append(im2)
    assert len(truth)==22 and len({release.git_hash(p) for p in pictures})==22
    summary={k:[float(q) for q in np.quantile([v[k] for v in pairs],[0,.5,1])]
             for k in ('raw_mean_absolute_rgb','fraction_identical_rgb_pixels','lowres_mean_absolute_rgb','lowres_rgb_correlation')}
    return pictures,truth,{'workbook_git_blob':release.git_hash(workbook),'disjoint_jpeg_blobs':True,
                            'identical_decoded_pairs':sum(v['fraction_identical_rgb_pixels']==1. for v in pairs),
                            'min_median_max':summary,'pairs':pairs}


def quadrant_vectors(path):
    assert sha256(path)==read_json(path.with_name('features.json'))['sha256']
    with np.load(path) as z:
        patches=z['patches'].astype(np.float32)
        tiles=patches.reshape(len(patches),2,12,2,12,-1).mean(axis=(2,4)).reshape(len(patches),-1)
        return dict(zip(z['paths'].tolist(),tiles,strict=True))


def classifier_check():
    food=ROOT/'ecustfd-food-outline-ruler-v1'
    edge=ROOT/'ecustfd-coin-edge-refinement-v1'
    pose=ROOT/'ecustfd-single-view-pose-calibration-v1'
    lock=read_json(pose/'training-lock.json')
    train=read_csv(food/'training-oof.csv')
    edges={v['photo']:v for v in read_csv(edge/'training-oof.csv')}
    gate,strength=read_json(edge/'readout-lock.json')['selected']
    selector=read_json(ROOT/'ecustfd-joint-outline-readout-v1'/'training-lock.json')['selected']
    assert selector==['always',1.]
    view_log=defaultdict(lambda:defaultdict(list))
    features=quadrant_vectors(ROOT/'ecustfd-two-food-sum-v1'/'features'/'patches.npz')
    xs,ys=[],[]
    for r in train:
        photo=r['photo']
        v=release.NAME.fullmatch(Path(photo).stem)['view'].upper()
        e=edges[photo]
        raw=float(r['coarse_ml'])
        coin=raw+strength*(float(e['edge-0.5-1.0_ml'])-raw) if float(e['edge_confidence'])>=gate else raw
        guess=coin*float(r['mask-area_ml'])/raw if int(r['regions'])==1 else coin
        view_log[r['id']][v].append(np.log(guess))
        xs.append(features[photo])
        ys.append(v=='T')
    assert set(view_log)==set(lock['fit_objects'])
    shifts=[np.mean(v['T'])-np.mean(v['S']) for v in view_log.values() if len(v)==2]
    assert len(shifts)==lock['coefficients']['paired_training_sets']==82
    delta=float(np.median(shifts)/2)
    np.testing.assert_allclose([delta,-delta],lock['coefficients']['paired'],atol=1e-11)
    weights=Counter(r['id'] for r in train)
    scaler=StandardScaler().fit(xs)
    clf=LogisticRegression(C=.1,max_iter=1000).fit(scaler.transform(xs),ys,sample_weight=[1/weights[r['id']] for r in train])
    with np.load(OUT/'pose-classifier.npz') as saved:
        for key, value in [('mean',scaler.mean_),('scale',scaler.scale_),('coef',clf.coef_[0]),('bias',clf.intercept_)]:
            np.testing.assert_allclose(saved[key],value,atol=1e-8,rtol=1e-7)
    return scaler,clf,lock,delta


def anonymous_replay(pictures, plan, rows):
    scaler,clf,lock,delta=classifier_check()
    assert set(lock['fit_objects']).isdisjoint(spec['id'] for spec in plan['views'])
    assert plan['models']['symmetric']==['paired',1.] and plan['models']['supervised']==lock['choice']['confirmed']
    neutral=[{'id':f'item{i:03d}','path':f'frame{i:03d}.jpg','view':'withheld','which':'withheld'} for i in range(len(rows))]
    img=dict(zip((r['path'] for r in neutral),pictures,strict=True))
    def inputs(items):
        return [{'id':r['id'],'path':r['path'],'food':[0,0,1,1],'coin':[0,0,1,1]} for r in items],img
    # Re-extract RGB descriptors and masks. Only artificial identifiers are visible to the original forecast routine.
    scratch=Path('.cache').resolve()
    folder=scratch/('ecustfd-second-frame-audit-'+uuid4().hex)
    folder.mkdir()
    try:
        with patch.object(previous,'OUT',folder),patch.object(previous,'images_and_rows',inputs):
            raw=previous.predict({'views':neutral,'edge_gate':plan['edge_gate'],'selected':plan['selected']})
        vectors=quadrant_vectors(folder/'features'/'patches.npz')
        x=np.stack([vectors[r['path']] for r in neutral])
        probs=clf.predict_proba(scaler.transform(x))[:,1]
    finally:
        assert folder.resolve().parent==scratch and folder.name.startswith('ecustfd-second-frame-audit-')
        rmtree(folder)
    orig_features=quadrant_vectors(OUT/'features'/'patches.npz')
    for i,r in enumerate(rows):
        np.testing.assert_array_equal(x[i],orig_features[r['photo']])
    errors=defaultdict(list)
    for p,r,b in zip(probs,raw,rows,strict=True):
        errors['p_top'].append(abs(p-float(b['p_top'])))
        for arm,(mode,w) in plan['models'].items():
            a,z=lock['coefficients'][mode]
            value=r['joint']*np.exp(w*(a+(z-a)*p))
            errors[arm].append(abs(value-float(b[arm+'_ml'])))
    out={k:float(max(v)) for k,v in errors.items()}
    assert out['p_top']<1.e-8 and all(out[a]<.001 for a in ARMS)
    return {'training_objects':len(lock['fit_objects']),'training_pairs':82,'paired_log_half_offset':delta,
            'held_rows_recomputed_from_anonymous_single_rgb':len(raw),'max_absolute_difference':out}


def metric_checks(rows,truth,public):
    groups=defaultdict(list)
    for r in rows:
        y,food,view=truth[r['photo']]
        assert (float(r['actual_ml']),r['food'],r['view'])==(y,food,view)
        for k in ('all',food,view):
            groups[k].append(r)
    outcome={}
    for k,rs in groups.items():
        ids=sorted({r['id'] for r in rs})
        assert len(ids)==public[k]['foods'] and len(rs)==public[k]['photos']
        outcome[k]={}
        draws=np.random.default_rng(512289).integers(len(ids),size=(30000,len(ids)))
        for arm in ARMS:
            grouped=defaultdict(list)
            for row in rs:
                y=truth[row['photo']][0]
                grouped[row['id']].append(100*abs(float(row[arm+'_ml'])-y)/y)
            means=np.array([sum(grouped[d])/len(grouped[d]) for d in ids])
            record=public[k]['arms'][arm]
            if arm=='joint':
                baseline=means
            gain=baseline-means
            count=sum(x<=20 for errs in grouped.values() for x in errs)
            np.testing.assert_allclose(record['mape'],sum(means)/len(means),atol=1e-10)
            np.testing.assert_allclose(record['gain_points'],gain.mean(),atol=1e-10)
            np.testing.assert_allclose(record['ci95'],np.percentile(means[draws].mean(1),[2.5,97.5]),atol=1e-10)
            np.testing.assert_allclose(record['gain_ci95'],np.percentile(gain[draws].mean(1),[2.5,97.5]),atol=1e-10)
            assert count==record['within20'] and record['win_tie_loss']==[int((gain>1e-6).sum()),int((abs(gain)<=1e-6).sum()),int((gain< -1e-6).sum())]
            outcome[k][arm]={'mape':float(means.mean()),'within20':count}
    assert len(outcome)==6
    return outcome


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan=read_json(OUT/'protocol.json')
    prev=read_json(previous.OUT/'protocol.json')
    result=read_json(OUT/'results.json')
    assert plan['previous_view_plan']==sha256(previous.OUT/'protocol.json')
    assert plan['parent_inference']==sha256(previous.__file__)
    for key,path in [('ledger','predictions.csv'),('blind_ledger','blind-predictions.csv'),('classifier','pose-classifier.npz'),('protocol','protocol.json')]:
        assert result[key]==sha256(OUT/path)
    blind=read_csv(OUT/'blind-predictions.csv')
    rows=read_csv(OUT/'predictions.csv')
    assert all(all(r[k]==v for k,v in b.items()) for b,r in zip(blind,rows,strict=True))
    assert [r['photo'] for r in rows]==[r['path'] for r in plan['views']]
    pictures,truth,comparisons=image_checks(prev,plan)
    metrics=metric_checks(rows,truth,result['scores'])
    anonymized=anonymous_replay(pictures,plan,blind)
    assert result['correct_camera']==sum((float(r['p_top'])>=.5)==(truth[r['photo']][2]=='T') for r in blind)
    evidence={'audit_source':sha256(__file__),'locked_protocol':sha256(OUT/'protocol.json'),'predictions_sha256':result['ledger'],
              'metrics':metrics,'camera_correct':result['correct_camera'],'image_comparison':comparisons,'independent_rgb_replay':anonymized}
    atomic_json(OUT/'audit.json',evidence)
    print('Verified 18 grouped forecasts and paired intervals.',anonymized,comparisons['min_median_max'],flush=True)


if __name__=='__main__':
    run()
