"""Reconcile the complete real-photo series and the prior two pairs of camera captures."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from .common import atomic_json, read_json, sha256
from . import prepare_ecustfd_portions as release


ROOT = Path('research/portionnet')
OUT = ROOT/'ecustfd-remaining-single-views-v1'
RAW = Path('data/raw/ecustfd-resized-author-v1')
ARMS = ('joint', 'symmetric', 'supervised')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def score(rows):
    by_subject = defaultdict(list)
    for row in rows:
        values = [float(row[arm+'_ml']) for arm in ARMS]
        actual = float(row['actual_ml'])
        by_subject[row['id']].append([100*abs(value-actual)/actual for value in values])
    errors = np.stack([np.mean(photos, axis=0) for photos in by_subject.values()])
    gains = errors[:, [0]]-errors
    sample = np.random.default_rng(51207).integers(len(errors), size=(30000,len(errors)))
    return {'photos':len(rows), 'subjects':len(by_subject),
            'mape_percent':dict(zip(ARMS, errors.mean(0).tolist(), strict=True)),
            'mape_gain_ci95':dict(zip(ARMS, np.quantile(gains[sample].mean(1), [.025,.975], axis=0).T.tolist(), strict=True)),
            'within20':dict(zip(ARMS, (np.concatenate(list(by_subject.values()))<=20).sum(0).tolist(), strict=True)),
            'mean_per_subject':dict(zip(by_subject, errors.tolist(), strict=True))}


def run():
    result = read_json(OUT/'results.json')
    protocol = read_json(OUT/'protocol.json')
    assert result['protocol']==sha256(OUT/'protocol.json')
    assert result['ledger']==sha256(OUT/'predictions.csv')
    assert result['blind_ledger']==sha256(OUT/'blind-predictions.csv')
    assert result['classifier']==sha256(OUT/'pose-classifier.npz')
    commit, manifest = release.author_release(release.AUDIT)
    assert commit==protocol['commit']
    workbook = (release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert release.git_hash(workbook)==manifest['density.xls']['sha']
    labels = release.labels(workbook)
    known = {r['id'] for r in protocol['views']}
    names = {}
    for name in manifest:
        if not name.startswith('JPEGImages/'):
            continue
        match = release.NAME.fullmatch(Path(name).stem)
        if match and match['specimen'].lower() in known:
            names[name] = int(match['pair'])
    series = read_csv(OUT/'predictions.csv')
    blind = read_csv(OUT/'blind-predictions.csv')
    assert len(names)==356 and len(series)==312
    assert {r['photo'] for r in series}=={p for p,k in names.items() if k>=3}
    blobs = set()
    visuals = defaultdict(dict)
    for row, start, spec in zip(series, blind, protocol['views'], strict=True):
        assert (row['id'],row['photo'])==(start['id'],start['photo'])==(spec['id'],spec['path'])
        assert all(row[k]==v for k,v in start.items())
        (truth,) = labels[row['id']]
        assert (row['food'],float(row['actual_ml']),row['view'])==(truth['food_class'],truth['volume_ml'],spec['view'])
        root=RAW/'remaining-camera-series'
        jpeg=(root/spec['path']).read_bytes()
        xml=(root/spec['xml']).read_bytes()
        photo_digest=release.git_hash(jpeg)
        assert photo_digest==spec['jpeg_git_blob']==manifest[spec['path']]['sha']
        assert release.git_hash(xml)==spec['xml_git_blob']==manifest[spec['xml']]['sha']
        blobs.add(photo_digest)
        w,h,objects=release.boxes(xml)
        assert [o['name'] for o in objects if o['name'] not in release.COINS]==[row['food']]
        pixels=cv2.imdecode(np.frombuffer(jpeg, dtype='u1'),cv2.IMREAD_COLOR)
        assert pixels.shape[:2]==(h,w)
        visuals[row['id'],row['view']][names[row['photo']]]=cv2.resize(pixels,(102,77),interpolation=cv2.INTER_AREA).astype('i2')
    assert len(blobs)==len(series)
    prior1=ROOT/'ecustfd-single-view-pose-calibration-v1'
    prior2=ROOT/'ecustfd-second-frame-confirmation-v1'
    assert read_json(prior1/'results.json')['scores']['both']['ledger']==sha256(prior1/'both.csv')
    assert read_json(prior2/'results.json')['ledger']==sha256(prior2/'predictions.csv')
    first=[]
    for r in read_csv(prior1/'both.csv'):
        view=release.NAME.fullmatch(Path(r['photo']).stem)['view'].upper()
        first.append({'id':r['id'],'photo':r['photo'],'actual_ml':r['y'],'food':labels[r['id']][0]['food_class'],
                      'view':view,'joint_ml':r['raw_ml'],'symmetric_ml':r['paired-full_ml'],'supervised_ml':r['confirmed_ml']})
    full=first+read_csv(prior2/'predictions.csv')+series
    assert {r['photo'] for r in full}==set(names) and len(full)==len(names)
    n_low=0
    adjacent=[]
    for frames in visuals.values():
        indices=sorted(frames)
        for k,j in zip(indices, indices[1:]):
            diff=float(np.abs(frames[k]-frames[j]).mean())
            adjacent.append(diff)
            n_low+=int(diff<2)
    bands = {'new_series':series,'all_images':full,'paired_3_through_7':[r for r in series if names[r['photo']]<=7]}
    for side in ('S','T'):
        bands['all_'+side]=[r for r in full if r['view']==side]
    reports={k:score(v) for k,v in bands.items()}
    for arm in ARMS:
        np.testing.assert_allclose(reports['new_series']['mape_percent'][arm],result['scores']['all']['arms'][arm]['mape'])
    evidence={'source':sha256(__file__),'verified_series_sha256':result['ledger'],'complete_unique_views':len(names),
              'independently_checked_new_jpeg_xml_pairs':len(series),
              'correct_camera_count':sum((float(r['p_top'])>=.5)==(r['view']=='T') for r in series),
              'series_adjacent_lowres_rgb_mean_abs_difference':{'pairs':len(adjacent),'min':min(adjacent),'median':median(adjacent),
                                                                 'max':max(adjacent),'under_2_255':n_low}, 'groups':reports}
    atomic_json(OUT/'audit.json',evidence)
    print([(k, v['photos'], v['mape_percent']) for k,v in reports.items()], flush=True)


if __name__=='__main__':
    run()
