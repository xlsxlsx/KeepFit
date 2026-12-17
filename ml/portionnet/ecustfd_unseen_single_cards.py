"""Freeze the previous single-food training gallery before adding genuinely new specimen photographs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_orthogonal_rescue as orth
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


crop, size, blind = orth.crop, orth.size, orth.blind
release = crop.source.release
OUT = Path('research/portionnet/ecustfd-unseen-single-cards-v1')
IMAGES = Path('data/raw/ecustfd-resized-author-v1/remaining-single-specimens')


def protocol():
    table = release.labels((release.AUDIT/'ecustfd-density.xls').read_bytes())
    pool, _, _, _ = crop.source.load(fold_pool=True)
    old_ids = {r['id'] for r in pool}
    missing = sorted(k for k, rows in table.items() if len(rows) == 1 and k not in old_ids)
    assert len(missing) == 12 and len(old_ids) == 134
    commit, members = release.author_release(release.AUDIT)
    fit = set(read_json(orth.single.OUT/'results.json')['training_ids'])
    choices = []
    seen = Counter()
    for key in missing:
        row = table[key][0]
        label = row['food_class']
        angle = ('T','S')[seen[label] % 2]
        seen[label] += 1
        name = f'JPEGImages/{key}{angle}(1).JPG'
        xml = 'Annotations/'+Path(name).stem+'.xml'
        assert name in members and xml in members
        collision = [k for k in sorted(fit) if any(v['food_class'] == label and
                     (v['volume_ml']==row['volume_ml'] or v['mass_g']==row['mass_g']) for v in table[k])]
        choices.append({'id':key,'label':label,'path':name,'xml':xml,'view':angle,
                        'mass_g':row['mass_g'],'volume_ml':row['volume_ml'],'training_collisions':collision,
                        'class_in_train': any(table[k][0]['food_class']==label for k in fit)})
    return choices, commit, members


def fetch(choices, commit, members):
    def download(ref):
        path = IMAGES/ref
        if path.exists() and release.git_hash(path.read_bytes())==members[ref]['sha']:
            return
        url = f'https://raw.githubusercontent.com/Liang-yc/ECUSTFD-resized-/{commit}/{quote(ref)}'
        expected = members[ref]
        with urlopen(url,timeout=15) as stream:
            blob = stream.read(expected['size']+1)
        assert len(blob)==expected['size'] and release.git_hash(blob)==expected['sha']
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(blob)
    with ThreadPoolExecutor(max_workers=8) as workers:
        list(workers.map(download,[r[k] for r in choices for k in ('path','xml')]))


def variants(choices, members):
    images, rows = {}, []
    for record in choices:
        source = (IMAGES/record['path']).read_bytes()
        xml = (IMAGES/record['xml']).read_bytes()
        for k, blob in [('path',source),('xml',xml)]:
            assert release.git_hash(blob)==members[record[k]]['sha']
        w,h,boxes = release.boxes(xml)
        foods = [b for b in boxes if b['name'] not in release.COINS]
        assert len(foods) == 1 and foods[0]['name']==record['label']
        rgb = cv2.imdecode(np.frombuffer(source,'u1'),cv2.IMREAD_COLOR)
        assert rgb.shape[:2]==(h,w)
        for condition, fractions in blind.PLACEMENTS.items():
            im = rgb.copy()
            if fractions:
                cx,cy,sw,sh=fractions
                l,t,r,b = [round(v*n) for n,v in zip((w,h,w,h),(cx-sw/2,cy-sh/2,cx+sw/2,cy+sh/2))]
                im[t:b,l:r] = blind.COLOR
            path = condition+'/'+record['path']
            ok, png = cv2.imencode('.png', im,[cv2.IMWRITE_PNG_COMPRESSION,1])
            assert ok
            images[path]=png.tobytes()
            rows.append(dict(path=path,condition=condition,id=record['id'],food=[0,0,1,1],coin=[0,0,1,1]))
    return rows, images


def evaluate(choices, members):
    rows, images = variants(choices, members)
    train, _, folds, references, model, gate = orth.prepare()
    globalsize = read_json(size.OUTPUT/'training-lock.json')['choices']['global-exclusion'][0]
    part = read_json(crop.parts.OUTPUT/'results.json')['setups']['global-exclusion']['protocols'][0]
    fit, detector, maskrule, sizerule, _, store, _ = folds['single']
    assert not {train[i]['id'] for i in fit} & {r['id'] for r in rows}
    features = OUT/'features'
    features.mkdir(exist_ok=True, parents=True)
    with patch.object(orth.rescue.oc.patches,'OUTPUT',features):
        x,_,_ = orth.rescue.oc.patches.encode(rows,images)
    with patch.object(crop.objects,'OUTPUT',OUT):
        proposals = crop.objects.bank(rows,images)
    keys,slots = {},[]
    for i,r in enumerate(rows):
        heat=crop.parts.score_map(crop.parts.unit(x[i:i+1])[0],detector)
        found=crop.objects.choose(crop.objects.candidates(proposals[i],heat,detector[0]),maskrule)
        items=[]
        for name,m in found:
            key=crop.packed(i,m)
            keys[key]=(i,m)
            items.append((name,key))
        if not items:
            items=[(crop.parts.regions(heat,detector[0],part['rule'])[0][1],None)]
        slots.append(items)
    folder=OUT/'intact-crops'
    folder.mkdir(parents=True,exist_ok=True)
    with patch.object(crop,'OUTPUT',folder):
        desc=crop.encode(keys,rows,images)
    pos,_,shape=references
    sim=orth.rescue.similarities(desc,pos)
    app=(1-sim.mean(1)).clip(0)/.12
    geo=abs(np.stack([size.geometry(m) for _,m in keys.values()])[:,None,:]-shape).mean(2)/.18
    distance=(app,geo,.5*(app+geo))
    index={k:j for j,k in enumerate(keys)}
    left=orth.extend(rows,images,[False]*len(rows),OUT,OUT/'left-crops',train,folds,references,model,gate,
                     False,orth.left_right_candidates)
    upper=orth.extend(rows,images,[bool(a['extra']) for a in left],OUT,OUT/'upper-crops',train,folds,references,
                      model,gate,False)
    truth={r['id']:r for r in choices}
    evaluated=[]
    for r,items,a,b in zip(rows,slots,left,upper,strict=True):
        names=[name for name,_ in items]
        if items[0][1] is not None:
            cats,v=crop.vote(sim,train,fit,[index[k] for _,k in items])
            names=list(crop.named(cats,v,names)[globalsize['recognition']])
        values = [size.alternatives(index.get(k),label,store,distance) for label,(_,k) in zip(names,items,strict=True)]
        total=[]
        for j,(arm,weight) in enumerate(sizerule):
            total.append(sum(v['baseline'][j]+weight*(v[arm][j]-v['baseline'][j]) for v in values))
        record=truth[r['id']]
        assert not (a['extra'] and b['extra'])
        evaluated.append({'id':r['id'],'path':r['path'],'condition':r['condition'],'label':record['label'],
                          'known':record['class_in_train'],'clean':not bool(record['training_collisions']),
                          'actual_ml':record['volume_ml'],'actual_g':record['mass_g'],
                          'raw_labels':'|'.join(names),'left_extra':a['extra'],'upper_extra':b['extra'],
                          'raw_ml':total[0],'raw_g':total[1],
                          'four_ml':total[0]+a['increment_ml']+b['increment_ml'],
                          'four_g':total[1]+a['increment_g']+b['increment_g']})
    return evaluated


def metrics(rows):
    ret={'n':len(rows),'objects':len({r['id'] for r in rows})}
    for key in ('raw','four'):
        pred=np.array([[r[key+'_ml'],r[key+'_g']] for r in rows])
        y=np.array([[r['actual_ml'],r['actual_g']] for r in rows])
        names=[r['raw_labels'].split('|')+([r['left_extra'] or r['upper_extra']] if key=='four' and (r['left_extra'] or r['upper_extra']) else []) for r in rows]
        ret[key]={'count_correct':sum(len(v)==1 for v in names),'label_correct':sum(v==[r['label']] for v,r in zip(names,rows)),
                  'mape_ml_g':(100*abs(pred-y)/y).mean(0).tolist(),'mae_ml_g':abs(pred-y).mean(0).tolist()}
    return ret


def run(download):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    choices,commit,members=protocol()
    lock=OUT/'protocol.json'
    atomic_json(lock,{'source':sha256(__file__),'commit':commit,'specimens':choices,
                      'orthogonal_lock':sha256(orth.OUT/'training-lock.json'),
                      'rule':'all unpublished-in-local-gallery single specimens; within each class alternate top and side; first pair; fixed four positions; exclude training measurement collisions from primary score'})
    if download:
        fetch(choices,commit,members)
    rows=evaluate(choices,members)
    path=OUT/'predictions.csv'
    save_csv(path,rows)
    groups={}
    for name, pool in [('all',rows),('no-collision',[r for r in rows if r['clean']]),('known-and-clean',[r for r in rows if r['known'] and r['clean']]),('unknown',[r for r in rows if not r['known']])]:
        for phase in ('original','cards'):
            subset=[r for r in pool if (r['condition']=='original')==(phase=='original')]
            if subset:
                groups[f'{name}/{phase}']=metrics(subset)
    atomic_json(OUT/'results.json',{'protocol':sha256(lock),'ledger':sha256(path),'scores':groups})
    print(groups,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    run(parser.parse_args().fetch)
