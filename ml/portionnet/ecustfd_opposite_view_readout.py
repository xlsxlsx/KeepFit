"""Recheck the locked single-RGB ruler on the opposite real camera view of 11 measured foods."""

import argparse
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from . import ecustfd_coin_edge_refinement as edge
from . import ecustfd_food_outline_ruler as outline
from . import ecustfd_joint_outline_readout as joint
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv


OUT = Path('research/portionnet/ecustfd-opposite-view-readout-v1')
RAW = Path('data/raw/ecustfd-resized-author-v1/opposite-single-views')
ext, ruler = outline.ext, outline.ruler
ARMS = ('coarse','coin','area','joint')


def protocol():
    source = read_json(ext.OUT/'protocol.json')
    commit,members = ext.release.author_release(ext.release.AUDIT)
    assert commit==source['commit']
    eligible = [r for r in source['specimens'] if not r['training_collisions']]
    assert len(eligible)==11
    plan=[]
    for r in eligible:
        for which,view in [('initial',r['view']),('opposite',{'T':'S','S':'T'}[r['view']])]:
            photo=f"JPEGImages/{r['id']}{view}(1).JPG"
            xml=f"Annotations/{r['id']}{view}(1).xml"
            assert (photo==r['path'])==(which=='initial')
            plan.append({'id':r['id'],'which':which,'view':view,'path':photo,'xml':xml,
                         'jpeg_git_blob':members[photo]['sha'],'xml_git_blob':members[xml]['sha']})
    selected=read_json(joint.OUT/'training-lock.json')['selected']
    edge_gate=read_json(joint.COIN/'readout-lock.json')['selected']
    assert selected==['always',1.] and edge_gate==[.8,1.]
    frozen={'commit':commit,'fixed_view':'same clean 11; real view T(1) and S(1), no replacements',
            'joint_lock':sha256(joint.OUT/'training-lock.json'),'coin_lock':sha256(joint.COIN/'readout-lock.json'),
            'food_lock':sha256(joint.FOOD/'training-lock.json'),'initial_ledger':sha256(joint.OUT/'new11-predictions.csv'),
            'frozen_implementations':{m.__name__:sha256(m.__file__) for m in (edge,outline,joint)},
            'cohort':sha256(ext.OUT/'protocol.json'),'scoring':'MAPE by item then equal weight; no multiple-view predictions',
            'selected':selected,'edge_gate':edge_gate,'views':plan}
    target=OUT/'protocol.json'
    if target.exists():
        assert frozen==read_json(target)
    else:
        atomic_json(target,frozen)
    return frozen,members


def fetch_missing(plan,members):
    needed={r[k] for r in plan['views'] if r['which']=='opposite' for k in ('path','xml')}
    for zfile in sorted(RAW.parent.glob('*.zip')):
        with ZipFile(zfile) as archive:
            for zname in archive.namelist():
                short='/'.join(zname.split('/')[-2:])
                if short not in needed:
                    continue
                data=archive.read(zname)
                if ext.release.git_hash(data)==members[short]['sha']:
                    target=RAW/short
                    target.parent.mkdir(exist_ok=True,parents=True)
                    target.write_bytes(data)
                    needed.remove(short)
    selected=[r for r in plan['views'] if r['which']=='opposite']
    with patch.object(ext,'IMAGES',RAW):
        ext.fetch(selected,plan['commit'],members)


def images_and_rows(specs):
    imgs={}
    rows=[]
    for r in specs:
        root=RAW if r['which']=='opposite' else ext.IMAGES
        path=r['path']
        data=(root/path).read_bytes()
        assert ext.release.git_hash(data)==r['jpeg_git_blob']
        imgs[path]=data
        rows.append({'path':path,'id':r['id'],'food':[0,0,1,1],'coin':[0,0,1,1]})
    return rows,imgs


def predict(plan):
    specs=plan['views']
    pairs,images=images_and_rows(specs)
    folder=OUT/'features'
    folder.mkdir(exist_ok=True)
    with patch.object(ruler.vision,'OUTPUT',folder):
        patchvec,_,dims=ruler.vision.encode(pairs,images)
    with patch.object(outline.objects,'OUTPUT',OUT):
        pm=outline.objects.bank(pairs,images)
    known,held,oldimages,_=ruler.data.load(fold_pool=True)
    old_ids=set(read_json(outline.old.OUT/'protocol.json')['eligible_train'])
    fit_orig=[i for i,r in enumerate(known) if r['id'] in old_ids]
    assert old_ids.isdisjoint({r['id'] for r in pairs})
    paths,features,bb,sz=outline.old.arrays(ruler.mixture.OUTPUT/'features')
    assert paths==[r['path'] for r in known+held]
    masks=ext.crop.mask_bank(outline.objects.OUTPUT,known+held,oldimages)
    records=[known[i] for i in fit_orig]+pairs
    fit=np.arange(len(fit_orig))
    test=np.arange(len(fit),len(records))
    oldpatch=features[fit_orig]
    oldbox=bb[fit_orig]
    oldsz=sz[fit_orig]
    raw=np.concatenate([oldpatch,patchvec])
    sizes=np.concatenate([oldsz,dims])
    train_pixels,gram,sig=ruler.vision.landmarks(oldpatch,oldbox)
    pos=train_pixels[0,:,-6:]
    bank=(np.concatenate([raw,np.broadcast_to(pos,(len(raw),*pos.shape))],axis=2),gram,sig)
    stats=outline.parts.training_stats(outline.parts.unit(oldpatch),oldbox)
    train_y=np.array([[known[i]['volume_ml'],known[i]['mass_g']] for i in fit_orig])
    # External helpers also format metrics. Supply positive placeholders on held rows;
    # real measured quantities and held annotations are not available in this predictor.
    dummy_y=np.concatenate([train_y,np.ones((len(test),2))])
    dummy_boxes=np.concatenate([oldbox,np.tile([[[0,0,1,1],[0,0,1,1]]],(len(test),1,1))])
    contours=outline.evaluate(records,outline.parts.unit(raw),dummy_y,sizes,bank,stats,
                              [masks[i] for i in fit_orig]+pm,fit,test)
    coins=edge.fitted(records,oldimages|images,bank,sizes,dummy_boxes,dummy_y,fit,test,[(.5,1.)])
    combined=joint.align(contours,coins,*plan['edge_gate'])
    output=[]
    for spec,rec,guess in zip(specs,combined,joint.joined(combined,plan['selected']),strict=True):
        assert (rec['id'],rec['photo'])==(spec['id'],spec['path'])
        output.append({'id':rec['id'],'photo':rec['photo'],'view':spec['view'],'which':spec['which'],
                       'automatic_regions':rec['automatic_regions'],'clear_coin':rec['clear_coin'],
                       'coarse':rec['base_ml'],'coin':rec['coin_ml'],'area':rec['area_ml'],'joint':guess})
    return output


def score(rows):
    ids=sorted({r['id'] for r in rows})
    err=np.array([[[abs(r[m]/r['true_ml']-1)*100 for m in ARMS] for r in rows if r['id']==d] for d in ids]).mean(1)
    weights=np.random.default_rng(512191).integers(len(ids),size=(30000,len(ids)))
    vals={}
    for j,m in enumerate(ARMS):
        diff=err[:,0]-err[:,j]
        vals[m]={'mape':float(err[:,j].mean()),'ci95':np.quantile(err[:,j][weights].mean(1),[.025,.975]).tolist(),
                 'gain_over_coarse':float(diff.mean()),'gain_ci95':np.quantile(diff[weights].mean(1),[.025,.975]).tolist(),
                 'mae_ml':float(np.mean([abs(r[m]-r['true_ml']) for r in rows])),
                 'within20':sum(abs(r[m]-r['true_ml'])<=.2*r['true_ml'] for r in rows)}
    return {'photos':len(rows),'specimens':len(ids),'methods':vals}


def run(plan):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    records=predict(plan)
    prior={r['id']:r for r in joint.load(joint.OUT/'new11-predictions.csv',plan['initial_ledger'])}
    raw_before=OUT/'blind-predictions.csv'
    save_csv(raw_before,records)
    table=ext.release.labels((ext.release.AUDIT/'ecustfd-density.xls').read_bytes())
    for row,spec in zip(records,plan['views'],strict=True):
        measured,=table[row['id']]
        xmlroot=ext.IMAGES if spec['which']=='initial' else RAW
        xml=(xmlroot/spec['xml']).read_bytes()
        assert ext.release.git_hash(xml)==spec['xml_git_blob']
        _,_,boxes=ext.release.boxes(xml)
        food,=[o for o in boxes if o['name'] not in ext.release.COINS]
        assert food['name']==measured['food_class']
        row.update(true_ml=measured['volume_ml'],label=measured['food_class'])
        if row['which']=='initial':
            p=prior[row['id']]
            for arm,col in [('joint','locked_prediction_ml'),('coarse','base_ml'),('coin','coin_ml'),('area','area_ml')]:
                np.testing.assert_allclose(row[arm],float(p[col]),atol=.001,rtol=0)
    save_csv(OUT/'predictions.csv',records)
    parts={'all':records}
    for k,vals in [('which',('initial','opposite')),('view',('T','S')),('label',('mooncake','plum','sachima'))]:
        for v in vals:
            parts[v]=[r for r in records if r[k]==v]
    scores={k:score(rs) for k,rs in parts.items()}
    paired={}
    for r in records:
        paired.setdefault(r['id'],{})[r['view']]=r
    swings={k:{'top_ml':v['T']['joint'],'side_ml':v['S']['joint'],'true_ml':v['T']['true_ml'],
               'difference_ml':abs(v['T']['joint']-v['S']['joint'])} for k,v in paired.items()}
    first=parts['initial']
    second=parts['opposite']
    assert [r['id'] for r in first]==[r['id'] for r in second]
    delta=np.array([100*(abs(a['joint']-a['true_ml'])-abs(b['joint']-b['true_ml']))/a['true_ml'] for a,b in zip(second,first)])
    draws=np.random.default_rng(512192).integers(len(delta),size=(30000,len(delta)))
    result={'protocol':sha256(OUT/'protocol.json'),'source':sha256(__file__),'ledger':sha256(OUT/'predictions.csv'),
            'blind_ledger':sha256(raw_before),'scores':scores,'paired':swings,'opposite_minus_initial_pp':delta.mean().item(),
            'opposite_minus_initial_ci95':np.quantile(delta[draws].mean(1),[.025,.975]).tolist()}
    atomic_json(OUT/'results.json',result)
    print('Volume MAPE', {p:{a:round(v['mape'],2) for a,v in val['methods'].items()} for p,val in scores.items()},flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--fetch',action='store_true')
    arg.add_argument('--lock-only',action='store_true')
    opts=arg.parse_args()
    locked,members=protocol()
    print('Locked',len(locked['views']),'photos',sha256(OUT/'protocol.json'),flush=True)
    if opts.fetch:
        fetch_missing(locked,members)
    if not opts.lock_only:
        run(locked)
