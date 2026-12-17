"""Apply a fixed screen-space placement protocol before opening any mixed-food annotations."""

from collections import Counter
from pathlib import Path
import struct
import zlib
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import ecustfd_adjacent_rescue as rescue
from . import ecustfd_completion_replay as replay
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

crop, size, oc = rescue.crop, rescue.size, rescue.oc
OUT = Path('research/portionnet/ecustfd-blind-card-placement-v1')
# Centers and dimensions as fractions of the frame. No value depends on a food or scene.
PLACEMENTS = {'original':None, 'left':(.30,.51,.17,.38), 'right':(.70,.49,.17,.38),
              'center':(.48,.50,.29,.34), 'upper-left':(.23,.27,.17,.22)}
COLOR = 184


def read_jpegs(names, commit, members):
    """Read just previously committed JPEG blobs from the official archive prefix."""
    archive=crop.source.dataset.PARTIAL
    wanted=set(names)
    data={}
    root=f'ECUSTFD-resized--{commit}/'
    with archive.open('rb') as stream:
        end=archive.stat().st_size
        while len(data)<len(wanted):
            header=stream.read(30)
            if len(header)<30 or not header.startswith(b'PK\x03\x04'):
                break
            _,_,flags,method,_,_,crc,nbytes,size,nname,nextra=struct.unpack('<4s5H3I2H',header)
            filename=stream.read(nname).decode('utf-8')
            stream.seek(nextra,1)
            if flags&8 or stream.tell()+nbytes>end:
                break
            path=filename.removeprefix(root)
            if path not in wanted:
                stream.seek(nbytes,1)
                continue
            payload=stream.read(nbytes)
            assert method in (0,8) and filename!=path
            raw=zlib.decompress(payload,-15) if method==8 else payload
            assert len(raw)==size==members[path]['size'] and zlib.crc32(raw)==crc
            assert crop.source.release.git_hash(raw)==members[path]['sha']
            data[path]=raw
    assert set(data)==wanted
    return data


def render():
    release=crop.source.release
    commit,members=release.author_release(release.AUDIT)
    names=sorted(n for n in members if n.startswith('JPEGImages/mix'))
    assert len(names)==108
    schedule={'placements_cx_cy_w_h':PLACEMENTS,'paper_rgb':COLOR,'names':names,'commit':commit,
              'score_bands':'maximum fraction of either author food box covered: 0, (0,.2), [.2,.4), [.4,1]',
              'placement_source':'fixed frame fractions only, applied identically to every frame'}
    atomic_json(OUT/'placement-rule.json',schedule)
    originals=read_jpegs(names,commit,members)
    variants,images,plan=[],{},[]
    for name in names:
        match=release.NAME.fullmatch(Path(name).stem)
        scene=match['specimen'].lower()
        view={'T':'top','S':'side'}[match['view'].upper()]
        photo=cv2.imdecode(np.frombuffer(originals[name],'u1'),cv2.IMREAD_COLOR)
        h,w=photo.shape[:2]
        for condition,setting in PLACEMENTS.items():
            img=photo.copy()
            rect=None
            if setting is not None:
                x,y,rw,rh=setting
                rect=[round((x-rw/2)*w),round((y-rh/2)*h),round((x+rw/2)*w),round((y+rh/2)*h)]
                a,b,c,d=rect
                img[b:d,a:c]=COLOR
            k=condition+'/'+name
            ok,png=cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,1])
            assert ok
            images[k]=png.tobytes()
            item={'path':k,'photo':name,'condition':condition,'id':scene,'view':view,'food':[0,0,1,1],'coin':[0,0,1,1]}
            variants.append(item)
            plan.append({'key':k,'photo':name,'condition':condition,'shape_hw':[h,w],'rect':rect,
                         'raw_jpg_blob':members[name]['sha'],'rendered_png_blob':release.git_hash(images[k])})
    atomic_json(OUT/'render-lock.json',{'procedure':sha256(OUT/'placement-rule.json'),'rows':plan})
    return variants,images,plan


def recover(variants,images,forecasts):
    lock=read_json(rescue.OUT/'training-lock.json')
    assert lock['source']==sha256(rescue.__file__)
    train,first,pixels,_=crop.source.load(fold_pool=True)
    stats,training,pos,(neg,neg_ids),_=rescue.native(train,first,pixels)
    contact,gate,_,_=rescue.completion.train()
    assert gate==lock['global_contact_gate']
    maskspec=read_json(crop.objects.OUTPUT/'results.json')['setups']['per-dish-exclusion']['locks']
    sizelock=read_json(size.OUTPUT/'training-lock.json')['choices']['per-dish-exclusion']
    configs=read_json(crop.parts.OUTPUT/'results.json')['setups']['per-dish-exclusion']['protocols']
    by_scene={}
    for cfg,m,s in zip(configs,maskspec,sizelock,strict=True):
        fit=np.array(crop.objects.eligible(train,set(cfg['fit_ids'])))
        detector=crop.parts.fit_detector(stats,train,fit)
        assert cfg['scenes']==m['scenes']==s['scenes']
        for scene in cfg['scenes']:
            by_scene[scene]=(fit,detector,m['rule'],s,lock['fold_crop_thresholds'][scene],size.gallery(train,fit))
    x,bank=rescue.compose_baseline(variants,OUT/'frozen-baseline','')
    keys,groups={},[]
    for i,r in enumerate(variants):
        fit,detector,mask_rule,_,_,_=by_scene[r['id']]
        img=cv2.imdecode(np.frombuffer(images[r['path']],'u1'),cv2.IMREAD_COLOR)
        rect=rescue.completion.flat_rectangle(img)
        candidates=[]
        accepted_masks=[]
        exposed=False
        if rect is not None:
            f,_=rescue.completion.sides(img,rect)
            exposed=contact.predict_proba(f[None,:])[0,1]>=gate
        if exposed:
            heat=crop.parts.score_map(x[i],detector)
            kept=crop.objects.choose(crop.objects.candidates(bank[i],heat,detector[0]),mask_rule)
            accepted_masks=[np.packbits(m).tobytes().hex() for _,m in kept]
            for _,m,origin in rescue.contact_candidates(img,rect,bank[i],kept,heat):
                key=crop.packed(i,m)
                keys[key]=(i,m)
                candidates.append((key,origin))
        groups.append((rect is not None,exposed,candidates,accepted_masks))
    folder=OUT/'rescue-crops'
    folder.mkdir(parents=True,exist_ok=True)
    with patch.object(crop,'OUTPUT',folder):
        z=crop.encode(keys,variants,images) if keys else np.zeros((0,*pos.shape[1:]),'f4')
    positive=rescue.similarities(z,pos)
    negatives=rescue.similarities(z,neg).mean(1)
    index={k:i for i,k in enumerate(keys)}
    shapes=np.stack([size.geometry(m) for m in training])
    qshape=np.array([size.geometry(m) for _,m in keys.values()]).reshape(-1,1,3)
    app=(1-positive.mean(1)).clip(0)/.12
    geo=abs(qshape-shapes).mean(2)/.18
    distances=(app,geo,.5*(app+geo))
    records=[]
    for r,(found,exposed,candidates,accepted_masks) in zip(variants,groups,strict=True):
        base=forecasts[r['path']]
        fit,_,_,choice,threshold,store=by_scene[r['id']]
        margins=[]
        for k,origin in candidates:
            i=index[k]
            cats,v=crop.vote(positive,train,fit,[i])
            scores=v.mean(1)[0]
            margin=positive[i].mean(0)[fit].max()-negatives[i,np.isin(neg_ids,fit)].max()
            margins.append((margin,scores.max(),i,str(cats[scores.argmax()]),origin))
        add,origin,extra_mask='', '', ''
        delta=np.zeros(2)
        if margins:
            margin,_,i,c,reason=max(margins)
            if margin>threshold:
                add,origin=c,reason
                extra_mask=next(k.split(':')[1] for k,_ in candidates if index[k]==i)
                amounts=size.alternatives(i,c,store,distances)
                for j,(method,weight) in enumerate(choice['size_rule_ml_g']):
                    val=amounts['baseline'][j]
                    delta[j]=val+weight*(amounts[method][j]-val)
        records.append({'id':r['id'],'photo':r['photo'],'condition':r['condition'],'view':r['view'],
            'baseline':base['guessed'],'rescued':base['guessed']+('|'+add if add else ''),
            'extra':add,'source':origin,'rectangle_detected':bool(found),'food_contact':bool(exposed),
            'extra_mask':extra_mask,'original_masks':'|'.join(accepted_masks) if extra_mask else '',
            'baseline_ml':float(base['prediction_ml']),'baseline_g':float(base['prediction_g']),
            'rescued_ml':float(base['prediction_ml']+delta[0]),'rescued_g':float(base['prediction_g']+delta[1])})
    return records


def score(records,plan):
    _,files,_=crop.source.dataset.package()
    release=crop.source.release
    labels=release.labels((release.AUDIT/'ecustfd-density.xls').read_bytes())
    originals={r['photo']:r for r in rescue.rows(size.OUTPUT/'per-dish-exclusion-predictions.csv')}
    for r,p in zip(records,plan,strict=True):
        assert r['photo']==p['photo'] and r['condition']==p['condition']
        w,h,boxes=release.boxes(files['Annotations/'+Path(r['photo']).stem+'.xml'])
        assert p['shape_hw']==[h,w]
        food=[o for o in boxes if o['name'] not in release.COINS]
        expected=[o['food_class'] for o in labels[r['id']]]
        assert len(food)==len(expected)==2
        rect=p['rect']
        overlaps=[oc.overlap(rect,o['bbox_xyxy'])/oc.rect_area(o['bbox_xyxy']) if rect else 0. for o in food]
        cover=max(overlaps)
        group='original' if rect is None else 'clear' if cover==0 else 'light' if cover<.2 else 'moderate' if cover<.4 else 'heavy'
        truth=np.sum([[o['volume_ml'],o['mass_g']] for o in labels[r['id']]],axis=0)
        def which_box(hexmask):
            m=np.unpackbits(np.frombuffer(bytes.fromhex(hexmask),'u1'),count=crop.GRID**2).astype(bool)
            yy,xx=np.where(m.reshape(crop.GRID,crop.GRID))
            xx=(xx+.5)*w/crop.GRID
            yy=(yy+.5)*h/crop.GRID
            shares=[]
            for o in food:
                left,top,right,bottom=o['bbox_xyxy']
                shares.append(float(np.mean((xx>=left)&(xx<right)&(yy>=top)&(yy<bottom))))
            j=int(np.argmax(shares))
            return food[j]['name'] if shares[j]>.5 else ''
        r['added_box']=''
        r['added_to_unmatched_box']=False
        if r['extra_mask']:
            extra_box=which_box(r['extra_mask'])
            already={which_box(k) for k in r['original_masks'].split('|') if k}
            r['added_box']=extra_box
            r['added_to_unmatched_box']=bool(extra_box and extra_box not in already)
        r.update(expected='|'.join(expected),actual_ml=float(truth[0]),actual_g=float(truth[1]),
                 max_cover=float(cover),min_cover=float(min(overlaps)),hits=sum(v>0 for v in overlaps),
                 covers_coin=any(oc.overlap(rect,o['bbox_xyxy'])>0 for o in boxes if rect and o['name'] in release.COINS),
                 band=group,xml_names_match=Counter(o['name'] for o in food)==Counter(expected),
                 cohort=originals[r['photo']]['cohort'])
        if rect is None:
            b=originals[r['photo']]
            assert r['baseline']==b['selected_labels']
            np.testing.assert_allclose([r['baseline_ml'],r['baseline_g']],[float(b['selected_ml']),float(b['selected_g'])],atol=.10)
    def summarize(values):
        replaced=[{**r,'condition':'subset'} for r in values]
        res=rescue.scores(replaced,'unseen')['subset']
        res['dishes']=len({r['id'] for r in values})
        res['extra_with_correct_name']=sum(r['extra'] and 
             Counter(r['expected'].split('|'))[r['extra']]>Counter(r['baseline'].split('|'))[r['extra']] or 0 for r in values)
        res['adds_to_already_full']=sum(bool(r['extra']) and len(r['baseline'].split('|'))>=2 for r in values)
        res['added_to_unmatched_author_box']=sum(r['added_to_unmatched_box'] for r in values)
        res['contacts']=sum(r['food_contact'] for r in values)
        for arm in ('baseline','rescued'):
            res[arm]['mape_by_photo']=np.mean([100*abs(r[arm+'_ml']-r['actual_ml'])/r['actual_ml'] for r in values])
        return res
    result={}
    for subset in ('all','first','repeat'):
        rows=[r for r in records if subset=='all' or r['cohort']==subset]
        groups={'all_cards':[r for r in rows if r['condition']!='original'],
                'hits_both':[r for r in rows if r['hits']==2],
                **{k:[r for r in rows if r['band']==k] for k in ('original','clear','light','moderate','heavy')}}
        result[subset]={k:summarize(v) for k,v in groups.items() if v}
    return result


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    variants,images,plan=render()
    print('Blind placement locked before annotation access:',len(variants),flush=True)
    original_model=replay.predict(variants,images,OUT/'frozen-baseline')
    records=recover(variants,images,original_model)
    scores=score(records,plan)
    path=OUT/'predictions.csv'
    save_csv(path,records)
    atomic_json(OUT/'results.json',{'render_lock':sha256(OUT/'render-lock.json'),
         'frozen_rescue':sha256(rescue.OUT/'training-lock.json'),'source':sha256(__file__),
         'ledger':sha256(path),'scores':scores})
    print({k:(v['photos'],v['additions'],v['adds_to_already_full'],v['baseline']['per_dish_mape_ml_g'][0],
          v['rescued']['per_dish_mape_ml_g'][0]) for k,v in scores['all'].items()},flush=True)


if __name__=='__main__':
    run()
