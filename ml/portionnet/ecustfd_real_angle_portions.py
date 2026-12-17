"""Verify actual repeated camera views of weighed, displacement-measured foods by held specimen."""

import csv
import struct
import sys
import zlib
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
import numpy as np
import cv2
import torch
from scipy.linalg import cho_factor,cho_solve
from sklearn.model_selection import StratifiedKFold

from . import prepare_ecustfd_portions as release
from . import metafood3d_v2_landmark_pairs as land
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


OUTPUT=Path('research/portionnet/ecustfd-real-angle-portions-v1')
PARTIAL=release.ARCHIVE.with_name('ecustfd-resized.zip.download')


def package():
    commit,members=release.author_release(release.AUDIT)
    root=f'ECUSTFD-resized--{commit}/'
    data={}
    end=PARTIAL.stat().st_size
    with PARTIAL.open('rb') as stream:
        while stream.tell()<end:
            header=stream.read(30)
            if len(header)<30 or header[:4]!=b'PK\x03\x04':
                break
            _,_,flags,method,_,_,crc,nbytes,size,nname,nextra=struct.unpack('<4s5H3I2H',header)
            name=stream.read(nname).decode('utf-8')
            stream.read(nextra)
            if flags&8 or stream.tell()+nbytes>end:
                break
            payload=stream.read(nbytes)
            file=name.removeprefix(root)
            if file.endswith('/') or not file.startswith(('Annotations/','JPEGImages/')):
                continue
            if name==file or file not in members or method not in (0,8):
                raise ValueError('Unexpected official archive member.')
            raw=zlib.decompress(payload,-15) if method==8 else payload
            assert len(raw)==size==members[file]['size'] and zlib.crc32(raw)==crc and release.git_hash(raw)==members[file]['sha']
            data[file]=raw
    book=(release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert release.git_hash(book)==members['density.xls']['sha']
    tab=release.labels(book)
    views=defaultdict(dict)
    for file in sorted(data):
        if file.startswith('JPEGImages/'):
            match=release.NAME.fullmatch(Path(file).stem)
            key=match['specimen'].lower()
            if len(tab[key])!=1:
                continue
            xml='Annotations/'+Path(file).stem+'.xml'
            if xml not in data:
                continue
            _,_,boxes=release.boxes(data[xml])
            food=[b for b in boxes if b['name'] not in release.COINS]
            coins=[b for b in boxes if b['name'] in release.COINS]
            if len(food)==len(coins)==1:
                views[key][int(match['pair']),match['view'].upper()]=(file,food[0]['bbox_xyxy'],coins[0]['bbox_xyxy'])
    rows=[]
    for key,frames in sorted(views.items()):
        pairs=sorted({p for p,_ in frames if (p,'T') in frames and (p,'S') in frames})
        if len(pairs)<3:
            continue
        for j in (0,len(pairs)//2,len(pairs)-1):
            for angle in ('T','S'):
                file,food,coin=frames[pairs[j],angle]
                rows.append({'id':key,'label':tab[key][0]['food_class'],'pair':pairs[j],'angle':angle,'path':file,
                    'food':food,'coin':coin,'volume_ml':tab[key][0]['volume_ml'],'mass_g':tab[key][0]['mass_g']})
    counts=Counter(r['label'] for r in rows[::6])
    rows=[r for r in rows if counts[r['label']]>=5]
    return rows,data,commit


@torch.inference_mode()
def features(rows,source):
    file=OUTPUT/'rgb-features.npz'
    names=[r['path'] for r in rows]
    if file.exists() and (OUTPUT/'features.json').exists():
        rec=read_json(OUTPUT/'features.json')
        if sha256(file)==rec['sha256'] and rec['source']==sha256(__file__):
            with np.load(file) as z:
                np.testing.assert_array_equal(z['names'],names)
                return z['visual'].astype(float)
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    assert sha256(land.weights.CHECKPOINT)==land.dino.HF_SHA
    device=torch.device('cuda')
    net=land.dino.load_model(land.weights.CHECKPOINT,land.weights.SOURCE,device,torch.bfloat16)
    mu=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    out=[]
    for start in range(0,len(names),12):
        photos=[]
        for name in names[start:start+12]:
            bgr=cv2.imdecode(np.frombuffer(source[name],dtype='u1'),cv2.IMREAD_COLOR)
            photos.append(cv2.resize(bgr,(224,224),interpolation=cv2.INTER_AREA)[:,:,::-1])
        batch=torch.as_tensor(np.stack(photos),device=device).permute(0,3,1,2)
        values=net.forward_features(((batch.float()/255-mu)/sd).bfloat16())
        glob=values['x_norm_clstoken'].float()
        patches=values['x_norm_patchtokens'].float().reshape(len(glob),16,16,-1)
        center=patches[:,4:12,4:12].mean((1,2))
        out.append(torch.cat([torch.nn.functional.normalize(v,dim=1) for v in (glob,center)],dim=1).cpu().numpy())
    out=np.concatenate(out)
    np.savez_compressed(file,names=names,visual=out)
    atomic_json(OUTPUT/'features.json',{'sha256':sha256(file),'source':sha256(__file__),'encoder':land.dino.HF_SHA})
    return out.astype(float)


def regress(x,fit,q,target,penalty):
    center=x[fit].mean(0)
    a=x[fit]-center
    b=x[q]-center
    mean=(a*a).sum(1).mean().clip(1.e-8)
    k=a@a.T/mean
    cross=b@a.T/mean
    offset=target.mean(0)
    coef=cho_solve(cho_factor(k+penalty*np.eye(len(k)),check_finite=False),target-offset,check_finite=False)
    return offset+cross@coef


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    rows,source,commit=package()
    if not rows:
        raise ValueError('No complete real camera pairs could be recovered.')
    ids=np.array([r['id'] for r in rows]).reshape(-1,6)[:,0]
    classes=np.array([r['label'] for r in rows[::6]])
    print('Verified actual views:',len(ids),'specimens',len(rows),'photos',Counter(classes),flush=True)
    protocol=OUTPUT/'protocol.json'
    splits=[(f.tolist(),q.tolist()) for f,q in StratifiedKFold(5,shuffle=True,random_state=239).split(ids,classes)]
    atomic_json(protocol,{'source':sha256(__file__),'original_commit':commit,'archive':sha256(PARTIAL),
        'specimens':ids.tolist(),'folds':splits,'frames':[r['path'] for r in rows],'boxes_used_for_rgb':False,
        'schedule':'all available complete verified specimens with >=3 physical pairs and >=5 specimens per class; first, middle, last pair',
        'ridge':.45,'target':'sqrt(volume_ml), sqrt(mass_g)','train_modes':{'top-one':[0],'side-one':[1],
        'two-top':[0,4],'two-directions':[0,1],'six':[0,1,2,3,4,5]}})
    x=features(rows,source)
    amounts=np.array([[r['volume_ml'],r['mass_g']] for r in rows])
    # Conditional reference reads the author's food/coin rectangles, never used by the RGB-only estimators.
    geo=[]
    for r in rows:
        food,coin=np.asarray(r['food']),np.asarray(r['coin'])
        food_axes=food[2:]-food[:2]
        diameter=max(coin[2:]-coin[:2])
        geo.append(np.log(np.sort(25.*food_axes/diameter)))
    geo=np.array(geo)
    powers=np.column_stack((geo,geo**2,geo[:,0]*geo[:,1]))
    schedules=read_json(protocol)['train_modes']
    models={k:np.zeros_like(amounts) for k in [*schedules,'same-class-median','six-known-boxes','six-distilled-ruler']}
    sides=np.tile(['top','side'],len(rows)//2)
    for fit,held in splits:
        fi,hi=np.asarray(fit),np.asarray(held)
        q=(6*hi[:,None]+np.arange(6)).ravel()
        for name,slots in schedules.items():
            f=(6*fi[:,None]+np.asarray(slots)).ravel()
            # Scale the penalty by photos per food so duplicate views cannot lower regularization by repetition.
            pred=regress(x,f,q,np.sqrt(amounts[f]),.45*len(slots))
            models[name][q]=pred.clip(0.)**2
        f=(6*fi[:,None]+np.arange(6)).ravel()
        for i in hi:
            models['same-class-median'][i*6:i*6+6]=np.median(amounts[6*fi[classes[fi]==classes[i]]],axis=0)
        # Calibrate on measured training boxes; for distillation only, infer the corresponding metric cue from RGB.
        geo_pred=regress(x,f,q,geo[f],.45*6)
        newpowers=np.column_stack((geo_pred,geo_pred**2,geo_pred[:,0]*geo_pred[:,1]))
        pred=regress(powers,f,q,np.sqrt(amounts[f]),2.7)
        models['six-known-boxes'][q]=pred.clip(0.)**2
        rep=powers.copy()
        rep[q]=newpowers
        models['six-distilled-ruler'][q]=regress(rep,f,q,np.sqrt(amounts[f]),2.7).clip(0.)**2
    output=OUTPUT/'predictions.csv'
    save_csv(output,[{'food':r['id'],'photo':r['path'],'angle':sides[i],'pair':r['pair'],'actual_ml':amounts[i,0],
        'actual_g':amounts[i,1],**{k+'_'+u:float(p[i,t]) for k,p in models.items() for t,u in enumerate(('ml','g'))}}
        for i,r in enumerate(rows)])
    truth=amounts.reshape(-1,6,2)
    draws=np.random.default_rng(878).integers(len(ids),size=(12000,len(ids)))
    results={}
    for k,p in models.items():
        d=abs(p-amounts)
        pv=p.reshape(-1,3,2,2)
        diff=(d-abs(models['two-top']-amounts)).reshape(-1,6,2).mean(1)
        results[k]={'mae_ml_g':d.mean(0).tolist(),'wape_pct':(100*d.sum(0)/amounts.sum(0)).tolist(),
              'mape_pct':(100*(d/amounts).mean(0)).tolist(),'mae_ml_g_top':d[sides=='top'].mean(0).tolist(),
              'mae_ml_g_side':d[sides=='side'].mean(0).tolist(),'same_object_top_side_difference_ml_g':abs(pv[:,:,0]-pv[:,:,1]).mean((0,1)).tolist(),
              'mae_change_vs_two_top_ci95':np.quantile(diff[draws].mean(1),[.025,.975],axis=0).tolist(),
              'within_20_volume_photos':int((d[:,0]<=.2*amounts[:,0]).sum())}
    assert np.all(truth==truth[:,:1])
    atomic_json(OUTPUT/'results.json',{'protocol':sha256(protocol),'ledger':sha256(output),'specimens':len(ids),'photos':len(rows),
         'classes':dict(Counter(str(k) for k in classes)),'scope':'single real image, direct measured volume and mass; no calorie endpoint',
         'results':results})
    print({k:(v['mae_ml_g'],v['wape_pct']) for k,v in results.items()},flush=True)


if __name__=='__main__':
    run()
