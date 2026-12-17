"""Remove a symmetric digital border using one image; verify raw, padded, and lossy resized photos."""

import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

from . import nutrition5k_zoom_stress as stress
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


zoom,images,model,study,OUTPUT=stress.zoom,stress.images,stress.model,stress.study,stress.OUTPUT


def recognized_box(a):
    h,w=a.shape[:2]
    def plausible(top,bottom,left,right):
        y=(top+bottom)/h
        x=(left+right)/w
        return (min(top/h,bottom/h,left/w,right/w)>=.035 and max(x,y)<=.63 and
                abs(top-bottom)<=max(5,.018*h) and abs(left-right)<=max(5,.018*w) and abs(x-y)<=.035)
    corners=np.concatenate([a[y:y+6,x:x+6].reshape(-1,3) for y in (0,h-6) for x in (0,w-6)])
    fill=np.median(corners,axis=0)
    difference=np.max(np.abs(a.astype(np.int16)-fill),axis=2)>12
    y=np.flatnonzero(difference.mean(1)>.02)
    x=np.flatnonzero(difference.mean(0)>.02)
    if len(x) and len(y) and plausible(y[0],h-y[-1]-1,x[0],w-x[-1]-1):
        return int(x[0]),int(y[0]),int(x[-1]+1),int(y[-1]+1)
    # Edge-extension repeats the same border row or column; the last copy is part of the original.
    b=a.astype(np.int16)
    y=np.flatnonzero((np.max(abs(b[1:]-b[:-1]),axis=2)>3).mean(1)>.02)
    x=np.flatnonzero((np.max(abs(b[:,1:]-b[:,:-1]),axis=2)>3).mean(0)>.02)
    if len(x) and len(y) and plausible(y[0],h-y[-1]-2,x[0],w-x[-1]-2):
        return int(x[0]),int(y[0]),int(x[-1]+2),int(y[-1]+2)
    return 0,0,w,h


def lossy(rgb):
    def jpeg(pic):
        stream=io.BytesIO()
        pic.save(stream,format='JPEG',quality=85)
        stream.seek(0)
        with Image.open(stream) as result:
            return np.array(result.convert('RGB'))
    h,w=rgb.shape[:2]
    small=Image.fromarray(rgb).resize((round(w*.75),round(h*.75)),Image.Resampling.LANCZOS)
    direct=jpeg(small)
    padded=stress.render(np.asarray(small),.75,'median')
    return direct,jpeg(padded)


def run():
    torch.set_num_threads(2)
    train,held,idx,dates=images.cohorts()
    sel=read_json(OUTPUT/'selection.json')
    zoom_lock=read_json(OUTPUT/'training-lock.json')
    lock=OUTPUT/'border-protocol.json'
    atomic_json(lock,{'code':sha256(__file__),'paired-training':sha256(OUTPUT/'training-lock.json'),
               'detector':'symmetric 3.5%-31.5% padding per side verified by flat or edge-repeated pixels',
               'jpeg_quality':85,'whole-frame_downsample':.75,'no_held_targets_in_detection':True})
    root=OUTPUT/'restored-features'
    root.mkdir(exist_ok=True)
    raw={p.parent.name:p for p in study.real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if p.parent.name in set(held)}
    mobile=model.source.external
    phone_rows=read_json(mobile.OUTPUT/'preflight.json')['samples']
    keys=[str(r['dish_id']) for r in phone_rows]
    incoming=read_json(zoom.external.OUTPUT/'results.json')
    with (zoom.external.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as stream:
        base={r['dish']:float(r['predicted_kcal']) for r in csv.DictReader(stream)}
    assert sha256(zoom.external.OUTPUT/'single-photo-kcal.csv')==incoming['ledger']
    entries,files={},{}
    def add(tag,k,src,ref,remove):
        rect=recognized_box(src) if remove else (0,0,src.shape[1],src.shape[0])
        x0,y0,x1,y1=rect
        result=src[y0:y1,x0:x1]
        same=np.array_equal(result,ref)
        changed=rect!=(0,0,src.shape[1],src.shape[0])
        key=tag+'/'+k
        entries[key]={'image':k,'condition':tag,'detected_digital_border':changed,'bit_identical_to_original':same}
        if not same:
            files[key]=Path(temp)/(tag+'-'+k+'.png')
            Image.fromarray(result).save(files[key],compress_level=1)
        return key
    with TemporaryDirectory(dir=OUTPUT) as temp:
        for k in held:
            assert sha256(raw[k])==sel['source_rgb'][k]
            with Image.open(raw[k]) as im:
                a=np.array(im.convert('RGB'))
            add('original',k,a,a,True)
            for tag,scale,pad in [('pad75',.75,'median'),('pad60',.60,'median'),('edge75',.75,'edge')]:
                add(tag,k,np.array(stress.render(a,scale,pad)),a,True)
            direct,jpeg=lossy(a)
            add('small-file',k,direct,a,True)
            add('jpeg-before',k,jpeg,a,False)
            add('jpeg-after',k,jpeg,a,True)
        for k,row in zip(keys,phone_rows,strict=True):
            path=Path(temp)/('mobile-'+k+'.png')
            model.source.read_rgb(row,path)
            with Image.open(path) as im:
                a=np.array(im.convert('RGB'))
            add('original-phone',k,a,a,True)
        names=list(files)
        hashes={k:sha256(p) for k,p in files.items()}
        print('Unique inputs needing feature extraction:',len(names),flush=True)
        with patch.object(study.plate,'OUTPUT',root),patch.object(model.recipe,'OUTPUT',root):
            f=study.plate.extract(names,files,hashes)
            food,mirror=model.recipe.image_features(names,files,hashes)
        f.update({'recipe':food,'mirror-average':(food+mirror)/2})
    # The restored images go through the unchanged published model.
    x=model.source.training_features(train)
    x={k:np.concatenate((v,f[k])) for k,v in x.items()}
    rec,bad=study.real.food_records(set(train))
    assert not bad
    y=study.mass.targets(train,rec)
    model_config=read_json(model.OUTPUT/'training-lock.json')
    scored=model.compare(x,np.arange(len(train)),len(train)+np.arange(len(names)),y,dates,model_config['setup'])
    estimates=dict(zip(names,scored[tuple(model_config['locked'])]))
    for k,item in entries.items():
        item['predicted_kcal']=float(estimates[k] if k in estimates else base[item['image']])
    ledger=OUTPUT/'border-predictions.csv'
    save_csv(ledger,list(entries.values()))
    known,_=study.real.food_records(set(held))
    truth={k:v for k,v in zip(list(known),study.mass.targets(list(known),known)[:,2])}
    truth.update({r['dish_id']:r['true_kcal'] for r in read_json(model.source.OUTPUT/'results.json')['rows']})
    metrics={}
    for tag in dict.fromkeys(v['condition'] for v in entries.values()):
        items=[v for v in entries.values() if v['condition']==tag and v['image'] in truth]
        forecast=np.array([v['predicted_kcal'] for v in items])
        y=np.array([truth[v['image']] for v in items])
        drift=abs(forecast-np.array([base[v['image']] for v in items]))
        metrics[tag]={'valid':len(items),'flagged':sum(v['detected_digital_border'] for v in items),
             'bitwise_restored':sum(v['bit_identical_to_original'] for v in items),**model.source.score(y,forecast),
             'mean_drift_kcal':float(drift.mean())}
    atomic_json(OUTPUT/'border-results.json',{'protocol':sha256(lock),'ledger':sha256(ledger),
                   'original_recipe_training':sha256(model.OUTPUT/'training-lock.json'),'metrics':metrics})
    print(metrics,flush=True)


if __name__=='__main__':
    run()
