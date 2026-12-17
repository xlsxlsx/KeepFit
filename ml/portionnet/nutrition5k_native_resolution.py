"""Test real pixel loss separately from digital padding at three single-photo resolutions."""

import csv
import io
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

from . import nutrition5k_zoom_restore as baseline
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


model,study=baseline.model,baseline.study
OUTPUT=model.OUTPUT.parent/'real-lossy-image-size-v1'
LEVELS=(.5,.75,.875)


def jpeg_reduced(image,level):
    reduced=image.resize(tuple(round(v*level) for v in image.size),Image.Resampling.LANCZOS)
    stream=io.BytesIO()
    reduced.save(stream,format='JPEG',quality=85)
    stream.seek(0)
    with Image.open(stream) as decoded:
        return decoded.convert('RGB').copy()


def canonical(image,training_size):
    w,h=image.size
    tw,th=training_size
    if w<tw and h<th and w*th==h*tw:
        return image.resize(training_size,Image.Resampling.BICUBIC)
    return image


def feature_bank(train,held,probe,paths,size):
    OUTPUT.mkdir(exist_ok=True,parents=True)
    root=OUTPUT/'image-features'
    root.mkdir(exist_ok=True)
    names=[train[i] for i in probe]+held
    keys=[f'{level}/{mode}/{k}' for level in LEVELS for mode in ('native-file','canonical') for k in names]
    source={k:sha256(paths[k]) for k in names}
    protocol=OUTPUT/'image-plan.json'
    atomic_json(protocol,{'source':sha256(__file__),'unscaled_pixels':source,'scales':LEVELS,
         'training_probe':[train[i] for i in probe],'native_size':size,'training_rows':len(train),'model':sha256(model.OUTPUT/'training-lock.json'),
         'candidate':'full frame bicubic normalization to modal training resolution only for smaller same-aspect images',
         'held_training_dates':'blocked five-fold on original training dishes','test_only_levels':[.5,.875]})
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        files={}
        for k in names:
            with Image.open(paths[k]) as frame:
                im=frame.convert('RGB')
                for level in LEVELS:
                    small=jpeg_reduced(im,level)
                    for tag,image in [('native-file',small),('canonical',canonical(small,size))]:
                        key=f'{level}/{tag}/{k}'
                        files[key]=Path(tmp)/(key.replace('/','_')+'.png')
                        image.save(files[key],compress_level=1)
        digests={k:sha256(files[k]) for k in keys}
        with patch.object(study.plate,'OUTPUT',root), patch.object(model.recipe,'OUTPUT',root):
            d=study.plate.extract(keys,files,digests)
            a,b=model.recipe.image_features(keys,files,digests)
        d.update({'recipe':a,'mirror-average':(a+b)/2})
        return {k:d[k] for k in (*model.source.BRANCHES,'recipe','mirror-average')},keys


def run():
    torch.set_num_threads(2)
    train,held,_,dates=baseline.images.cohorts()
    rng=np.random.default_rng(285)
    probe=np.sort(np.concatenate([rng.choice(np.flatnonzero(dates==d),2,replace=False) for d in np.unique(dates)]))
    names=train+held
    wanted=set(names)
    paths={p.parent.name:p for p in study.real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if p.parent.name in wanted}
    counts=Counter()
    for k in train:
        with Image.open(paths[k]) as im:
            counts[im.size]+=1
    size=counts.most_common(1)[0][0]
    print('Training photograph dimensions',counts,'reduced calibration dishes',len(probe),flush=True)
    z,keys=feature_bank(train,held,probe,paths,size)
    native=model.source.training_features(names)
    x={k:np.concatenate((v,z[k])) for k,v in native.items()}
    mapping={k:i+len(names) for i,k in enumerate(keys)}
    readings,issues=study.real.food_records(set(train))
    assert not issues
    y=study.mass.targets(train,readings)
    model_cfg=read_json(model.OUTPUT/'training-lock.json')
    locked_rule=tuple(model_cfg['locked'])
    # Evaluate calibration dishes only after excluding their full capture date from the estimator.
    def predict(f,q):
        return model.compare(x,f,q,y,dates,model_cfg['setup'])[locked_rule]
    comparisons=[]
    for group in np.array_split(np.random.default_rng(47).permutation(np.unique(dates)),5):
        f=np.flatnonzero(~np.isin(dates,group))
        c=probe[np.isin(dates[probe],group)]
        q=np.r_[c,[mapping[f'0.75/{mode}/{train[i]}'] for mode in ('native-file','canonical') for i in c]]
        ref,small,enlarged=predict(f,q).reshape(3,-1)
        comparisons.append({'dishes':len(c),'drift_change':float((abs(enlarged-ref)-abs(small-ref)).mean()),
              'mae_change':float((abs(enlarged-y[c,2])-abs(small-y[c,2])).mean())})
    total=lambda field:np.average([r[field] for r in comparisons],weights=[r['dishes'] for r in comparisons])
    use=bool(total('mae_change')<=0 and total('drift_change')<0 and sum(r['drift_change']<0 for r in comparisons)>=4)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'plan':sha256(OUTPUT/'image-plan.json'),'cv':comparisons,'selected':use,'evaluation_labels_used_in_choice':0})
    eval_keys=[f'{level}/{m}/{k}' for level in LEVELS for m in ('native-file','canonical') for k in held]
    q=np.r_[np.arange(len(train),len(names)),[mapping[k] for k in eval_keys]]
    all_p=predict(np.arange(len(train)),q)
    ref=all_p[:len(held)]
    rec=read_json(model.OUTPUT/'results.json')
    with (model.OUTPUT/'single-photo-kcal.csv').open(encoding='utf-8',newline='') as f:
        original={r['dish']:float(r['locked']) for r in csv.DictReader(f)}
    assert sha256(model.OUTPUT/'single-photo-kcal.csv')==rec['ledger']
    np.testing.assert_allclose(ref,[original[k] for k in held],atol=1.e-8)
    cube=all_p[len(held):].reshape(len(LEVELS),2,len(held))
    file=OUTPUT/'single-photo-predictions.csv'
    save_csv(file,[{'dish':k,'original':ref[i],**{f'{s}/{m}':cube[j,t,i] for j,s in enumerate(LEVELS)
              for t,m in enumerate(('small','resample'))}} for i,k in enumerate(held)])
    r,invalid=study.real.food_records(set(held))
    ok=np.array([i for i,k in enumerate(held) if k in r])
    truth=study.mass.targets([held[i] for i in ok],r)[:,2]
    eval_days=np.array([study.real.frame_date(held[i]) for i in ok])
    results={}
    for j,s in enumerate(LEVELS):
        native,canon=cube[j][:,ok]
        results[str(s)]={}
        for m,p in [('native-file',native),('canonical',canon),('locked',canon if use else native)]:
            change=abs(p-truth)-abs(native-truth)
            results[str(s)][m]={**model.source.score(truth,p),'drift_kcal':float(abs(p-ref[ok]).mean()),
                     'paired_change_ci95_kcal':study.real.by_date_ci(change,eval_days)}
    atomic_json(OUTPUT/'results.json',{'training_lock':sha256(lock),'ledger':sha256(file),'valid':len(ok),'invalid':invalid,
           'original':model.source.score(truth,ref[ok]),'training_sizes':{str(k):v for k,v in counts.items()},'outcomes':results})
    print(use,results,flush=True)


if __name__=='__main__':
    run()
