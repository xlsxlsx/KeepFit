"""Test the trained invariance on a new size and on a different way to fill the same canvas."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

from . import nutrition5k_zoom_invariance as zoom
from .common import atomic_json,read_json,sha256


images,study,model,OUTPUT=zoom.images,zoom.study,zoom.model,zoom.OUTPUT
TESTS=(('smaller',.60,'median'),('edge-fill',.75,'edge'))


def render(rgb,fraction,background):
    h,w=rgb.shape[:2]
    new_h,new_w=round(h/fraction),round(w/fraction)
    y,x=(new_h-h)//2,(new_w-w)//2
    if background=='edge':
        result=np.pad(rgb,((y,new_h-h-y),(x,new_w-w-x),(0,0)),mode='edge')
    else:
        edges=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
        result=np.empty((new_h,new_w,3),dtype='uint8')
        result[:]=np.median(edges,axis=0)
        result[y:y+h,x:x+w]=rgb
    np.testing.assert_array_equal(result[y:y+h,x:x+w],rgb)
    return Image.fromarray(result)


def get_features(names,held,receipt):
    folder=OUTPUT/'stress-features'
    folder.mkdir(exist_ok=True)
    paths={p.parent.name:p for p in study.real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if p.parent.name in set(held)}
    assert all(receipt['source_rgb'][k]==sha256(paths[k]) for k in held)
    atomic_json(OUTPUT/'stress-protocol.json',{'source':sha256(__file__),'tests':TESTS,'dishes':held,
                'training':'locked paired 75% median-border training rules; the two additional transformations are evaluation only'})
    with TemporaryDirectory(dir=OUTPUT) as temp:
        files={}
        for k in held:
            with Image.open(paths[k]) as image:
                rgb=np.array(image.convert('RGB'))
            for tag,frac,background in TESTS:
                key=tag+'/'+k
                files[key]=Path(temp)/(tag+'-'+k+'.png')
                render(rgb,frac,background).save(files[key],compress_level=1)
        hashes={k:sha256(v) for k,v in files.items()}
        with patch.object(study.plate,'OUTPUT',folder),patch.object(model.recipe,'OUTPUT',folder):
            info=study.plate.extract(names,files,hashes)
            first,flipped=model.recipe.image_features(names,files,hashes)
    info.update({'recipe':first,'mirror-average':(first+flipped)/2})
    return info


def run():
    torch.set_num_threads(2)
    train,held,idx,dates=images.cohorts()
    n,nh=len(train),len(held)
    names=[tag+'/'+k for tag,_,_ in TESTS for k in held]
    feats=get_features(names,held,read_json(OUTPUT/'selection.json'))
    selection=read_json(OUTPUT/'training-lock.json')
    assert selection['source']==sha256(zoom.__file__)
    parent=read_json(model.OUTPUT/'training-lock.json')
    native=model.source.training_features(train+held)
    d=OUTPUT/'paired-features'
    with np.load(d/'features.npz') as z:
        paired={k:z[k][:len(idx)].astype(float) for k in model.source.BRANCHES}
    with np.load(d/'food-features.npz') as z:
        np.testing.assert_array_equal(z['ids'][:len(idx)],[train[i] for i in idx])
        food=z['recipe'][:len(idx)].astype(float)
        paired.update({'recipe':food,'mirror-average':(food+z['flipped'][:len(idx)].astype(float))/2})
    x={k:np.concatenate((native[k],paired[k],feats[k])) for k in native}
    pair_rows=np.full(n,-1,dtype=int)
    pair_rows[idx]=n+nh+np.arange(len(idx))
    q=np.r_[np.arange(n,n+nh),n+nh+len(idx)+np.arange(len(names))]
    records,invalid=study.real.food_records(set(train))
    assert not invalid
    preds=zoom.forecasts(x,np.arange(n),q,pair_rows,study.mass.targets(train,records),parent['setup'])
    known,_=study.real.food_records(set(held))
    valid=np.flatnonzero([k in known for k in held])
    truth=study.mass.targets([held[i] for i in valid],known)[:,2]
    metrics={}
    for i,(tag,_,_) in enumerate(TESTS,1):
        metrics[tag]={}
        for label,rule in [('base',zoom.BASE),('locked',selection['locked']),('trained_on_zoom',selection['best_augmented'])]:
            arr=preds[rule]
            p=arr[i*nh+valid]
            delta=abs(p-arr[valid])-abs(preds[zoom.BASE][i*nh+valid]-preds[zoom.BASE][valid])
            metrics[tag][label]={**model.source.score(truth,p),'drift_mae_kcal':float(abs(p-arr[valid]).mean()),
                 'paired_date_ci_drift':study.real.by_date_ci(delta,np.array([study.real.frame_date(held[j]) for j in valid]))}
    atomic_json(OUTPUT/'stress-results.json',{'protocol':sha256(OUTPUT/'stress-protocol.json'),
                'fixed_training':sha256(OUTPUT/'training-lock.json'),'held':len(valid),'outcomes':metrics})
    print(metrics,flush=True)


if __name__=='__main__':
    run()
