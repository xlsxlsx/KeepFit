"""Build matched full-frame views at 75% apparent size with the source pixels left intact."""

from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

from . import nutrition5k_recipe_portion_interaction as model
from .common import atomic_json, read_json, sha256


study,recipe=model.study,model.recipe
OUTPUT=model.OUTPUT.parent/'real-photo-zoom-invariance-v1'


def cohorts():
    plan=read_json(study.full.OUTPUT/'training-pool.json')
    test=read_json(study.coverage.OUTPUT/'selection.json')
    train=sorted(plan['old_training']+plan['new_ids'])
    evaluation=test['before']+test['new_dates']
    dates=np.array([study.real.frame_date(k) for k in train])
    rng=np.random.default_rng(679)
    selected=[]
    for day in sorted(set(dates)):
        ix=np.flatnonzero(dates==day)
        selected.extend(rng.choice(ix,size=min(6,len(ix)),replace=False).tolist())
    assert not set(dates)&{study.real.frame_date(k) for k in evaluation}
    return train,evaluation,np.array(sorted(selected)),dates


def render(path,dest):
    with Image.open(path) as frame:
        rgb=np.array(frame.convert('RGB'))
    h,w=rgb.shape[:2]
    edges=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]),axis=0)
    fill=np.median(edges,axis=0).astype('uint8')
    height,width=round(h/.75),round(w/.75)
    y,x=(height-h)//2,(width-w)//2
    canvas=np.empty((height,width,3),dtype='uint8')
    canvas[:]=fill
    canvas[y:y+h,x:x+w]=rgb
    assert np.array_equal(canvas[y:y+h,x:x+w],rgb)
    Image.fromarray(canvas).save(dest,compress_level=1)


def run():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    train,held,idx,dates=cohorts()
    names=[train[i] for i in idx]+held
    wanted=set(names)
    paths={p.parent.name:p for p in study.real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if p.parent.name in wanted}
    assert set(paths)==wanted
    hashes={k:sha256(paths[k]) for k in names}
    receipt=read_json(recipe.OUTPUT/'features.json')
    assert all(receipt['hashes'][k]==v for k,v in hashes.items())
    folder=OUTPUT/'paired-features'
    folder.mkdir(exist_ok=True)
    atomic_json(OUTPUT/'selection.json',{'code':sha256(__file__),'parent':sha256(model.OUTPUT/'training-lock.json'),
               'training':len(train),'training_dates':len(set(dates)),'paired_training_dishes':[train[i] for i in idx],
               'held_dishes':held,'source_rgb':hashes,'relative_width':.75,
               'padding':'centered source RGB with unchanged pixels and a constant median border RGB'})
    with TemporaryDirectory(dir=OUTPUT) as temp:
        pairs={k:Path(temp)/(k+'.png') for k in names}
        for k,path in pairs.items():
            render(paths[k],path)
        sums={k:sha256(p) for k,p in pairs.items()}
        print('Frames complete:',len(idx),'trained pairs and',len(held),'held pairs.',flush=True)
        with patch.object(study.plate,'OUTPUT',folder),patch.object(recipe,'OUTPUT',folder):
            study.plate.extract(names,pairs,sums)
            print('DINO and geometry complete.',flush=True)
            recipe.image_features(names,pairs,sums)
        print('Paired recipe descriptors complete.',flush=True)


if __name__=='__main__':
    run()
