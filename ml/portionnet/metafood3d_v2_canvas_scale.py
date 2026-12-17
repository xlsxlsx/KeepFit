"""Check exact canvas restoration at the rendered model's RGB entry resolution and stress-test genuine pixel reduction."""

from collections import defaultdict
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

from . import metafood3d_v2_large_recipe_volume as large
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


model=large.model
OUTPUT=large.OUTPUT.parent/'portionnet-canvas-scale-v1'
CONDITIONS=('native','gray-center','gray-offset','black-center','black-offset','gray-resampled','black-resampled')


def seam_box(image):
    h,w=image.shape[:2]
    blank=image[0,0]
    diff=np.any(image!=blank,axis=2)
    yy=np.flatnonzero(diff.any(1))
    xx=np.flatnonzero(diff.any(0))
    if not len(yy) or not len(xx):
        return None
    a,b,c,d=xx[0],yy[0],xx[-1]+1,yy[-1]+1
    if min(a/w,b/h,(w-c)/w,(h-d)/h)<.025:
        return None
    border=(image[b,a:c],image[d-1,a:c],image[b:d,a],image[b:d,c-1])
    # A continuous rectangular seam gives stronger evidence of added canvas than the edge of a rounded food.
    if all(np.mean(np.max(abs(side.astype(float)-blank),axis=1)>6)>=.75 for side in border):
        return int(a),int(b),int(c),int(d)
    return None


def restore(image,native_size,known_grid):
    h,w=image.shape[:2]
    box=seam_box(image)
    if box:
        x,y,r,b=box
        return image[y:b,x:r]
    tw,th=native_size
    if known_grid and w>tw and h>th and w*th==h*tw:
        left,top=(w-tw)//2,(h-th)//2
        right,bottom=left+tw,top+th
        if (min(left/w,top/h)>=.025 and max(left/w,top/h)<=.30 and
            all(p.size and not np.any(p) for p in (image[:top],image[bottom:],image[top:bottom,:left],image[top:bottom,right:]))):
            return image[top:bottom,left:right]
    return image


def present(image,name):
    if name=='native':
        return image
    h,w=image.shape[:2]
    fill=137 if name.startswith('gray') else 0
    if name.endswith('resampled'):
        frame=np.full_like(image,fill)
        rh,rw=round(.75*h),round(.75*w)
        item=np.asarray(Image.fromarray(image).resize((rw,rh),Image.Resampling.LANCZOS))
    else:
        rh,rw=h,w
        frame=np.full((h+96,w+96,3),fill,dtype='u1')
        item=image
    top=(len(frame)-rh)//2
    left=(frame.shape[1]-rw)//2
    if name.endswith('offset'):
        top-=11
        left+=8
    frame[top:top+rh,left:left+rw]=item
    return frame


def canonical(image,size):
    return image if (image.shape[1],image.shape[0])==size else np.asarray(Image.fromarray(image).resize(size,Image.Resampling.BILINEAR))


def features(image):
    rgb=image[::2,::2]
    mask=rgb.max(2)>5
    yy,xx=np.where(mask)
    x=xx/rgb.shape[1]
    y=yy/rgb.shape[0]
    z=rgb[mask].astype(float)/255.
    return np.r_[mask.mean(),np.ptp(x),np.ptp(y),x.std(),y.std(),x.mean(),y.mean(),z.mean(0),z.std(0),
                  np.quantile(z,[.25,.75],axis=0).ravel()]


def digest(rgb):
    h=hashlib.sha256()
    h.update(np.asarray(rgb.shape,dtype='<i8').tobytes())
    h.update(np.ascontiguousarray(rgb))
    return h.hexdigest()


def run():
    data=model.Development.load(model.PREPARED)
    rgb=data.rgb_cache()
    first=rgb[data.view_indices[data.train[0],0]]
    size=(first.shape[1],first.shape[0])
    parent=large.OUTPUT/'confirmed-predictions.csv'
    assert sha256(parent)==read_json(large.OUTPUT/'results.json')['scores']['confirmed']['sha256']
    anchor=model.open_ledger(parent,data).reshape(-1,2)
    stamps=read_json(data.root/'dataset.json')['cache_sha256']
    assert sha256(data.root/'rgb.npy')==stamps['rgb.npy']
    OUTPUT.mkdir(exist_ok=True,parents=True)
    file=OUTPUT/'training-lock.json'
    atomic_json(file,{'source':sha256(__file__),'rgb':stamps['rgb.npy'],'dataset':data.fingerprint,'parent':sha256(parent),
           'grid_size_from_training':size,'conditions':CONDITIONS,'known_grid_assumption':'only for centered expansion of the standardized training canvas',
           'partial_restorations_are_not_reported_as_main_model_scores':True})
    k=[0,7,14]
    x=np.array([features(rgb[v]) for v in data.view_indices[data.train][:,k].ravel()])
    y=np.sqrt(data.targets[data.train].astype(float)).repeat(len(k),axis=0)
    auxiliary=ExtraTreesRegressor(n_estimators=180,min_samples_leaf=3,random_state=438,n_jobs=3).fit(x,y)
    held=data.view_indices[data.val].ravel()
    outcomes={}
    ledger=[]
    truth=data.targets[data.val].astype(float).repeat(model.VIEWS,axis=0)
    denom=data.targets[data.train].astype(float).mean(0)
    for condition in CONDITIONS:
        blocks=defaultdict(list)
        identical=defaultdict(list)
        for i,v in enumerate(held):
            original=rgb[v]
            visible=present(original,condition)
            decoded={}
            for name,item in [('raw',visible),('visible-seam',restore(visible,size,False)),
                              ('known-render-grid',restore(visible,size,True))]:
                img=canonical(item,size)
                key=digest(img)
                if key not in decoded:
                    decoded[key]=features(img)
                blocks[name].append(decoded[key])
                identical[name].append(np.array_equal(img,original))
                ledger.append({'food':data.objects[data.val[i//model.VIEWS]]['object_id'],'view':int(i%model.VIEWS),
                       'condition':condition,'method':name,'same_as_native_input':bool(identical[name][-1]),'pixel_hash':key})
        outcomes[condition]={}
        for name,block in blocks.items():
            p=auxiliary.predict(np.stack(block)).clip(0.)**2
            error=abs(p-truth).mean(0)
            if condition=='native' and name=='raw':
                native=p
            result={'exact_rgb':int(sum(identical[name])),'auxiliary_ml_kcal':error.tolist(),
                     'auxiliary_composite_pct':float(100*(error/denom).mean()),
                     'auxiliary_mean_abs_drift_ml_kcal':abs(p-native).mean(0).tolist()}
            if all(identical[name]):
                result['verified_main_input_score_pct']=float(100*(abs(anchor-truth).mean(0)/denom).mean())
            outcomes[condition][name]=result
    path=OUTPUT/'image-identities.csv'
    save_csv(path,ledger)
    atomic_json(OUTPUT/'results.json',{'lock':sha256(file),'identities':sha256(path),'observations':outcomes,
        'objects':len(data.val),'photos':len(held),'auxiliary_training_objects':len(data.train),'historical_test_evaluations':0})
    print({k:{m:(v['exact_rgb'],round(v['auxiliary_composite_pct'],2)) for m,v in opts.items()} for k,opts in outcomes.items()},flush=True)


if __name__=='__main__':
    run()
