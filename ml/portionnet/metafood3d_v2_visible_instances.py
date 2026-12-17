"""Extract candidate whole food silhouettes and nested pieces on the locked RGB views."""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from . import metafood3d_v2_landmark_pairs as land
from . import nutrition5k_sam2_foreground as sam
from .common import atomic_json, read_json, sha256
from .compare_subset import save_csv

OUTPUT=Path('research/portionnet/portionnet-visible-instance-inputs-v1')
SIDE=48


def fill(mask):
    return cv2.resize(mask.astype('f4'),(SIDE,SIDE),interpolation=cv2.INTER_AREA)>.5


def nonoverlap(first,limit=.68):
    keep=[]
    for quality,area,mask in sorted(first,key=lambda a:-a[0]*np.sqrt(a[1])):
        if not any(np.count_nonzero(mask & other)>limit*min(area,size) for _,size,other in keep):
            keep.append((quality,area,mask))
    return keep


def measures(image,predictor):
    fg=image.max(2)>4
    gridfg=fill(fg)
    yy,xx=np.where(fg)
    x0,x1=int(xx.min()),int(xx.max())
    y0,y1=int(yy.min()),int(yy.max())
    steps=(np.arange(5)+.5)/5
    points=np.int32([[int(x0+(x1-x0)*dx),int(y0+(y1-y0)*dy)] for dx in steps for dy in steps])
    points=points[fg[points[:,1],points[:,0]]]
    if not len(points):
        points=np.array([[xx[len(xx)//2],yy[len(yy)//2]]])
    predictor.set_image(image)
    unique={}
    area=int(gridfg.sum())
    floor=max(3,.022*area)
    for batch in np.array_split(points,max(1,int(np.ceil(len(points)/14)))):
        masks,quality,_=predictor.predict(batch[:,None,:],np.ones((len(batch),1),'i4'),multimask_output=True)
        for raw,prob in zip(masks.reshape(-1,*fg.shape),quality.ravel()):
            if prob<.78:
                continue
            m=fill(raw)
            inside=m & gridfg
            size=int(inside.sum())
            if size<floor or size<.85*m.sum():
                continue
            key=np.packbits(inside).tobytes()
            if key not in unique or unique[key][0]<prob:
                unique[key]=(float(prob),size,inside)
    layers=list(unique.values())
    whole=nonoverlap(layers)
    children=[]
    for parent in whole:
        _,size,mask=parent
        nested=nonoverlap([s for s in layers if .045*size<=s[1]<=.84*size and
                                np.count_nonzero(s[2]&mask)>=.92*s[1]],limit=.40)
        if len(nested)>=2 and np.logical_or.reduce([m for _,_,m in nested]).sum()>=.57*size:
            children.extend(nested)
        else:
            children.append(parent)
    cover=np.logical_or.reduce([m for _,_,m in whole]).sum() if whole else 0
    _,_,components,_=cv2.connectedComponentsWithStats(gridfg.astype('u1'),connectivity=8)
    sizes=sorted((s for _,s,_ in whole),reverse=True)+[0,0]
    return {'count':len(whole),'child_count':len(children),'silhouette_count':int(np.sum(components[1:,4]>=floor)),
            'foreground_fraction':float(fg.mean()),'largest_fraction':sizes[0]/SIDE**2,
            'second_fraction':sizes[1]/SIDE**2,'part_coverage':float(cover)/max(area,1),
            'candidate_count':len(layers)}


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    data=land.Development.load(land.PREPARED)
    ids,slots,signature=land.signed_rows(data)
    names=[data.objects[i]['views'][int(j)] for i,j in zip(ids,slots)]
    assert len(names)==len(set(names))==2388
    rgb=data.rgb_cache()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    source=sam.ASSETS/'sam2.1_hiera_tiny.pt'
    assert sha256(source)==read_json(sam.ASSETS/'sources.json')['checkpoint_sha256']
    lock=OUTPUT/'protocol.json'
    protocol={'source':sha256(__file__),'rgb':read_json(data.root/'dataset.json')['cache_sha256']['rgb.npy'],
              'signed_rows':signature,'checkpoint':sha256(source),'n':len(names),
              'rgb_members':names,'train':1368,'development':1020,'test_images_read':0,
              'definition':'SAM mask, >=0.78 predicted quality, >=85% inside visible food, 2.2% visible area minimum; deduplicate >=68% containment'}
    if lock.exists():
        assert read_json(lock)==protocol
    else:
        atomic_json(lock,protocol)
    final=OUTPUT/'features.csv'
    if final.is_file() and (OUTPUT/'result.json').is_file():
        assert sha256(final)==read_json(OUTPUT/'result.json')['sha256']
        return
    parts=OUTPUT/'batches'
    parts.mkdir(exist_ok=True)
    _,predictor=sam.dependencies()
    records=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for start in range(0,len(names),64):
            file=parts/f'{start:04d}.csv'
            stop=min(len(names),start+64)
            if file.is_file():
                with file.open(encoding='utf8',newline='') as stream:
                    chunk=list(csv.DictReader(stream))
                assert [r['rgb_member'] for r in chunk]==names[start:stop]
            else:
                chunk=[]
                for index in range(start,stop):
                    i,j=ids[index],slots[index]
                    row={'rgb_member':names[index],'split':'train' if index<1368 else 'val'}
                    row.update(measures(rgb[data.view_indices[i,j]],predictor))
                    chunk.append(row)
                tmp=file.with_suffix('.tmp')
                save_csv(tmp,chunk)
                tmp.replace(file)
            records.extend(chunk)
            if stop%256==0 or stop==len(names):
                print('Verified single RGBs',stop,'/',len(names),flush=True)
    save_csv(final,records)
    atomic_json(OUTPUT/'result.json',{'protocol':sha256(lock),'sha256':sha256(final),'rows':len(records),
           'multiple':{f:sum(int(r[f])>=2 for r in records) for f in ('count','child_count','silhouette_count')}})


if __name__=='__main__':
    run()
