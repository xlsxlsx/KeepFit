"""Recover each selected-size SAM proposal's native-resolution area without changing the frozen detector."""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import ecustfd_opposite_view_readout as opposite
from .common import atomic_json, read_json, sha256


OUT = Path('research/portionnet/ecustfd-native-outline-readout-v1')
objects = opposite.outline.objects


def areas(image, predictor):
    h,w = image.shape[:2]
    grid = objects.GRID
    predictor.set_image(image)
    positions = (np.arange(6) + .5)/6
    samples = np.float32([[int(x*w),int(y*h)] for y in positions for x in positions])
    chosen = {}
    for pts in np.array_split(samples,3):
        masks,scores,_ = predictor.predict(pts[:,None,:],np.ones((len(pts),1),np.int32),multimask_output=True)
        for raw,score in zip(masks.reshape(-1,h,w),scores.ravel(),strict=True):
            if score < .68:
                continue
            coarse = cv2.resize(raw.astype('f4'),(grid,grid),interpolation=cv2.INTER_AREA).ravel()>.5
            if not 5<=coarse.sum()<=.70*grid**2:
                continue
            key = np.packbits(coarse).tobytes().hex()
            if key not in chosen or score>chosen[key][0]:
                chosen[key] = [float(score),int(np.count_nonzero(raw))]
    return chosen


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    known,held,pixels,_=opposite.ruler.data.load(fold_pool=True)
    original=read_json(objects.OUTPUT/'rgb-proposals.json')
    assert original['plan']['names']==[r['path'] for r in known+held]
    pairs,more=opposite.images_and_rows(read_json(opposite.OUT/'protocol.json')['views'])
    new=read_json(opposite.OUT/'rgb-proposals.json')
    assert new['plan']['names']==[r['path'] for r in pairs]
    pixels.update(more)
    targets=list(zip(known,original['masks'][:len(known)],original['plan']['blobs'][:len(known)],strict=True))
    targets+=list(zip(pairs,new['masks'],new['plan']['blobs'],strict=True))
    OUT.mkdir(parents=True,exist_ok=True)
    _, predictor=objects.sam.dependencies()
    result={}
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        for i,(r,expected,blob) in enumerate(targets):
            name=r['path']
            assert opposite.ext.release.git_hash(pixels[name])==blob
            rgb=cv2.imdecode(np.frombuffer(pixels[name],'u1'),cv2.IMREAD_COLOR)[:,:,::-1].copy()
            native=areas(rgb,predictor)
            assert native.keys()==expected.keys(), name
            assert all(native[k][0]==q for k,q in expected.items()),name
            result[name]={k:a for k,(_,a) in native.items()}
            if (i+1)%40==0:
                print('Native areas matched to cached regions',i+1,'/',len(targets),flush=True)
    atomic_json(OUT/'native-areas.json',{'source':sha256(__file__),'old_regions':sha256(objects.OUTPUT/'rgb-proposals.json'),
                'new_regions':sha256(opposite.OUT/'rgb-proposals.json'),'grid':objects.GRID,'areas_px':result})
    print('Exactly reproduced frozen proposals on',len(result),'photos',flush=True)


if __name__=='__main__':
    run()
