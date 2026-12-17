"""Project original native scan hulls into their corresponding RGBs and trace the full depth span."""

import numpy as np
from scipy.spatial import ConvexHull
import torch
from torch.nn import functional as F

from . import metafood3d_v2_single_pose_probability as pose
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_under30 import Development,PREPARED


OUTPUT=pose.OUTPUT.parent/'portionnet-registered-ray-maps-v1'
GRID=16


def images(raw):
    images=torch.as_tensor(raw,device='cuda').permute(0,3,1,2).float()
    fg=images.amax(1)>2
    windows=[]
    for mask in fg:
        yy,xx=torch.where(mask)
        windows.append(torch.stack((xx.min(),yy.min(),xx.max()+1,yy.max()+1)))
    windows=torch.stack(windows)
    t=(torch.arange(GRID*4,device='cuda')+.5)/(GRID*4)
    x=windows[:,0,None]+t*(windows[:,2]-windows[:,0])[:,None]
    y=windows[:,1,None]+t*(windows[:,3]-windows[:,1])[:,None]
    grid=torch.stack(torch.broadcast_tensors(x[:,None,:]-0*y[:,:,None],y[:,:,None]-0*x[:,None,:]),-1)
    # Input coordinates above are distances from the outer pixel boundary, as required by align_corners=False.
    grid=grid*2/images.shape[-1]-1
    values=F.grid_sample(torch.cat((fg[:,None],images/255),1),grid,align_corners=False)
    avg=F.avg_pool2d(values,4)
    color=avg[:,1:]/avg[:,:1].clamp_min(.04)
    return torch.cat((avg[:,:1],color.clamp(0.,1.)),1).cpu().numpy()


@torch.inference_mode()
def project(points,rot,parallax,coords):
    hull=ConvexHull(points)
    cloud=torch.as_tensor(points,device='cuda')
    cam=cloud[None]@rot
    xy=cam[:,:,:2]/(1-parallax*cam[:,:,2:])
    low,high=xy.amin(1),xy.amax(1)
    n=torch.as_tensor(hull.equations[:,:3].astype('f'),device='cuda')[None]@rot
    b=torch.as_tensor(hull.equations[:,3].astype('f'),device='cuda')
    uv=low[:,None]+coords[None]*(high-low)[:,None]
    planar=uv@n[:,:,:2].transpose(1,2)
    slope=n[:,None,:,2]-parallax*planar
    cuts=-(planar+b)/torch.where(abs(slope)>1.e-8,slope,torch.ones_like(slope))
    entry=torch.where(slope< -1.e-8,cuts,-torch.inf).amax(2)
    exit=torch.where(slope>1.e-8,cuts,torch.inf).amin(2)
    valid=(exit>entry)&torch.isfinite(entry)&torch.isfinite(exit)&~((abs(slope)<=1.e-8)&(planar+b>0)).any(2)
    lo=torch.where(valid,entry,0.)
    hi=torch.where(valid,exit,0.)
    p=parallax[:,0]
    # Native volume element for this perspective projection is (1 - p*z)^2 du dv dz.
    effective=(hi-lo)*(1-p*(hi+lo)+(p*p/3)*(hi*hi+hi*lo+lo*lo))
    depth=cam[:,:,2].amax(1)-cam[:,:,2].amin(1)
    maps=torch.stack(((hi-lo)/depth[:,None],effective/depth[:,None]),1)
    integrated=(high-low).prod(1)*effective.mean(1)
    return maps.reshape(-1,2,GRID,GRID).cpu().numpy(),(integrated/hull.volume).cpu().numpy()


def run():
    torch.set_num_threads(2)
    data=Development.load(PREPARED)
    raw=data.rgb_cache()
    src=data.root/'geometry.npz'
    if sha256(src)!=read_json(data.root/'dataset.json')['cache_sha256'][src.name]:
        raise ValueError('The source scan changed.')
    with np.load(src) as z:
        xyz=z['points'][data.view_indices[:,0]//20].astype('f')
    receipt=read_json(pose.POSE)
    rot=torch.tensor(receipt['rotation_columns_right_up_near'],dtype=torch.float32,device='cuda')
    p=torch.tensor(receipt['parallax'],dtype=torch.float32,device='cuda')[:,None,None]
    center=(torch.arange(GRID,device='cuda')+.5)/GRID
    yy,xx=torch.meshgrid(center,center,indexing='ij')
    coords=torch.stack((xx.flatten(),1-yy.flatten()),1)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    files={}
    for name,ids in [('train',data.train),('dev',data.val)]:
        target,masks,integrals=[],[],[]
        for i in ids:
            out,ratio=project(xyz[i],rot,p,coords)
            target.append(out)
            masks.append(images(raw[data.view_indices[i]]))
            integrals.append(ratio)
        path=OUTPUT/(name+'-maps.npz')
        np.savez_compressed(path,ids=ids,targets=np.asarray(target,dtype='f2'),photos=np.asarray(masks,dtype='f2'),integrals=np.array(integrals))
        files[name]=sha256(path)
        print('Registered ray profiles',name,len(ids),'foods, grid integration median relative error',np.median(abs(np.array(integrals)-1)),flush=True)
    atomic_json(OUTPUT/'maps.json',{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'pose_sha256':sha256(pose.POSE),
                'scan_sha256':sha256(src),'files':files,'grid':GRID,'calibration_foods':len(receipt['fit_ids']),
                'separate_held_truth_file':True,'historical_test_scans_or_photos':0})


if __name__=='__main__':
    run()
