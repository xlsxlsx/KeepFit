"""Carve scan hulls with original RGB silhouettes, and test unseen-view reprojection."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay
from scipy.stats import qmc

from . import metafood3d_v2_dense_cloud_gaps as dense
from . import metafood3d_v2_projected_scale as ruler
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS


OUTPUT=ruler.OUTPUT.parent/'portionnet-registered-empty-space-v1'
SAMPLE=qmc.Sobol(3,scramble=True,seed=390).random_base2(15).astype(np.float32)
SLOTS=(0,4,7,10,13,16)
SIDE=48


def mask_details(mask):
    yy,xx=np.nonzero(mask)
    xy=np.column_stack((xx,yy))
    hull=ConvexHull(xy)
    image=Image.new('1',(mask.shape[1],mask.shape[0]))
    ImageDraw.Draw(image).polygon([tuple(p) for p in xy[hull.vertices].tolist()],fill=1)
    convex=np.asarray(image)
    filled=ndimage.binary_fill_holes(mask)
    area=convex.sum()
    return xy.min(0),xy.max(0),np.array([(convex.sum()-mask.sum())/area,
                            (filled.sum()-mask.sum())/area,(convex.sum()-filled.sum())/area],dtype=float)


def project(points,rotation,bend):
    c=points@rotation
    uv=c[:,:2]/(1-bend*c[:,2:])
    uv[:,1]*=-1
    return uv


def registered(uv,boundary,low,high):
    span=np.ptp(boundary,axis=0)
    zoom=span@(high-low)/(span@span)
    offset=(high+low)/2.-zoom*(boundary.min(0)+boundary.max(0))/2.
    return zoom*uv+offset


def smaller_grid(uv,low,high):
    xy=(uv-low)/(high-low).clip(min=1)*(SIDE-5)+2
    return np.rint(xy).astype(int).clip(0,SIDE-1)


def compare_reprojection(xx,yy,keep,observed):
    def splat(which):
        screen=np.zeros((SIDE,SIDE),bool)
        screen[yy[which],xx[which]]=True
        screen=ndimage.binary_closing(screen,structure=np.ones((3,3),bool))
        return ndimage.binary_dilation(screen,structure=np.ones((3,3),bool))
    def iou(a):
        return np.sum(a&observed)/max(1,np.sum(a|observed))
    return iou(splat(np.arange(len(xx)))),iou(splat(keep))


def carve(task):
    i,cloud,rgb,rot,bend=task
    center=cloud.mean(0)
    radius=np.linalg.norm(cloud-center,axis=1).max()
    points=((cloud-center)/radius).astype(np.float32)
    hull=ConvexHull(points)
    mesh_vertices=points[hull.vertices]
    probes=np.min(points,0)+SAMPLE*np.ptp(points,axis=0)
    probes=probes[Delaunay(mesh_vertices).find_simplex(probes)>=0]
    misses=[]
    measured=[]
    visible=[]
    check={}
    for s,image in enumerate(rgb):
        mask=image.max(2)>2
        low,high,gap=mask_details(mask)
        visible.append(gap)
        projected_surface=project(points,rot[s],bend[s])
        projected=registered(project(probes,rot[s],bend[s]),projected_surface,low,high)
        measured_xy=registered(projected_surface,projected_surface,low,high)
        # One pixel of contour tolerance covers bilinear resampling at the mask edge.
        inflated=ndimage.binary_dilation(mask,structure=np.ones((3,3),bool))
        def misses_mask(xy):
            pos=np.rint(xy).astype(int)
            outside=((pos<0)|(pos>=mask.shape[0])).any(1)
            x,y=pos.clip(0,mask.shape[0]-1).T
            return (~inflated[y,x])|outside
        misses.append(misses_mask(projected))
        measured.append(misses_mask(measured_xy))
        if s in SLOTS:
            x,y=smaller_grid(projected,low,high).T
            local=mask[low[1]:high[1]+1,low[0]:high[0]+1]
            observed=np.zeros((SIDE,SIDE),bool)
            observed[2:-2,2:-2]=np.array(Image.fromarray(local).resize((SIDE-4,SIDE-4),Image.Resampling.NEAREST))
            check[s]=(x,y,observed)
    misses=np.stack(misses)
    total=misses.sum(0)
    count_measured=np.sum(measured,axis=0)
    # Only carve space rejected by two independent silhouettes; also keep strict and relaxed controls.
    retained=[(total<=threshold).mean() for threshold in (0,1,3)]
    surface=[(count_measured<=threshold).mean() for threshold in (0,1,3)]
    reproj=np.array([compare_reprojection(x,y,(total-misses[s])<=1,obs) for s,(x,y,obs) in check.items()])
    return i,hull.volume*radius**3,retained,surface,reproj,visible,len(total)


def extract(data,phase):
    idx=read_json(data.root/'dataset.json')
    calibr=ruler.physical.pose.POSE
    calib=read_json(calibr)
    assert calib['dataset']==data.fingerprint
    rot=np.asarray(calib['rotation_columns_right_up_near'],np.float32)
    bend=np.array(calib['parallax'])
    rgb=data.rgb_cache()
    sample_ids=data.train if phase=='train' else data.val
    items=[]
    with ZipFile(idx['archive']) as z:
        entries={}
        for name in z.namelist():
            path=PurePosixPath(name)
            if len(path.parts)==7 and path.parts[:4]==(*dense.CLOUD_ROOT,'4096') and path.suffix=='.ply':
                key=tuple(k.casefold() for k in path.parts[4:6])
                if key in entries:
                    raise ValueError('Ambiguous scan identity')
                entries[key]=name
        for i in sample_ids:
            name=entries[tuple(k.casefold() for k in PurePosixPath(data.objects[i]['cloud_member']).parts[4:6])]
            items.append((int(i),dense.read_points(z,name,4096),name,z.getinfo(name).CRC))
    def iterator():
        # Advanced indexing loads only these twenty photos when a worker requests the job.
        for i,points,_,_ in items:
            yield i,points,rgb[data.view_indices[i]],rot,bend
    out=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for n,record in enumerate(pool.map(carve,iterator(),buffersize=6),1):
            out.append(record)
            if n%100==0:
                print('Carved',phase,n,flush=True)
    ids,hull,retained,surface,projected,visible,support=map(np.asarray,zip(*out,strict=True))
    np.testing.assert_array_equal(ids,sample_ids)
    OUTPUT.mkdir(exist_ok=True,parents=True)
    file=OUTPUT/(phase+'-geometry.npz')
    np.savez_compressed(file,ids=ids,hull=hull,retained=retained,surface=surface,reprojection=projected,
                       visible=visible,support=support)
    atomic_json(OUTPUT/(phase+'-geometry.json'),{'dataset':data.fingerprint,'sha256':sha256(file),
        'source_sha256':sha256(__file__),'camera_sha256':sha256(calibr),'raw_members':[[name,crc] for _,_,name,crc in items],
        'qmc_points_in_bounding_box':len(SAMPLE),'independent_left_out_slots':SLOTS,'historical_test_rows':0})
    print('Carved',phase,len(out),'median occupancy',np.median(retained,axis=0),
          'surface preserved',np.median(surface,axis=0),'reprojected IoU',projected.mean((0,1)),flush=True)


if __name__=='__main__':
    arg=ArgumentParser(description=__doc__)
    arg.add_argument('phase',choices=('train','dev'))
    extract(Development.load(PREPARED),arg.parse_args().phase)
