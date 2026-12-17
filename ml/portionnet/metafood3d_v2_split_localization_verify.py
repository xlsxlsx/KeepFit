"""Independently verify projected volume shares by sampling native convex hulls in three dimensions."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import qmc

from . import metafood3d_v2_single_pose_probability as pose
from . import metafood3d_v2_split_localization as split
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def sample_hull(points, uniforms):
    hull = ConvexHull(points)
    center = points[hull.vertices].mean(0)
    vertices = points[hull.simplices]
    volumes = np.abs(np.linalg.det(vertices-center)) / 6.
    np.testing.assert_allclose(volumes.sum(), hull.volume, rtol=1e-8)
    cumulative = np.cumsum(volumes / volumes.sum())
    simplex = np.searchsorted(cumulative, uniforms[:, 0]).clip(max=len(vertices)-1)
    cuts = np.sort(uniforms[:, 1:], axis=1)
    bary = np.diff(cuts, axis=1, prepend=0., append=1.)
    return center*bary[:, :1] + np.einsum('ns,nsc->nc', bary[:, 1:], vertices[simplex])


def histograms(points, sample, rotations, perspective):
    bins = 256
    result = np.empty((VIEWS, 2, bins))
    for i,(rotation,p) in enumerate(zip(rotations, perspective, strict=True)):
        cam = points @ rotation
        screen = cam[:, :2] / (1-p*cam[:, 2:])
        cam_draw = sample @ rotation
        drawn = cam_draw[:, :2] / (1-p*cam_draw[:, 2:])
        positions = (drawn-screen.min(0)) / np.ptp(screen,axis=0)
        if positions.min() < -1.e-7 or positions.max() > 1.+1.e-7:
            raise ValueError('Native samples projected outside the scan bounds.')
        positions[:,1] = 1.-positions[:,1]
        index = (bins*positions).astype(int).clip(0,bins-1)
        for axis in (0,1):
            result[i,axis] = np.bincount(index[:,axis],minlength=bins)/len(sample)
    return result


def compare(data, reference, area, z, seed):
    records = {}
    for rule in ('width', 'visible-area'):
        for k in split.COUNTS:
            detail = []
            for j,(name,axis) in enumerate(split.AXES.items()):
                # The predicted 16x16 cells define the same physical cuts; only the
                # reference uses the much finer RGB-coordinate histogram here.
                cols = area.sum(axis=axis)
                bins = reference.shape[-1]
                up = np.repeat(cols, bins//cols.shape[-1], axis=-1)
                bounds = split.regions(up,k,rule=='visible-area')
                truth = split.share(reference[:,:,j],bounds)
                key=f'{rule}_{k}_{name}'
                projected=z[key+'_scan']
                pred=z[key+'_thickness']
                flat=z[key+'_visible-area']
                losses=[50*abs(v-truth).sum(-1) for v in (projected,pred,flat)]
                detail.append(np.stack(losses,-1).mean(1))
            err=np.mean(detail,axis=0)
            delta=err[:,1]-err[:,2]
            rng=np.random.default_rng(1426)
            boot=rng.integers(len(data.val),size=(12000,len(data.val)))
            records[f'{rule}_{k}']={'coarse_grid_reference_tv_pp':float(err[:,0].mean()),
                                    'thickness_tv_pp':float(err[:,1].mean()),'visible_area_tv_pp':float(err[:,2].mean()),
                                    'thickness_minus_area':split.paired_interval(delta,boot),'sobol_seed':seed}
    return records


def run():
    data=Development.load(PREPARED)
    _,_,area,_=split.source(data)
    scan=data.root/'geometry.npz'
    if sha256(scan)!= read_json(data.root/'dataset.json')['cache_sha256'][scan.name]:
        raise ValueError('The native point cloud archive changed.')
    poses=read_json(pose.POSE)
    if sha256(pose.POSE)!=read_json(split.SCAN/'maps.json')['pose_sha256']:
        raise ValueError('Render pose registration changed.')
    rotations=np.array(poses['rotation_columns_right_up_near'])
    perspective=np.array(poses['parallax'])
    with np.load(scan) as z:
        scans=z['points'][data.view_indices[data.val,0]//VIEWS].astype(float)
    src=split.OUTPUT/'regional-shares.npz'
    if sha256(src)!=read_json(split.OUTPUT/'results.json')['archive_sha256']:
        raise ValueError('Original split shares changed.')
    summaries=[]
    for seed in (72,140):
        uniforms=qmc.Sobol(4,scramble=True,seed=seed).random_base2(15)
        hist=np.stack([histograms(points,sample_hull(points,uniforms),rotations,perspective) for points in scans])
        with np.load(src) as archive:
            summaries.append(compare(data,hist,area,archive,seed))
        print('Independent projected solid',seed,summaries[-1]['width_8'],flush=True)
    atomic_json(split.OUTPUT/'independent-geometry.json',{'code_sha256':sha256(__file__),'inputs_sha256':[sha256(src),sha256(scan),sha256(pose.POSE)],
                'points_per_solid_per_replica':len(uniforms),'screen_bins_per_axis':hist.shape[-1],'replicas':summaries,
                'reference':'Uniform native volume via tetrahedra; project sampled 3-D points directly, independent of ray integration.',
                'development_foods':len(data.val),'historical_test_objects':0})


if __name__=='__main__':
    run()
