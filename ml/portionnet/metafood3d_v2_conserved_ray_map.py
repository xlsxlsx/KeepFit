"""Redistribute a one-photo hull estimate over cells and verify its sum for 1, 2, 4 and 8 parts."""

import numpy as np

from . import metafood3d_v2_registered_ray_readout as rays
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics


OUTPUT=rays.OUTPUT.parent/'portionnet-conserved-ray-map-v1'


def calibrated(field,desired):
    span=field[...,0].astype(np.float64)
    effective=field[...,1].astype(np.float64)
    gain=desired/effective.mean((1,2)).clip(.001)
    plain=span*gain[:,None,None],effective*gain[:,None,None]
    # Preserve the ratio between projected thickness and volume thickness for every supported cell.
    ratio=np.divide(effective,span,out=np.ones_like(span),where=span>.01).clip(.65,1.45)
    active=span>.005
    cap=(ratio*active).mean((1,2))
    target=np.minimum(desired,cap)
    low=np.zeros(len(span))
    high=np.full(len(span),300.)
    for _ in range(30):
        middle=(low+high)/2
        total=(np.minimum(1.,span*middle[:,None,None])*ratio*active).mean((1,2))
        below=total<target
        low=np.where(below,middle,low)
        high=np.where(below,high,middle)
    bounded=np.minimum(1.,span*high[:,None,None])*active
    return {'raw':(span,effective),'conserved':plain,'bounded':(bounded,bounded*ratio)},gain,cap


def run():
    phys=rays.ruler.physical
    data=Development.load(PREPARED)
    pose=phys.pose.load(data)
    rgb,outline,_=phys.visible.visual.rgb_inputs(data)
    depth,_=phys.visible.visual.checked_moge(phys.visible.DENSE,data,phys.visible.WEIGHT_SHA256)
    assets=rgb[0],outline,depth,pose['ids'],pose['slots'],rays.ruler.scans(data,data.train)
    with rays.checked('train',data) as z:
        np.testing.assert_array_equal(z['ids'],data.train)
        stats=rays.statistics(data,z['photos'],z['targets'],outline)
    with rays.checked('dev',data) as z:
        np.testing.assert_array_equal(z['ids'],data.val)
        photo=z['photos']
    fields=rays.apply(data,stats,data.train,photo,outline[data.val],np.tile(np.arange(VIEWS),(len(data.val),1)))
    h,base,geometry=rays.ruler.forecast(data,assets,data.train,data.val,pose['dev'])
    gross=3*geometry['native_diameter']+geometry['shape']
    area=2*geometry['native_diameter']
    height=geometry['thickness']
    desired=np.exp(gross-area-height)
    field,gain,limit=calibrated(fields['local-rgb'],desired)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    counts={}
    for key,(span,effective) in field.items():
        shell_per_cell=effective*np.exp(area+height)[:,None,None]/(rays.maps.GRID**2)
        errors=[]
        full=shell_per_cell.sum((1,2))
        for k in (1,2,4,8):
            totals=shell_per_cell.reshape(len(h),rays.maps.GRID,k,-1).sum((1,3)).sum(1)
            errors.append(float(np.max(abs(totals/full-1))))
        counts[key]={'split_sum_relative_discrepancy_max_for_1_2_4_8':errors,
                     'mean_shell_difference_from_whole_pct':float(100*np.mean(abs(full/np.exp(gross)-1))),
                     'predicted_map_exceeds_own_whole_depth_images':int((span.max((1,2))>1.000001).sum()),
                     'geometric_metrics':metrics(data,(full[:,None]*np.exp(geometry['fill'])).reshape(-1,VIEWS,2),data.val)}
    selected=field['conserved']
    archive=OUTPUT/'single-photo-thickness-and-volume.npz'
    shape=(len(data.val),VIEWS,rays.maps.GRID,rays.maps.GRID)
    np.savez_compressed(archive,ids=data.val,depth_native=(selected[0]*np.exp(height)[:,None,None]).reshape(shape).astype('f'),
        cell_scan_hull_volume_native_cubed=(selected[1]*np.exp(area+height)[:,None,None]/(rays.maps.GRID**2)).reshape(shape).astype('f'),
        total_hull_native_cubed=np.exp(gross).reshape(-1,VIEWS))
    with np.load(archive) as z:
        np.testing.assert_allclose(z['cell_scan_hull_volume_native_cubed'].sum((2,3)),z['total_hull_native_cubed'],rtol=2.e-6,atol=0.)
    # Development geometry is loaded only for evaluation after producing the single-photo outputs.
    with rays.checked('dev',data) as z:
        truth=z['targets'][:,:,0].reshape(-1,rays.maps.GRID,rays.maps.GRID)
    real,volume=rays.ruler.scans(data,data.val)
    depth_ratio=np.exp(height-real[:,:,2].ravel())[:,None,None]
    support=truth>0
    per_food={}
    for key,(span,effective) in field.items():
        local=(abs(span*depth_ratio-truth)*support).sum((1,2))/support.sum((1,2))
        per_food[key]=local.reshape(-1,VIEWS).mean(1)*100
        counts[key]['absolute_local_error_as_pct_of_true_total_thickness']=float(per_food[key].mean())
        total=np.log(effective.mean((1,2)))+area+height
        counts[key]['hull_volume_median_relative_error_pct']=float(100*np.median(abs(np.expm1(total-np.repeat(volume,VIEWS)))))
    paired=per_food['conserved']-per_food['raw']
    sample=np.random.default_rng(31).integers(len(data.val),size=(12000,len(data.val)))
    np.testing.assert_allclose(counts['conserved']['geometric_metrics']['selection_score'],
        metrics(data,base['full'].reshape(-1,VIEWS,2),data.val)['selection_score'],rtol=2.e-6)
    atomic_json(OUTPUT/'results.json',{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'map_lock_sha256':sha256(rays.OUTPUT/'training-lock.json'),
        'map_sha256':sha256(archive),'methods':counts,'mean_change_local_pp':float(paired.mean()),
        'local_delta_ci95_pp':np.quantile(paired[sample].mean(1),[.025,.975]).tolist(),
        'conserved_gain_p10_median_p90':np.quantile(gain,[.1,.5,.9]).tolist(),'infeasible_with_local_unit_cap':int((desired>limit).sum()),
        'first_stage_foods':len(data.train),'held_foods':len(data.val),'images':len(h),'historical_test_evaluations':0})
    print('Conserved ray maps',counts,'infeasible',int((desired>limit).sum()),flush=True)


if __name__=='__main__':
    run()
