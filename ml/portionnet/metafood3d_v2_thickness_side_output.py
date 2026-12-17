"""Attach single-photo geometric measurements while preserving both established quantity outputs."""

import csv
import numpy as np

from . import metafood3d_v2_projected_scale as model
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics


def run():
    data=Development.load(PREPARED)
    bg=model.physical.pose.load(data)
    rgb,outline,_=model.physical.visible.visual.rgb_inputs(data)
    depth,_=model.physical.visible.visual.checked_moge(model.physical.visible.DENSE,data,model.physical.visible.WEIGHT_SHA256)
    assets=rgb[0],outline,depth,bg['ids'],bg['slots'],model.scans(data,data.train)
    h,_,d=model.forecast(data,assets,data.train,data.val,bg['dev'])
    np.testing.assert_array_equal(bg['ids'][h],np.repeat(data.val,VIEWS))
    np.testing.assert_array_equal(bg['slots'][h],np.tile(np.arange(VIEWS),len(data.val)))
    native_width,native_depth=(np.exp(d[k]) for k in ('native_diameter','thickness'))
    original=model.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    expected=read_json(model.physical.parent.caption.OUTPUT/'results.json')['results']['locked']
    if sha256(original)!=expected['ledger_sha256']:
        raise ValueError('Primary ledger changed.')
    with original.open(encoding='utf-8',newline='') as f:
        primary=list(csv.DictReader(f))
    rows=[]
    for i,(idx,slot) in enumerate(zip(bg['ids'][h],bg['slots'][h],strict=True)):
        previous=primary[i]
        if previous['rgb_member']!=data.objects[idx]['views'][slot]:
            raise ValueError('RGB photo identity mismatch.')
        # Include only identifiers and predictions in this side output.
        rows.append({**{k:previous[k] for k in ('object_id','rgb_member','volume_ml','energy_kcal')},
                     'projected_length_scan_units':native_width[i],'view_depth_scan_units':native_depth[i],
                     'view_depth_over_projected_length':native_depth[i]/native_width[i]})
    path=model.OUTPUT/'single-photo-with-thickness.csv'
    save_csv(path,rows)
    with path.open(encoding='utf-8',newline='') as f:
        stored=list(csv.DictReader(f))
    if any(a[k]!=b[k] for a,b in zip(primary,stored,strict=True) for k in ('object_id','rgb_member','volume_ml','energy_kcal')):
        raise ValueError('Attaching depth changed a frozen quantity or row identity.')
    prediction=np.array([[r['volume_ml'],r['energy_kcal']] for r in stored],np.float64).reshape(len(data.val),VIEWS,2)
    actual=metrics(data,prediction,data.val)
    np.testing.assert_allclose(actual['selection_score'],expected['metrics']['selection_score'],rtol=0,atol=1.e-12)
    atomic_json(model.OUTPUT/'side-output-verification.json',{'code_sha256':sha256(__file__),'reference_sha256':sha256(original),
        'training_lock_sha256':sha256(model.OUTPUT/'training-lock.json'),'ledger_sha256':sha256(path),'validated_rows':len(stored),
        'unchanged_text_fields':['object_id','rgb_member','volume_ml','energy_kcal'],'metrics':actual,
        'depth_definition':'LOS extent along the camera viewing axis in the source scan coordinate units; no centimetre conversion.',
        'historical_test_evaluations':0})
    print('Verified',len(stored),'single photos with unchanged energy and volume.',actual['selection_score'],flush=True)


if __name__=='__main__':
    run()
