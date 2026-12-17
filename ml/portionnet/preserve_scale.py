"""Preserve source-coordinate scale without claiming verified physical units."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .common import atomic_json, fingerprint, sha256
from .geometry import separate_shape_scale, reconstruct_native, SCALE_FIELDS


def preserve(raw, reference, output):
    if output.exists():
        raise ValueError('Use a new output version; existing artifacts are not overwritten')
    data=json.loads(reference.read_text(encoding='utf-8'))
    expected=data['fingerprint']
    if fingerprint({k:v for k,v in data.items() if k!='fingerprint'})!=expected:
        raise ValueError('Dataset fingerprint mismatch')
    hashes={s:sha256(raw/f'{s}.h5') for s in ('train','test')}
    if hashes!=data['sources']:
        raise ValueError('Source H5 changed')
    rows, clouds, scales, centroids=[],[],[],[]
    max_reconstruction_error=0.0
    handles={s:h5py.File(raw/f'{s}.h5','r') for s in ('train','test')}
    try:
        for row in data['rows']:
            original=handles[row['source']]['data'][row['index']]
            normalized,scale,centroid=separate_shape_scale(original)
            # Prove the old shape-only loader remains bitwise unchanged.
            legacy=original.astype('float32')
            legacy-=legacy.mean(0)
            legacy/=np.linalg.norm(legacy,axis=1).max()
            if not np.array_equal(legacy,normalized):
                raise ValueError('Legacy shape preprocessing changed')
            restored=reconstruct_native(normalized,scale,centroid)
            error=float(np.abs(restored-original).max())
            np.testing.assert_allclose(restored,original,rtol=1e-5,atol=5e-8)
            max_reconstruction_error=max(max_reconstruction_error,error)
            clouds.append(normalized); scales.append(scale); centroids.append(centroid)
            rows.append({'object_id':row['object_id'],'split':row['split'],'source':row['source'],'index':row['index'],
                         **dict(zip(SCALE_FIELDS,map(float,scale))),
                         **{f'centroid_{axis}_native':float(value) for axis,value in zip('xyz',centroid)},
                         'unit_status':'unverified','point_array_sha256':hashlib.sha256(original.tobytes()).hexdigest()})
    finally:
        for f in handles.values(): f.close()
    all_scale=np.stack(scales)
    train=np.array([r['split']=='train' for r in rows])
    volume=np.asarray([r['targets'][0] for r in data['rows']])[train]
    bbox_volume=all_scale[train,1:].astype('float64').prod(1)
    unit_hypotheses={}
    for unit, factor in [('m',1.0),('cm',0.01),('mm',0.001)]:
        occupancy=volume/(bbox_volume*factor**3*1e6)
        unit_hypotheses[unit]={'training_only_volume_over_bbox_percentiles':np.percentile(occupancy,[0,25,50,75,100]).tolist(),
                               'ratio_above_1_count':int((occupancy>1).sum())}
    evidence={'schema_version':1,'data_fingerprint':expected,'source_hashes':hashes,
              'coordinate_unit':'unverified','physical_scale_consistency':'not proven by public H5 provenance',
              'scale_fields':SCALE_FIELDS,'centroid_role':'reconstruction only, excluded from scale model input',
              'count':len(rows),'max_reconstruction_error_native':max_reconstruction_error,
              'legacy_normalized_points_bitwise_equal':True,
              'training_only_radius_percentiles':np.percentile(all_scale[train,0],[0,25,50,75,100]).tolist(),
              'training_only_bbox_log_volume_correlation':float(np.corrcoef(np.log(bbox_volume),np.log(volume))[0,1]),
              'unit_hypotheses_not_calibration':unit_hypotheses,
              'notes':['Unit hypotheses compare training labels only; not a proof of coordinate units.',
                       'No target-derived feature, fitted scale correction, or new train/val/test split.',
                       'Test coordinates preserved and round-trip checked without consulting test volume labels.',
                       'Normalized clouds plus radius and centroid reconstruct source XYZ within float tolerance.']}
    output.mkdir(parents=True)
    np.savez_compressed(output/'shape-and-scale.npz',normalized_points=np.stack(clouds),
                        scale_native=all_scale,centroid_native=np.stack(centroids))
    with (output/'scales.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    evidence['artifacts']={name:sha256(output/name) for name in ('shape-and-scale.npz','scales.csv')}
    atomic_json(output/'manifest.json',evidence)
    print(json.dumps(evidence))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    p.add_argument('--reference',type=Path,default=Path('models/portionnet/runs/mfp3d-controlled-long50-v1/dataset.json'))
    p.add_argument('--output',type=Path,default=Path('data/prepared/mfp3d-native-scale-v1'))
    a=p.parse_args();preserve(a.raw,a.reference,a.output)
