"""Prepare an outcome-independent, date-grouped pilot from official training IDs."""
import csv
import hashlib
import json
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from .common import atomic_json,fingerprint,sha256
from .nutrition5k_access import ROOT,BASE,fetch

OUT=Path('data/prepared/nutrition5k-pilot-v1')


def parse_row(row):
    if len(row)<13 or (len(row)-6)%7:raise ValueError('Expected six dish fields plus groups of seven ingredient fields')
    totals=np.asarray(row[1:6],dtype=float)
    values=np.asarray([[float(x) for x in row[i+2:i+7]] for i in range(6,len(row),7)])
    # Ingredient order mass, calories, fat, carb, protein; total order calories,mass,fat,carb,protein.
    summed=values.sum(0)[[1,0,2,3,4]]
    flags=[]
    if not np.isfinite(totals).all() or not np.isfinite(values).all() or np.any(totals<0) or np.any(values<0):flags.append('invalid_numeric')
    if np.any(np.abs(summed-totals)>np.maximum(1.,.02*np.maximum(np.abs(totals),np.abs(summed)))):flags.append('ingredient_total_disagreement')
    if totals[0]<=0 or totals[1]<=0:flags.append('nonpositive_energy_or_mass')
    return {'dish_id':row[0],'targets':totals.tolist(),'ingredient_sums':summed.tolist(),'flags':flags,
        'ingredient_ids':[row[i] for i in range(6,len(row),7)]}


def order_key(token):return hashlib.sha256(('keepfit-n5k-pilot-v1:'+token).encode()).hexdigest()


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    fetch(BASE+'nutrition5k_dataset/metadata/ingredients_metadata.csv',ROOT/'ingredients_metadata.csv')
    train=set((ROOT/'depth_train_ids.txt').read_text().split());test=set((ROOT/'depth_test_ids.txt').read_text().split());assert not train&test
    records=[];invalid=[]
    for cafe in (1,2):
        with (ROOT/f'dish_metadata_cafe{cafe}.csv').open(newline='') as f:
            for row in csv.reader(f):
                r=parse_row(row);r['cafe']=cafe
                if r['flags']:invalid.append({'dish_id':r['dish_id'],'flags':r['flags'],'cafe':cafe})
                # Pilot keeps cafe1, consistent with the official dish_ids README.
                if cafe==1 and row[0] in train and not r['flags']:
                    r['date_group']=datetime.fromtimestamp(int(row[0].split('_')[1]),timezone.utc).date().isoformat()
                    records.append(r)
    assert len({r['dish_id'] for r in records})==len(records)
    days=sorted({r['date_group'] for r in records},key=order_key)[:12];assert len(days)==12
    rows=[]
    for i,day in enumerate(days):
        candidates=sorted([r for r in records if r['date_group']==day],key=lambda r:order_key(r['dish_id']))[:10]
        assert len(candidates)>=3
        for r in candidates:rows.append({**r,'split':'train' if i<9 else 'val','official_split':'depth_train'})
    data={'profile':'nutrition5k-cafe1-date-group-pilot-v1','rows':rows,
        'targets':['energy_kcal','mass_g','fat_g','carb_g','protein_g'],
        'units':'raw depth / 10000 = meters per official README; not physical food volume',
        'grouping_limit':'UTC capture day is a conservative proxy; physical plate identity unavailable in downloaded metadata',
        'sources':{p.name:sha256(p) for p in [ROOT/f'dish_metadata_cafe{i}.csv' for i in (1,2)]+[ROOT/'depth_train_ids.txt',ROOT/'depth_test_ids.txt',ROOT/'official_README.md']}}
    data['fingerprint']=fingerprint(data)
    if (OUT/'dataset.json').exists():assert json.loads((OUT/'dataset.json').read_text())==data
    else:atomic_json(OUT/'dataset.json',data)
    atomic_json(OUT/'metadata-audit.json',{'eligible_cafe1_depth_train':len(records),'flagged_rows':invalid,
        'selected':len(rows),'train':sum(r['split']=='train' for r in rows),'val':sum(r['split']=='val' for r in rows),
        'official_test_selected':0,'selection':'fixed SHA256 date and ID order, no model predictions'})
    def download(row):
        results=[]
        for name in ('rgb.png','depth_raw.png'):
            rel=f"nutrition5k_dataset/imagery/realsense_overhead/{row['dish_id']}/{name}"
            results.append(fetch(BASE+rel,ROOT/'imagery'/row['dish_id']/name))
        return results
    downloaded=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(download,rows),1):
            downloaded.extend(result)
            if i%10==0:print(f'Downloaded {i}/{len(rows)} RGB-D pairs',flush=True)
    audits=[];descriptors=[]
    for row in rows:
        folder=ROOT/'imagery'/row['dish_id']
        with Image.open(folder/'rgb.png') as im:rgb=np.asarray(im.convert('RGB'));rgbshape=list(rgb.shape)
        with Image.open(folder/'depth_raw.png') as im:d=np.asarray(im);depthshape=list(d.shape)
        assert d.ndim==2 and d.dtype==np.uint16 and d.max()>0
        # Actual files exceed README's stated 4000 cap. Preserve them; do not clip.
        # Mask zero and saturated uint16 code as a conservative quality convention.
        valid=(d>0)&(d<65535);meters=np.where(valid,d,0).astype(np.float32)/10000
        # Coarse 2D depth descriptor; no unverified intrinsics or RGB pixel alignment assumed.
        value=np.asarray(Image.fromarray(meters/.4).resize((8,8),Image.Resampling.BOX)).flatten()
        mask=np.asarray(Image.fromarray(valid.astype(np.float32)).resize((8,8),Image.Resampling.BOX)).flatten()
        descriptors.append(np.concatenate((value,mask)))
        audits.append({'dish_id':row['dish_id'],'rgb_shape':rgbshape,'depth_shape':depthshape,
            'depth_min_nonzero_m':float(meters[valid].min()),'depth_max_m':float(meters.max()),'valid_fraction':float(valid.mean()),
            'raw_max':int(d.max()),'above_readme_4000_fraction':float((d>4000).mean()),'saturated_fraction':float((d==65535).mean()),
            'rgb_sha256':sha256(folder/'rgb.png'),'depth_sha256':sha256(folder/'depth_raw.png')})
    assert not {r['date_group'] for r in rows if r['split']=='train'}&{r['date_group'] for r in rows if r['split']=='val'}
    assert not {r['dish_id'] for r in rows}&test
    np.save(OUT/'depth-descriptors.npy',np.asarray(descriptors,dtype=np.float32),allow_pickle=False)
    atomic_json(OUT/'download-manifest.json',downloaded);atomic_json(OUT/'image-depth-audit.json',audits)
    atomic_json(OUT/'verification.json',{'status':'passed','pairs':len(rows),'official_test_selected':0,'date_group_overlap':0,
        'data_fingerprint':data['fingerprint'],'download_bytes':sum(v['bytes'] for v in downloaded)})
    print(json.dumps({'pairs':len(rows),'groups':days,'train':sum(r['split']=='train' for r in rows),'val':sum(r['split']=='val' for r in rows)}),flush=True)


if __name__=='__main__':prepare()
