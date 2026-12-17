"""Read-only label audit, coverage queue, baseline pin, and collection templates."""
import csv
import json
from pathlib import Path,PurePosixPath
import h5py
import numpy as np
from .common import atomic_json,sha256
from .compare_subset import save_csv

ROOT=Path('research/portionnet/data-readiness-20261117')
PARENT=Path('models/portionnet/runs/mfp3d-stability-study-v1')


def csv_write(path,fields,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    data=json.loads((PARENT/'dataset-split42.json').read_text());raw=Path('data/raw/metafood3d-mfp3d/train.h5')
    before=sha256(raw);assert before==data['train_source_sha256']
    pinned=[]
    for seed in (7,13,2023):
        folder=PARENT/f'split42-lower_cls-seed{seed}'
        pinned.append({'seed':seed,'files':{str(p):sha256(p) for p in (folder/'best.pt',folder/'summary.json',folder/'history.json')}})
    pin={'status':'retained','architecture':'SmallHeadNet; frozen ViT+ResNet; direct energy',
        'loss':'0.25 CE + 0.1 log regression','selection':'historical per-seed validation best; no new selection',
        'data_fingerprint':data['fingerprint'],'feature_sha256':sha256(PARENT/'development-rgb-features.npy'),
        'seeds':pinned,'application_model_replaced':False}
    pin_path=ROOT/'baseline-pin.json'
    if pin_path.exists():assert json.loads(pin_path.read_text())==pin,'Retained baseline changed; investigate before creating a new pin'
    else:atomic_json(pin_path,pin)
    objects=[]
    with h5py.File(raw,'r') as h:
        schema={'file_attributes':{k:repr(v) for k,v in h.attrs.items()},
            'fields':{k:{'shape':list(h[k].shape),'attributes':{n:repr(v) for n,v in h[k].attrs.items()}} for k in h.keys()}}
        for idx,path in enumerate(h['image_path'][:]):
            parts=PurePosixPath(path.decode() if isinstance(path,bytes) else str(path)).parts
            values={key:float(h[key][idx]) for key in ('volume','energy','weight','protein','fat','carb')}
            v={key:value if np.isfinite(value) else None for key,value in values.items()};flags=[]
            if v['volume'] is None or v['volume']<=0:flags.append('nonpositive_or_missing_volume')
            if v['weight'] is None or v['weight']<=0:flags.append('missing_or_nonpositive_weight')
            for key in ('energy','protein','fat','carb'):
                if v[key] is None or v[key]<0:flags.append('invalid_'+key)
            macro=4*v['protein']+9*v['fat']+4*v['carb'] if all(v[k] is not None for k in ('protein','fat','carb')) else None
            residual=v['energy']-macro if macro is not None and v['energy'] is not None else None
            if residual is not None and abs(residual)>max(20,.2*max(abs(v['energy']),abs(macro))):flags.append('macro_energy_review_only')
            objects.append({'h5_index':idx,'object_id':'/'.join(parts[-4:-2]),'path_class':parts[-4],**v,
                'derived_energy_kcal_per100g':100*v['energy']/v['weight'] if v['energy'] is not None and v['weight'] is not None and v['weight']>0 else None,
                'approx_449_kcal':macro,'energy_minus_449_kcal':residual,'review_flags':';'.join(flags),
                'food_code':'','food_code_status':'not_in_h5','nutrition_provenance':'paper_level_only; object_mapping_unverified',
                'volume_definition_status':'unverified','coordinate_unit_status':'unverified','review_status':'pending'})
    save_csv(ROOT/'label-ledger.csv',objects);atomic_json(ROOT/'h5-schema.json',schema)
    with Path('models/portionnet/diagnostics/development-support-v1/object-support.csv').open(encoding='utf-8',newline='') as f:support=list(csv.DictReader(f))
    coverage=[]
    for name in sorted({r['class_name'] for r in data['rows']}):
        dev=[r for r in data['rows'] if r['class_name']==name];observations=[r for r in support if r['class_name']==name]
        volume=[r['targets'][0] for r in dev];energy=[r['targets'][1] for r in dev]
        outside=sum(r['same_class_energy_in_range']=='False' or r['same_class_volume_in_range']=='False' for r in observations)
        coverage.append({'path_class':name,'development_objects':len(dev),'split42_train':sum(r['split']=='train' for r in dev),
            'split42_val':sum(r['split']=='val' for r in dev),'volume_min_ml':min(volume),'volume_max_ml':max(volume),
            'energy_min_kcal':min(energy),'energy_max_kcal':max(energy),'validation_events_3_splits':len(observations),
            'distinct_validation_objects':len({r['object_id'] for r in observations}),'outside_same_class_train_range_events':outside,
            'mean_energy_abs_error_events':float(np.mean([float(r['energy_mean_individual_abs_error']) for r in observations])) if observations else None,
            'gap':'no validation coverage' if not observations else 'sparse class / portion coverage; confirm recipe and container',
            'supplement_status':'planned_not_collected'})
    coverage.sort(key=lambda r:(-r['outside_same_class_train_range_events'],r['development_objects'],-(r['mean_energy_abs_error_events'] or 0),r['path_class']))
    for rank,row in enumerate(coverage,1):row['review_priority_rank']=rank
    save_csv(ROOT/'class-coverage.csv',coverage)
    templates=ROOT/'collection';templates.mkdir(exist_ok=True)
    fields={
        'objects.csv':['object_id','group_id','batch_id','food_name','recipe_id','portion_level','split','captured_at','container_id','gross_mass_g','tare_mass_g','inedible_mass_g','edible_mass_g','mass_resolution_g','volume_ml','volume_method','volume_evidence','energy_kcal','energy_method','energy_source_id','review_status'],
        'photos.csv':['photo_id','object_id','image_path','sha256','view','distance_cm','lighting','device','scale_reference_visible','is_primary'],
        'ingredients.csv':['object_id','ingredient_id','source_id','amount_g','basis','recipe_total_g','served_mass_g'],
        'nutrition-sources.csv':['source_id','provider','food_code','description','version','url','basis_g','energy_kcal','protein_g','fat_g','carb_g','evidence_path'],
        'reviews.csv':['object_id','field','original_value','proposed_value','evidence_path','reviewer','status','reviewed_at']}
    for name,columns in fields.items():
        path=templates/name
        if not path.exists() or len(list(csv.DictReader(path.open(encoding='utf-8-sig',newline=''))))==0:csv_write(path,columns,[])
    # Blank planned slots are explicitly not observations and never read as labels.
    planned=[]
    foods=['米饭','鸡蛋','土豆','苹果','西兰花','番茄','胡萝卜','鸡肉','原味酸奶','豆类']
    catalog=json.loads(Path('src/data/common-foods.json').read_text(encoding='utf-8'))
    candidates=[('米饭','168930','Rice'),('鸡蛋','173424','Egg'),('土豆','170440',''),('苹果','1750340','Apple'),
        ('西兰花','169967','Broccoli'),('番茄','170457','Tomato'),('胡萝卜','2258586','Carrot'),
        ('鸡肉','171477','Chicken_breast'),('原味酸奶','171284','Yogurt'),('豆类','173740','Beans')]
    candidate_rows=[]
    for food,fdc,pathclass in candidates:
        item=next(f for f in catalog['foods'] if f['id']=='usda-fdc-'+fdc)
        cls=next((r for r in coverage if r['path_class']==pathclass),None)
        candidate_rows.append({'user_food':food,'candidate_path_class':pathclass,'mapping_status':'pending_recipe_confirmation' if cls else 'no_exact_path_class',
            'development_objects':cls['development_objects'] if cls else 0,'split42_train':cls['split42_train'] if cls else 0,
            'reference_food_id':item['id'],'reference_description':item['sourceDescription'],'state':item['state'],
            'reference_version':item['version'],'reference_url':item['sourceUrl'],'kcal_per100g':item['nutrients']['kcal'],
            'status':'candidate_only_not_assigned_to_objects'})
    csv_write(ROOT/'confirmed-food-coverage-and-source-candidates.csv',list(candidate_rows[0]),candidate_rows)
    for i,food in enumerate(foods,1):
        for batch,split in (('A','development'),('B','sealed_test')):
            for level in ('small','medium','large'):
                planned.append({'slot_id':f'KF-{i:02}-{batch}-{level}','food_name_provisional':food,
                    'group_id':f'KF-{i:02}-{batch}','batch_id':f'KF-{i:02}-{batch}','portion_level':level,'split':split,
                    'actual_object_id':'','target_mass_g':'','status':'planned_not_collected'})
    if not (templates/'planned-slots.csv').exists():csv_write(templates/'planned-slots.csv',list(planned[0]),planned)
    with (templates/'objects.csv').open(encoding='utf-8-sig',newline='') as f:collection_count=len(list(csv.DictReader(f)))
    atomic_json(templates/'protocol.json',{'date':'2026-11-17','food_list_confirmed_by_user':True,'foods':foods,
        'planned_objects':60,'collected_objects':collection_count,'portions':['small','medium','large'],
        'independent_batches_per_food':2,'development_groups':10,'sealed_test_groups':10,
        'views_per_object':['overhead','oblique45','side'],'primary_view':'oblique45',
        'energy_label':'reference from traceable mass/source; not calorimetry','volume_optional':True,
        'split_rule':'all portions and photos of each group/batch stay in one split',
        'recipe_rule':'same preparation batch must share group_id; generic recipe names may repeat across independent batches',
        'selection':'development only; seal held-out records before any model evaluation'})
    after=sha256(raw);assert after==before
    atomic_json(ROOT/'verification.json',{'status':'passed','date':'2026-11-17','raw_train_sha256_before':before,'raw_train_sha256_after':after,
        'raw_modified':False,'author_test_file_opened':False,'label_rows':len(objects),'development_objects':len(data['rows']),
        'path_classes':len(coverage),'planned_slots':len(planned),'collected_objects':collection_count,'optimizer_steps':0,
        'flag_counts':{flag:sum(flag in r['review_flags'].split(';') for r in objects) for flag in sorted({v for r in objects for v in r['review_flags'].split(';') if v})}})
    print(json.dumps({'classes':len(coverage),'labels':len(objects),'planned_slots':len(planned),'top10':[r['path_class'] for r in coverage[:10]],'flags':json.loads((ROOT/'verification.json').read_text())['flag_counts']}))


if __name__=='__main__':build()
