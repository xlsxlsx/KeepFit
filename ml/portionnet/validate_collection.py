"""Validate new independent collection records; never invoke a model or fit data."""
import argparse
import csv
import math
from pathlib import Path
from PIL import Image
from .common import atomic_json,sha256


def validate(directory):
    directory=Path(directory).resolve();errors=[]
    def load(name):
        required={'objects.csv':{'object_id','group_id','batch_id','split','edible_mass_g','energy_kcal'},
            'photos.csv':{'photo_id','object_id','image_path','sha256','view','is_primary'},
            'nutrition-sources.csv':{'source_id','basis_g','energy_kcal'},
            'ingredients.csv':{'object_id','source_id','amount_g','basis'}}[name]
        if not (directory/name).is_file():errors.append('missing file: '+name);return []
        with (directory/name).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if not required.issubset(reader.fieldnames or []):errors.append('missing columns: '+name);return []
            rows=[]
            for row in reader:
                if None in row or any(v is None for v in row.values()):errors.append('malformed row: '+name)
                rows.append({k:(v or '') for k,v in row.items() if k is not None})
            return rows
    objects=load('objects.csv');photos=load('photos.csv');sources=load('nutrition-sources.csv');ingredients=load('ingredients.csv')
    if errors:return {'status':'failed','errors':errors,'ready_for_energy_development':False,'ready_for_volume_development':False,'model_evaluations':0,'training_steps':0}
    def number(row,key,allow_blank=False):
        value=row.get(key,'').strip()
        if allow_blank and not value:return None
        try:
            value=float(value)
            if not math.isfinite(value):raise ValueError()
            return value
        except (ValueError,TypeError):errors.append(f'{row.get("object_id",row.get("source_id","row"))}: invalid {key}');return None
    def file_path(value):
        path=(directory/value).resolve()
        if not path.is_relative_to(directory) or not path.is_file():return None
        return path
    def keyed(rows,key):
        result={}
        for r in rows:
            value=r.get(key,'').strip()
            if not value or value in result:errors.append(f'missing or duplicate {key}: {value}')
            result[value]=r
        return result
    by_id=keyed(objects,'object_id');source_ids=keyed(sources,'source_id');keyed(photos,'photo_id')
    for s in sources:
        if not all(s.get(k,'').strip() for k in ('provider','description','version')):errors.append('incomplete nutrition source description/version')
        if not s.get('url') and not s.get('evidence_path'):errors.append('nutrition source needs URL or local evidence')
        if s.get('evidence_path') and file_path(s['evidence_path']) is None:errors.append('missing local nutrition evidence')
        for key in ('basis_g','energy_kcal'):
            value=number(s,key)
            if value is not None and (value<=0 if key=='basis_g' else value<0):errors.append('invalid nutrition basis or energy')
    groups={};batches={};image_splits={};image_objects={};counts={k:0 for k in by_id};primary={k:0 for k in by_id};volume_count=0
    for r in objects:
        oid=r['object_id'];split=r.get('split')
        if split not in ('development','sealed_test'):errors.append(f'{oid}: invalid split')
        for key in ('group_id','batch_id','food_name','recipe_id','portion_level','captured_at','container_id'):
            if not r.get(key,'').strip():errors.append(f'{oid}: missing {key}')
        if r.get('portion_level') not in ('small','medium','large'):errors.append(f'{oid}: invalid portion level')
        for name,store in (('group_id',groups),('batch_id',batches)):
            token=r.get(name,'');store.setdefault(token,set()).add(split)
        masses={k:number(r,k) for k in ('gross_mass_g','tare_mass_g','inedible_mass_g','edible_mass_g','mass_resolution_g')}
        if all(v is not None for v in masses.values()):
            if any(v<0 for v in masses.values()) or masses['edible_mass_g']<=0 or masses['mass_resolution_g']<=0:errors.append(f'{oid}: invalid mass')
            net=masses['gross_mass_g']-masses['tare_mass_g']-masses['inedible_mass_g']
            if abs(net-masses['edible_mass_g'])>max(masses['mass_resolution_g'],.01):errors.append(f'{oid}: mass balance mismatch')
        volume=number(r,'volume_ml',allow_blank=True)
        if volume is not None:
            volume_count+=1
            if volume<=0 or r.get('volume_method') not in ('measured_displacement','scaled_closed_mesh') or not r.get('volume_evidence') or file_path(r['volume_evidence']) is None:
                errors.append(f'{oid}: volume needs positive independent measurement and evidence')
        elif r.get('volume_method') not in ('','not_measured') or r.get('volume_evidence'):
            errors.append(f'{oid}: volume metadata without a value')
        energy=number(r,'energy_kcal')
        if energy is not None and energy<0:errors.append(f'{oid}: negative energy')
        if r.get('energy_method') not in ('weighted_database','package_label','recipe_calculation'):errors.append(f'{oid}: invalid energy method')
        if r.get('energy_source_id') not in source_ids:errors.append(f'{oid}: missing primary energy source')
        if r.get('review_status')!='approved':errors.append(f'{oid}: review not approved')
        parts=[i for i in ingredients if i.get('object_id')==oid]
        if not parts:errors.append(f'{oid}: missing ingredient/source calculation')
        total=0.;amounts=[];calculation_ok=True
        for ingredient in parts:
            source=source_ids.get(ingredient.get('source_id'))
            amount=number(ingredient,'amount_g');amounts.append(amount)
            if source is None or amount is None or amount<0:errors.append(f'{oid}: invalid ingredient/source');calculation_ok=False;continue
            basis=number(source,'basis_g');kcal=number(source,'energy_kcal')
            if basis is None or kcal is None or basis<=0:calculation_ok=False;continue
            value=amount*kcal/basis
            if r.get('energy_method')=='recipe_calculation':
                cooked=number(ingredient,'recipe_total_g');served=number(ingredient,'served_mass_g')
                if cooked is None or served is None or cooked<=0 or served<0 or served>cooked:errors.append(f'{oid}: invalid recipe yield');calculation_ok=False;continue
                if masses['edible_mass_g'] is not None and abs(served-masses['edible_mass_g'])>max(masses['mass_resolution_g'] or 0,.01):errors.append(f'{oid}: served mass mismatch')
                value*=served/cooked
            total+=value
        if r.get('energy_method')!='recipe_calculation' and parts and all(a is not None for a in amounts) and masses['edible_mass_g'] is not None:
            if abs(sum(amounts)-masses['edible_mass_g'])>max(masses['mass_resolution_g'] or 0,.01):errors.append(f'{oid}: ingredient mass mismatch')
        if parts and calculation_ok and energy is not None and abs(total-energy)>max(1.,abs(total)*.01):errors.append(f'{oid}: energy calculation mismatch')
    for name,store in (('group',groups),('batch',batches)):
        if any(len(s)>1 for s in store.values()):errors.append(name+' leakage between splits')
    for ingredient in ingredients:
        if ingredient.get('object_id') not in by_id:errors.append('orphan ingredient')
        if not ingredient.get('basis','').strip():errors.append('missing raw/cooked ingredient basis')
    for p in photos:
        oid=p.get('object_id');obj=by_id.get(oid)
        if obj is None:errors.append('orphan photo');continue
        counts[oid]+=1;primary[oid]+=p.get('is_primary','').lower()=='true'
        if p.get('view') not in ('overhead','oblique45','side'):errors.append('invalid photo view')
        if not all(p.get(k,'').strip() for k in ('lighting','device','scale_reference_visible')):errors.append('missing capture metadata')
        distance=number(p,'distance_cm')
        if distance is not None and distance<=0:errors.append('invalid camera distance')
        if p.get('is_primary','').lower()=='true' and p.get('view')!='oblique45':errors.append('primary photo must use predefined oblique45 view')
        path=file_path(p.get('image_path',''))
        if path is None:errors.append('missing photo file');continue
        try:
            with Image.open(path) as im:
                if min(im.size)<224:errors.append('photo resolution below 224 pixels')
                im.verify()
        except (OSError,ValueError):errors.append('unreadable image')
        digest=sha256(path)
        if digest!=p.get('sha256'):errors.append('photo sha256 mismatch')
        image_splits.setdefault(digest,set()).add(obj['split']);image_objects.setdefault(digest,set()).add(oid)
    if any(len(v)>1 for v in image_splits.values()):errors.append('photo leakage between splits')
    if any(len(v)>1 for v in image_objects.values()):errors.append('identical image reused for different objects')
    for oid in by_id:
        if counts[oid]<3 or primary[oid]!=1:errors.append(f'{oid}: need >=3 photos and exactly one primary')
        if {p.get('view') for p in photos if p.get('object_id')==oid}!={'overhead','oblique45','side'}:errors.append(f'{oid}: missing predefined view')
    errors=list(dict.fromkeys(errors))
    return {'status':'failed' if errors else ('prepared_empty' if not objects else 'passed'),
        'objects':len(objects),'photos':len(photos),'objects_with_volume':volume_count,'errors':errors,
        'ready_for_energy_development':bool(objects) and not errors,
        'ready_for_volume_development':bool(objects) and volume_count==len(objects) and not errors,
        'sealed_test_objects':sum(r.get('split')=='sealed_test' for r in objects),
        'model_evaluations':0,'training_steps':0}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,default=Path('research/portionnet/data-readiness-20261117/collection'))
    a=p.parse_args();report=validate(a.directory);atomic_json(a.directory/'validation.json',report);print(report)
    raise SystemExit(1 if report['errors'] else 0)
