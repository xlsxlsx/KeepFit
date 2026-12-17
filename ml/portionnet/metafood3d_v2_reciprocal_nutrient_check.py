"""Rejoin independent single-photo tables by image identity and audit their calorie products."""

import csv
import numpy as np

from . import metafood3d_v2_reciprocal_nutrients as study
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


def keyed(path):
    with path.open(encoding='utf-8',newline='') as stream:
        rows = list(csv.DictReader(stream))
    records = {(r['object_id'],r['rgb_member']):r for r in rows}
    if len(records)!=len(rows):
        raise ValueError('Duplicate photograph in the prediction ledger.')
    return records


def run():
    data = Development.load(PREPARED)
    new = study.OUTPUT/'single-photo-recipes.csv'
    prior = study.family.OUTPUT/'single-photo-density.csv'
    portions = study.family.mass_model.OUTPUT/'three-outputs.csv'
    if sha256(new)!=read_json(study.OUTPUT/'results.json')['photo_records'] or sha256(prior)!=read_json(study.family.OUTPUT/'results.json')['density_file']:
        raise ValueError('Single-photo nutrition predictions changed.')
    pieces,old,ref = keyed(new),keyed(prior),keyed(portions)
    keys = [(data.objects[i]['object_id'],v) for i in data.val for v in data.objects[i]['views']]
    if any(set(keys)!=x.keys() for x in (pieces,old,ref)):
        raise ValueError('Single-photo predictions do not cover identical foods and views.')
    table,_,_ = study.family.openfood.prior.prior.workbook(data,data.val)
    y_mass, energy = table[:,0,None], table[:,2,None]
    gold_d = energy/y_mass
    def column(lookup, field):
        return np.array([float(lookup[k][field]) for k in keys]).reshape(-1,VIEWS)
    grams,base = column(ref,'mass_g'),column(ref,'energy_kcal')
    np.testing.assert_allclose(grams,column(old,'grams'),rtol=1.e-10)
    old_d,new_d = column(old,'kcal_per_gram'), column(pieces,'predicted_kcal_g')
    f = read_json(study.OUTPUT/'training-lock.json')
    assert f['density_choice']==['aligned','median']
    methods = {'frozen':base,'both-estimated-old-density':grams*old_d,'both-estimated-new-density':grams*new_d,
               'true-grams-old-density':y_mass*old_d,'true-grams-new-density':y_mass*new_d,
               'estimated-grams-true-density':grams*gold_d}
    train,_,_ = study.family.openfood.prior.prior.workbook(data,data.train)
    high = table[:,0]>=np.quantile(train[:,0],.75)
    stats = {}
    for mode,v in methods.items():
        loss = abs(v-energy).mean(1)
        stats[mode]={'all_kcal':float(loss.mean()),'heavier_kcal':float(loss[high].mean()),
                    'other_kcal':float(loss[~high].mean())}
    fractions = abs(grams*new_d-energy).mean(1)
    examples = []
    for j in np.argsort(-fractions)[:5]:
        examples.append({'object':data.objects[data.val[j]]['object_id'],'actual_grams':float(y_mass[j,0]),
                         'photo_grams':float(grams[j].mean()),'actual_kcal_g':float(gold_d[j,0]),
                         'photo_kcal_g':float(new_d[j].mean()),'product_mae_kcal':float(fractions[j])})
    atomic_json(study.OUTPUT/'calorie-product-check.json',{'stats':stats,'highest_five_product_errors':examples,
                'heavier_threshold_g':float(np.quantile(train[:,0],.75)),'heavier_foods':int(high.sum()),
                'three_source_hashes':[sha256(x) for x in (new,prior,portions)],'foods':len(data.val),'photos':len(keys)})
    print(stats,flush=True)


if __name__=='__main__':
    run()
