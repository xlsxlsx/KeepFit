"""Verify the gram side output against signed source predictions and the mass workbook."""

import csv
import numpy as np

from . import metafood3d_v2_gap_mass_blend as model
from . import metafood3d_v2_shell_mass_recipe as recipe
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics


def load(path):
    with path.open(encoding='utf-8',newline='') as fp:
        return list(csv.DictReader(fp))


def run():
    data=Development.load(PREPARED)
    folder=model.OUTPUT
    mass=folder/'mass-predictions.csv'
    signed=read_json(folder/'results.json')
    if sha256(mass)!=signed['mass_predictions_sha256']:
        raise ValueError('Mass estimates differ from the reported predictions.')
    p=recipe.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(p)!=read_json(p.parent/'results.json')['results']['locked']['ledger_sha256']:
        raise ValueError('The energy and volume source changed.')
    baseline,masses=load(p),load(mass)
    registered=[]
    for a,b in zip(baseline,masses,strict=True):
        if any(a[k]!=b[k] for k in ('object_id','rgb_member')):
            raise ValueError('Mismatch between immutable RGB image identities.')
        registered.append({**{k:a[k] for k in ('object_id','rgb_member','volume_ml','energy_kcal')},'mass_g':b['locked-aligned_g']})
    out=folder/'three-outputs.csv'
    save_csv(out,registered)
    reread=load(out)
    if registered!=reread:
        raise ValueError('Round-trip changed one or more endpoint values.')
    y=recipe.workbook(data,data.val)[0][:,0,None]
    def err(k):
        v=np.array([float(b[k]) for b in masses]).reshape(len(y),VIEWS)
        return abs(v-y).mean(1)
    frozen=err('locked-aligned_g')
    because=err('locked-outer-only_g')
    old=err('parent_mass_g')
    before_mass=recipe.workbook(data,data.train)[0][:,0]
    high=y[:,0]>=np.quantile(before_mass,.75)
    pair=model.combo.gaps.bootstrap(frozen-because)
    before_after={}
    for tag,mask in [('all',np.ones(len(y),bool)),('large',high),('remaining',~high)]:
        before_after[tag]={'foods':int(mask.sum()),'before_g':float(old[mask].mean()),'now_g':float(frozen[mask].mean()),
                           'delta_g':model.combo.gaps.bootstrap((frozen-old)[mask])}
    prediction=np.array([[float(b[k]) for k in ('volume_ml','energy_kcal')] for b in reread]).reshape(len(y),VIEWS,2)
    score=metrics(data,prediction,data.val)
    np.testing.assert_allclose(signed['results']['locked-aligned']['mass_mae_g'],frozen.mean(),atol=1e-10)
    atomic_json(folder/'verification.json',{'dataset':data.fingerprint,'verification_sha256':sha256(__file__),
                'joined_ledger_sha256':sha256(out),'input_ledger_sha256':[sha256(mass),sha256(p)],'rows':len(reread),
                'volume_and_energy_unchanged':True,'primary_endpoints':score,'paired_mass_g':before_after,
                'carving_vs_same_rule_with_outer_only':pair,'history_test_evaluations':0})
    print('Side-output verification',score['selection_score'],pair,before_after,flush=True)


if __name__=='__main__':
    run()
