"""Replace individual terms with measured values after locking each single-photo prediction."""

from itertools import combinations

import numpy as np

from . import metafood3d_v2_projected_scale as model
from .common import atomic_json,read_json,sha256
from .metafood3d_v2_break25_review import paired
from .metafood3d_v2_under30 import Development,PREPARED,VIEWS,metrics


def run():
    data=Development.load(PREPARED)
    bg=model.physical.pose.load(data)
    rgb,shape,_=model.physical.visible.visual.rgb_inputs(data)
    depth,_=model.physical.visible.visual.checked_moge(model.physical.visible.DENSE,data,model.physical.visible.WEIGHT_SHA256)
    assets=rgb[0],shape,depth,bg['ids'],bg['slots'],model.scans(data,data.train)
    h,values,diag=model.forecast(data,assets,data.train,data.val,bg['dev'])
    geom,hull=model.scans(data,data.val)
    shell=np.repeat(hull,VIEWS)
    truth=np.repeat(data.targets[data.val,None].astype(np.float64),VIEWS,axis=1).reshape(-1,2)
    width=geom[:,:,:2].sum(2).ravel()
    thickness=geom[:,:,2].ravel()
    actual={'footprint':width[:,None],'thickness':thickness[:,None],'packing':(shell-width-thickness)[:,None],
            'conversion':np.log(truth)-shell[:,None]}
    estimated={'footprint':2*diag['native_diameter'][:,None],'thickness':diag['thickness'][:,None],
               'packing':(diag['shape']-diag['thickness']+diag['native_diameter'])[:,None],'conversion':diag['fill']}
    baseline=values['full'].reshape(-1,VIEWS,2)
    np.testing.assert_allclose(np.exp(sum(estimated.values())).reshape(baseline.shape),baseline,rtol=2.e-6)
    np.testing.assert_allclose(np.exp(sum(actual.values())),truth,rtol=2.e-6)
    runs={}
    for size in range(5):
        for replace in combinations(actual,size):
            forecast=np.exp(sum(actual[k] if k in replace else estimated[k] for k in actual)).reshape(baseline.shape)
            runs['+'.join(replace) or 'single-image']={'metrics':metrics(data,forecast,data.val),'paired_vs_geometry':paired(data,baseline,forecast)}
    rng=np.random.default_rng(24)
    samples=rng.integers(len(data.val),size=(10000,len(data.val)))
    length={}
    for label,raw,better,target in [('projected-length',diag['fixed_diameter'],diag['native_diameter'],width/2),
                                    ('line-of-sight-thickness',diag['prior_thickness'],diag['thickness'],thickness)]:
        x,y=(100*abs(np.expm1(s-target)).reshape(-1,VIEWS) for s in (raw,better))
        delta=(y-x).mean(1)
        large=data.targets[data.val,0]>=np.quantile(data.targets[data.train,0],.75)
        length[label]={'mae_pct_change':float(delta.mean()),'mae_pct_change_ci95':np.quantile(delta[samples].mean(1),[.025,.975]).tolist(),
                       'counts_improved_total':[int((delta<0).sum()),len(data.val)],
                       'large_group_n':int(large.sum()),'large_mean_pct_old_new':[float(v[large].mean()) for v in (x,y)],
                       'median_expected_to_estimated_change':float(np.median(y)-np.median(x))}
    source=model.OUTPUT/'results.json'
    report=read_json(source)
    np.testing.assert_allclose(runs['single-image']['metrics']['selection_score'],report['standalone']['full']['selection_score'],atol=1.e-7)
    gold=report['measured_scan_hull_predicted_fill_diagnostic']['selection_score']
    np.testing.assert_allclose(gold,runs['footprint+thickness+packing']['metrics']['selection_score'],atol=1.e-7)
    atomic_json(model.OUTPUT/'factor-audit.json',{'dataset':data.fingerprint,'source_sha256':sha256(__file__),'results_sha256':sha256(source),
        'length_comparisons':length,'measured_factor_diagnostics':runs,'development_specimens':len(data.val),'historical_test_rows':0})
    print('Factor replacements',[(k,round(v['metrics']['selection_score']*100,3)) for k,v in runs.items()],length,flush=True)


if __name__=='__main__':
    run()
