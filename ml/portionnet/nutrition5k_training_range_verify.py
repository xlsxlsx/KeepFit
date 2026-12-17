"""Independently reconstruct both calorie evaluation cohorts from raw weighed dish tables."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import atomic_json, sha256


ROOT = Path('research/portionnet')
RANGE = ROOT/'real-training-range-v1'
PAIRS = ROOT/'real-paired-amounts-v1'
RAW = Path('data/raw/nutrition5k-pilot')


def get(file):
    return json.loads(file.read_text(encoding='utf-8'))


def ledger(file, checksum):
    if hashlib.sha256(file.read_bytes()).hexdigest()!=checksum:
        raise ValueError('CSV hash mismatch.')
    with file.open(encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    result={r['dish']:r for r in rows}
    assert len(result)==len(rows)
    return result


def summarize(y,p):
    error=abs(y-p)
    return {'mae_kcal':float(error.mean()),'wape_pct':float(100*error.sum()/y.sum()),
            'mape_pct':float(100*np.mean(error/y))}


def run():
    selected=get(RANGE/'selection.json')
    pairs=get(PAIRS/'results.json')
    locked=get(PAIRS/'training-lock.json')['train_sets']
    ranges=get(RANGE/'results.json')
    a=ledger(RANGE/'blind-energy-predictions.csv',ranges['rows'])
    b=ledger(PAIRS/'single-photo-kcal.csv',pairs['csv'])
    assert a.keys()==b.keys()
    actual={}
    for f in sorted(RAW.glob('dish_metadata_cafe*.csv')):
        with f.open(encoding='utf-8',newline='') as stream:
            for row in csv.reader(stream):
                if row[0] in a and float(row[1])>0 and float(row[2])>0:
                    # kcal are also tabulated independently for each weighed component.
                    total=float(row[1])
                    component=sum(float(v) for v in row[9::7])
                    assert abs(component-total)<max(1.,.02*total)
                    assert row[0] not in actual
                    actual[row[0]]=total
    original=[i for i in selected['before'] if i in actual]
    fresh=[i for i in selected['new_dates'] if i in actual]
    assert not set(original)&set(fresh) and len(original)==100 and len(fresh)==31
    chosen='full/'+locked['full']['choice']
    old='358/no-pairs'
    leaves={'original':original,'unseen':fresh,'all':original+fresh}
    result={}
    for tag,ids in leaves.items():
        y=np.array([actual[i] for i in ids])
        ref=np.array([float(a[i]['union']) for i in ids])
        np.testing.assert_allclose(ref,[float(b[i][old]) for i in ids],atol=1.e-8)
        p=np.array([float(b[i][chosen]) for i in ids])
        scores=summarize(y,p)
        for k,val in scores.items():
            np.testing.assert_allclose(val,pairs['scores'][tag][chosen][k],atol=1.e-8)
        outcomes={name:summarize(y,np.array([float(a[i][name]) for i in ids])) for name in ('base','random','span','union')}
        outcomes['full']=scores
        delta=abs(p-y)-abs(ref-y)
        result[tag]={'dishes':len(y),'truth_kcal_sum':float(y.sum()),'methods':outcomes,
                     'full_vs_358_improved_tied_worse':[int((delta<0).sum()),int((delta==0).sum()),int((delta>0).sum())],
                     'drop_most_improved_delta_kcal':float(np.sort(delta)[1:].mean())}
    train=set(get(ROOT/'real-full-training-days-v1'/'training-pool.json')['old_training'])|set(get(ROOT/'real-full-training-days-v1'/'training-pool.json')['new_ids'])
    def day(k):
        from datetime import datetime,timezone
        return datetime.fromtimestamp(int(k.split('_')[-1]),timezone.utc).date().isoformat()
    assert len(train)==905 and not set(map(day,train))&set(map(day,a))
    atomic_json(PAIRS/'verification.json',{'source':sha256(__file__),'reference_source_sha256':[sha256(p) for p in sorted(RAW.glob('dish_metadata_cafe*.csv'))],
                'verified_selection':chosen,'train_count':len(train),'training_days':len(set(map(day,train))),
                'groups':result})
    graph(result)
    print(chosen,result['all']['methods']['full'],flush=True)


def graph(outcomes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    colors=['#777273','#588b98','#a67c45','#257875','#274d79']
    names=('原有 143 盘','加随机样本（294）','补大小份（294）','两组合并（358）','训练日全部（905）')
    methods=('base','random','span','union','full')
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.5),sharey=True,layout='constrained')
    maximum=max(v['mae_kcal'] for tag in ('original','unseen') for v in outcomes[tag]['methods'].values())
    for ax,tag,label in zip(axes,('original','unseen'),('原 100 盘 · 49 个拍摄日','新 31 盘 · 3 个拍摄日'),strict=True):
        values=[outcomes[tag]['methods'][m]['mae_kcal'] for m in methods]
        bars=ax.barh(np.arange(len(names)),values,color=colors,height=.58)
        ax.set_yticks(np.arange(len(names)),labels=names,fontproperties=font)
        ax.set_xlim(0,maximum*1.18)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.2)
        ax.set_title(label,fontproperties=font,fontsize=12)
        ax.set_xlabel('每盘平均错多少千卡',fontproperties=font)
        ax.bar_label(bars,fmt='%.1f',padding=4,fontsize=10)
        for edge in ('top','right','left'):
            ax.spines[edge].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle('训练餐盘增加后，两组考题各进步多少？',fontproperties=font,fontsize=15)
    fig.savefig(PAIRS/'training-size.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    run()
