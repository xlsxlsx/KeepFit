"""Collect the remaining public RGBs on the 27 previously fixed training dates."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv

from PIL import Image

from . import nutrition5k_portion_range_totals as coverage
from .common import atomic_json,read_json,sha256


real = coverage.real
OUTPUT = coverage.OUTPUT.parent/'real-full-training-days-v1'
FRAMES = real.ROOT/'nutrition5k-whole-training-days-v1'/'imagery'


def download():
    anchor=read_json(coverage.OUTPUT/'selection.json')
    fixed=set(anchor['base'])|set(anchor['union'])
    days={real.frame_date(i) for i in fixed}
    test=anchor['before']+anchor['new_dates']
    if days&{real.frame_date(i) for i in test}:
        raise ValueError('Date leakage.')
    public=set((real.PILOT/'rgb_train_ids.txt').read_text().split())&set((real.PILOT/'depth_train_ids.txt').read_text().split())
    sealed=set((real.PILOT/'depth_test_ids.txt').read_text().split())|set((real.PILOT/'rgb_test_ids.txt').read_text().split())
    allowed={i for i in public-sealed if real.frame_date(i) in days}
    labels,invalid=real.food_records(allowed)
    unseen=sorted(labels.keys()-fixed)
    # Keep the natural sampling frequency, including successive additions photographed in the same meal.
    lock={'old_training':sorted(fixed),'new_ids':unseen,'dates':dict(sorted(Counter(real.frame_date(k) for k in labels).items())),
          'invalid_training':invalid,'evaluation_ids':test,'range_selection':sha256(coverage.OUTPUT/'selection.json'),
          'frozen_hyperparameters':sha256(coverage.mass.OUTPUT/'training-lock.json'),'source':sha256(__file__)}
    OUTPUT.mkdir(exist_ok=True,parents=True)
    plan=OUTPUT/'training-pool.json'
    if plan.exists() and lock!=read_json(plan):
        raise ValueError('Original training series changed.')
    atomic_json(plan,lock)
    cached={p.parent.name:p for p in real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if FRAMES not in p.parents}
    def one(dish):
        path=cached.get(dish,FRAMES/dish/'rgb.png')
        if not path.is_file():
            url=coverage.unseen.BASE+f'nutrition5k_dataset/imagery/realsense_overhead/{dish}/rgb.png'
            coverage.unseen.fetch(url,path)
        with Image.open(path) as image:
            assert image.size==(640,480)
            image.verify()
        return {'dish':dish,'path':str(path),'sha256':sha256(path)}
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(one,unseen))
    atomic_json(OUTPUT/'download.json',{'images':rows,'training_pool':sha256(plan)})
    print('Previously unused training RGBs',len(rows),'total training dishes',len(labels),flush=True)


if __name__=='__main__':
    download()
