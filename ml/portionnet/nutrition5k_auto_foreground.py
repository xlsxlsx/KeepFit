"""Training-free, RGB-only plate extraction and explicitly unverified food candidates."""
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path('.cache/foreground-deps').resolve()))
import cv2
from .common import atomic_json,sha256
from .compare_subset import save_csv
from .nutrition5k_pilot_data import ROOT as RAW,OUT
from .nutrition5k_spatial_diagnostics import polygon_mask

ROOT=Path('models/portionnet/diagnostics/nutrition5k-auto-foreground-v1')


def extract(rgb):
    image=cv2.resize(rgb,(320,240),interpolation=cv2.INTER_AREA);h,w=image.shape[:2]
    yy,xx=np.mgrid[:h,:w]
    # Same fixed rig-centric prior for every record; no per-image manual prompts.
    region=(xx>=int(.23*w))&(xx<int(.98*w))&(yy>=int(.02*h))&(yy<int(.99*h))
    seed=((xx-.60*w)/(.14*w))**2+((yy-.52*h)/(.17*h))**2<=1
    mask=np.full((h,w),cv2.GC_PR_BGD,np.uint8);mask[region]=cv2.GC_PR_FGD
    mask[(xx<int(.14*w))|(xx>=w-2)|(yy<2)|(yy>=h-2)]=cv2.GC_BGD
    mask[seed]=cv2.GC_FGD
    cv2.setRNGSeed(833);cv2.setNumThreads(1)
    bg=np.zeros((1,65),np.float64);fg=bg.copy()
    cv2.grabCut(image,mask,None,bg,fg,5,cv2.GC_INIT_WITH_MASK)
    candidate=((mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)).astype(np.uint8)
    count,labels,stats,centers=cv2.connectedComponentsWithStats(candidate,8)
    center_label=int(labels[int(.52*h),int(.60*w)])
    if center_label==0:center_label=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    component=(labels==center_label).astype(np.uint8)
    contours,_=cv2.findContours(component,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    hull=cv2.convexHull(np.concatenate(contours));plate=np.zeros((h,w),np.uint8);cv2.fillConvexPoly(plate,hull,1)
    # Candidate food appearance only: not semantic food segmentation or ground truth.
    lab=cv2.cvtColor(image,cv2.COLOR_RGB2LAB).astype(np.float32);hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    selected=plate>0;bright=selected&(lab[:,:,0]>=np.quantile(lab[:,:,0][selected],.7))
    neutral=np.abs(lab[:,:,1]-128)+np.abs(lab[:,:,2]-128)
    bright &= neutral<=np.quantile(neutral[selected],.6)
    reference=np.median(lab[bright if bright.sum()>10 else selected],axis=0)
    distance=np.linalg.norm(lab-reference,axis=2)
    food=(selected&((distance>22)|(hsv[:,:,1]>45))).astype(np.uint8)
    food=cv2.morphologyEx(food,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))&plate
    resize=lambda value:cv2.resize(value,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
    return resize(plate),resize(food)


def run():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'plate-masks').mkdir(exist_ok=True);(ROOT/'food-candidates').mkdir(exist_ok=True)
    data=json.loads((OUT/'dataset.json').read_text());review=json.loads(Path('models/portionnet/diagnostics/nutrition5k-foreground-alignment-v1/manual-rois.json').read_text())
    annotations={r['dish_id']:r for r in review};records=[];comparisons=[]
    config={'date':'2026-11-18','opencv':cv2.__version__,'source_sha256':sha256(Path(__file__)),
        'method':'fixed rig prior + GrabCut5 + center component convex hull; food candidate Lab distance22 or saturation45',
        'rgb_only':True,'nutrition_labels_used':False,'depth_used':False,'manual_prompts_used':False,
        'note':'manual coarse ROIs are review proxies only; no semantic mask accuracy claim'}
    atomic_json(ROOT/'config.json',config)
    for i,r in enumerate(data['rows']):
        path=RAW/'imagery'/r['dish_id']/'rgb.png';before=sha256(path)
        with Image.open(path) as im:rgb=np.asarray(im.convert('RGB'))
        plate,food=extract(rgb)
        assert plate.shape==food.shape==rgb.shape[:2] and not (food&~plate).any()
        Image.fromarray(plate.astype(np.uint8)*255).save(ROOT/'plate-masks'/f"{r['dish_id']}.png")
        Image.fromarray(food.astype(np.uint8)*255).save(ROOT/'food-candidates'/f"{r['dish_id']}.png")
        assert sha256(path)==before
        record={'dish_id':r['dish_id'],'split':r['split'],'plate_fraction':float(plate.mean()),'food_candidate_fraction':float(food.mean())}
        records.append(record)
        if r['dish_id'] in annotations:
            a=annotations[r['dish_id']];manual_plate=polygon_mask(plate.shape,[a['plate_polygon']]);manual_food=polygon_mask(plate.shape,a['food_polygons'])&manual_plate
            comparisons.append({**record,'coarse_food_envelope_retained_by_plate':float((plate&manual_food).sum()/manual_food.sum()),
                'outside_coarse_plate_share':float((plate&~manual_plate).sum()/max(plate.sum(),1)),
                'plate_coarse_iou':float((plate&manual_plate).sum()/(plate|manual_plate).sum()),
                'coarse_food_envelope_retained_by_food_candidate':float((food&manual_food).sum()/manual_food.sum()),
                'note':'proxy overlap includes annotation uncertainty; not semantic IoU'})
        if (i+1)%20==0:print(f'Auto foreground {i+1}/120',flush=True)
    save_csv(ROOT/'object-metrics.csv',records);save_csv(ROOT/'coarse-roi-review.csv',comparisons)
    atomic_json(ROOT/'summary.json',{'status':'quality_review_only','objects':len(records),'review_objects':len(comparisons),
        'coarse_food_coverage_below95pct':sum(r['coarse_food_envelope_retained_by_plate']<.95 for r in comparisons),
        'outside_plate_share_above10pct':sum(r['outside_coarse_plate_share']>.1 for r in comparisons),
        'means':{key:float(np.mean([r[key] for r in comparisons])) for key in ('coarse_food_envelope_retained_by_plate','outside_coarse_plate_share','plate_coarse_iou','coarse_food_envelope_retained_by_food_candidate')},
        'automatic_semantic_food_extraction_validated':False,'regression_training_with_masks':False,'model_updates':0})
    render(data,review)


def render(data,review):
    os.environ.setdefault('MPLCONFIGDIR',str(Path('.cache/matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for page in range(3):
        fig,axes=plt.subplots(4,3,figsize=(14,14))
        for axrow,r in zip(axes,review[page*4:page*4+4]):
            rgb=np.asarray(Image.open(RAW/'imagery'/r['dish_id']/'rgb.png').convert('RGB'))
            plate=np.asarray(Image.open(ROOT/'plate-masks'/f"{r['dish_id']}.png"))>0
            food=np.asarray(Image.open(ROOT/'food-candidates'/f"{r['dish_id']}.png"))>0
            for ax,mask,title in zip(axrow,(None,plate,food),('RGB','Automatic target-plate proposal','Unverified food candidate')):
                ax.imshow(rgb if mask is None else np.where(mask[:,:,None],rgb,30));ax.set_title(r['dish_id']+' '+title,fontsize=8);ax.axis('off')
        fig.tight_layout();fig.savefig(ROOT/f'automatic-review-page{page+1}.png',dpi=115);plt.close(fig)


if __name__=='__main__':run()
