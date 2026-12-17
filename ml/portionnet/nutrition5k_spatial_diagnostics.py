"""No-training audit of foreground envelopes, raw depth, and 2D edge alignment.

Manual polygons are coarse visual-review ROIs, not segmentation ground truth.
Translation search is a diagnostic of edge agreement, never a camera calibration.
"""
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image,ImageDraw
from .common import atomic_json,sha256,fingerprint
from .compare_subset import save_csv

ROOT=Path('models/portionnet/diagnostics/nutrition5k-foreground-alignment-v1')
RAW=Path('data/raw/nutrition5k-pilot/imagery')
DATA=Path('data/prepared/nutrition5k-pilot-v1')

# Coordinates in original 640x480 RGB. Chosen at every tenth record before scores.
PLATES=[[(170,45),(380,35),(610,60),(620,245),(590,460),(330,479),(145,450),(150,230)],
 [(155,35),(550,30),(600,80),(600,440),(535,470),(160,450),(130,240)],
 [(240,45),(350,45),(530,80),(545,220),(520,380),(420,400),(210,365),(185,240),(210,100)],
 [(230,70),(480,20),(630,20),(635,425),(570,470),(270,475),(205,330),(195,160)],
 [(210,50),(570,40),(615,90),(630,430),(585,475),(240,475),(185,380),(175,180)],
 [(160,20),(520,20),(610,80),(605,430),(570,470),(160,455),(145,190)],
 [(190,45),(500,5),(610,30),(615,420),(570,450),(190,455),(145,200)],
 [(155,5),(560,15),(600,60),(600,410),(540,460),(160,430),(125,230)],
 [(190,20),(560,15),(600,60),(605,440),(570,470),(195,460),(150,300),(150,100)],
 [(210,110),(410,110),(530,140),(545,385),(480,410),(210,410),(185,300),(190,190)],
 [(245,55),(440,60),(575,120),(635,235),(620,345),(510,435),(300,455),(180,390),(160,250),(185,140)],
 [(200,20),(540,20),(610,70),(630,420),(590,475),(205,475),(165,240)]]
FOODS=[
 [[(260,180),(410,155),(540,90),(610,130),(610,235),(595,330),(580,460),(400,479),(245,450),(140,380),(150,330),(320,330),(320,275),(250,270)]],
 [[(180,85),(270,55),(375,85),(440,65),(550,70),(570,160),(600,260),(600,390),(460,450),(400,400),(370,325),(210,370),(165,300)]],
 [[(265,205),(320,185),(340,150),(410,150),(425,190),(465,205),(450,250),(420,285),(325,290),(300,260)]],
 [[(480,40),(590,45),(605,220),(500,220)]],
 [[(265,100),(340,115),(435,60),(480,125),(550,75),(570,155),(610,150),(615,300),(620,370),(525,435),(400,450),(300,390),(245,340),(205,235),(220,145)]],
 [[(215,110),(335,95),(385,50),(455,130),(500,120),(490,210),(450,270),(340,290),(235,245)],[(290,255),(365,270),(405,300),(475,310),(485,275),(540,190),(570,210),(565,330),(500,345),(450,415),(345,400)]],
 [[(200,95),(285,45),(325,90),(330,170),(285,205),(210,165)],[(330,95),(410,30),(445,60),(535,30),(590,70),(570,145),(520,180),(555,240),(570,330),(520,390),(425,385),(405,310),(430,220),(360,195)],[(210,205),(315,225),(370,320),(340,385),(205,390)]],
 [[(210,100),(330,50),(435,55),(520,70),(535,185),(510,235),(550,260),(565,390),(430,455),(275,395),(180,320),(165,255)]],
 [[(210,200),(315,140),(390,180),(480,140),(490,240),(470,290),(490,340),(455,370),(360,350),(280,345),(200,320)]],
 [[(220,125),(300,105),(440,140),(490,220),(480,380),(300,410),(210,350),(205,230)]],
 [[(245,95),(325,40),(460,80),(535,110),(600,195),(610,300),(560,380),(490,420),(330,445),(210,365),(180,250),(185,165)]],
 [[(220,55),(315,5),(440,20),(500,60),(570,100),(600,205),(610,310),(585,440),(470,475),(315,450),(240,390),(205,270),(190,155)]]]


def polygon_mask(shape,polygons):
    im=Image.new('1',(shape[1],shape[0]));draw=ImageDraw.Draw(im)
    for poly in polygons:draw.polygon(poly,fill=1)
    return np.array(im,dtype=bool,copy=True)


def depth_stats(raw,mask):
    values=raw[mask];valid=(values>0)&(values<65535);v=values[valid].astype(float)/10000
    if not len(values):raise ValueError('Empty ROI')
    result={'pixels':len(values),'zero_fraction':float(np.mean(values==0)),'saturated_fraction':float(np.mean(values==65535)),
        'valid_fraction':float(valid.mean()),'above_0_4m_fraction':float(np.mean(values>4000)),
        'above_1m_fraction':float(np.mean(valid&(values>10000)))}
    for q,name in ((.01,'p01_m'),(.5,'median_m'),(.99,'p99_m')):result[name]=float(np.quantile(v,q)) if len(v) else None
    result['above_1m_depth_sum_share']=float(v[v>1].sum()/v.sum()) if len(v) and v.sum()>0 else 0.
    return result


def edge_maps(rgb,raw):
    # 4x coarsening for diagnostics only; valid-weighted 3x3 local averaging.
    gray=np.asarray(Image.fromarray(rgb).convert('L').resize((160,120),Image.Resampling.BILINEAR),dtype=np.float32)/255
    d=np.asarray(Image.fromarray(raw).resize((160,120),Image.Resampling.NEAREST),dtype=np.float32)
    valid=(d>0)&(d<65535);z=np.where(valid,d/10000,0)
    def smooth(x):return F.avg_pool2d(torch.as_tensor(x).view(1,1,120,160),3,1,1)[0,0].numpy()
    weight=smooth(valid.astype(np.float32));z=smooth(z)/np.maximum(weight,1e-6)
    good=weight>.88
    gx,gy=np.gradient(gray,axis=1),np.gradient(gray,axis=0);r=np.hypot(gx,gy)
    zx,zy=np.gradient(z,axis=1),np.gradient(z,axis=0);g=np.hypot(zx,zy)
    # Exclude invalid-neighbor boundaries from depth edges.
    good &= np.roll(good,1,0)&np.roll(good,-1,0)&np.roll(good,1,1)&np.roll(good,-1,1)
    return r,g,good


def shift_score(rgb_edges,depth_edges,dx=0,dy=0,region=None):
    h,w=depth_edges.shape;ys=slice(max(0,dy),min(h,h+dy));xs=slice(max(0,dx),min(w,w+dx))
    yd=slice(max(0,-dy),min(h,h-dy));xd=slice(max(0,-dx),min(w,w-dx))
    selected=depth_edges[yd,xd].copy()
    if region is not None:selected &= region[yd,xd]
    if selected.sum()<10:return None
    return float(rgb_edges[ys,xs][selected].mean())


def alignment(rgb,raw,region=None):
    r,g,good=edge_maps(rgb,raw)
    good[:8]=False;good[-8:]=False;good[:,:8]=False;good[:,-8:]=False
    if region is not None:good &= np.asarray(Image.fromarray(region).resize((160,120),Image.Resampling.NEAREST),bool)
    if good.sum()<100 or np.count_nonzero(r[good]>1e-4)<25 or np.count_nonzero(g[good]>1e-6)<25:
        raise ValueError('Insufficient valid structure for edge alignment')
    redges=(r>=np.quantile(r[good],.9))&good
    dedges=(g>=np.quantile(g[good],.9))&good
    # Tolerance one coarse pixel = four original pixels. Not a calibrated error.
    nearby=F.max_pool2d(torch.tensor(redges,dtype=torch.float32).view(1,1,120,160),3,1,1)[0,0].numpy()
    zero=shift_score(nearby,dedges,region=good)
    candidates=[(shift_score(nearby,dedges,x,y,good),x,y) for x in range(-6,7) for y in range(-6,7)]
    candidates=[v for v in candidates if v[0] is not None];score,x,y=max(candidates)
    return {'zero_edge_match':zero,'best_edge_match':score,'gain':score-zero,'dx_original_px':x*4,'dy_original_px':y*4,
        'depth_edge_count':int(dedges.sum()),'search_hits_boundary':bool(abs(x)==6 or abs(y)==6)},redges,dedges


def run():
    ROOT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8)
    data=json.loads((DATA/'dataset.json').read_text());source=json.loads((DATA/'image-depth-audit.json').read_text())
    hashes={r['dish_id']:(r['rgb_sha256'],r['depth_sha256']) for r in source}
    results=[];review=[];negatives=[];images=[];depths=[]
    for r in data['rows']:
        folder=RAW/r['dish_id'];assert (sha256(folder/'rgb.png'),sha256(folder/'depth_raw.png'))==hashes[r['dish_id']]
        images.append(np.asarray(Image.open(folder/'rgb.png').convert('RGB')));depths.append(np.asarray(Image.open(folder/'depth_raw.png')))
    for i,(r,rgb,d) in enumerate(zip(data['rows'],images,depths)):
        stats=depth_stats(d,np.ones(d.shape,bool));align,_,_=alignment(rgb,d)
        split_ids=[j for j,row in enumerate(data['rows']) if row['split']==r['split']]
        next_idx=split_ids[(split_ids.index(i)+1)%len(split_ids)]
        neg,_,_=alignment(rgb,depths[next_idx])
        negatives.append({'dish_id':r['dish_id'],'other_dish':data['rows'][next_idx]['dish_id'],**neg})
        results.append({'dish_id':r['dish_id'],'split':r['split'],**stats,**align,'shuffled_zero_edge_match':neg['zero_edge_match']})
        if i%10==0:
            j=i//10;plate=polygon_mask(d.shape,[PLATES[j]]);food=polygon_mask(d.shape,FOODS[j]);food &= plate
            row={'dish_id':r['dish_id'],'index':i,'split':r['split'],'annotation':'single-review coarse RGB envelopes, not semantic ground truth',
                'plate_polygon':PLATES[j],'food_polygons':FOODS[j],
                'plate_area_fraction':float(plate.mean()),'food_envelope_area_fraction':float(food.mean()),
                'outside_plate_area_fraction':float((~plate).mean()),
                'regions':{name:depth_stats(d,mask) for name,mask in [('food_envelope',food),('plate_outside_food_envelope',plate&~food),('outside_plate',~plate)]}}
            row['plate_alignment']=alignment(rgb,d,plate)[0];review.append(row)
        if (i+1)%20==0:print(f'Spatial audit {i+1}/120',flush=True)
    save_csv(ROOT/'all-object-metrics.csv',results);save_csv(ROOT/'negative-pair-alignment.csv',negatives)
    atomic_json(ROOT/'manual-rois.json',review)
    summaries={}
    for split in ('train','val'):
        rows=[r for r in results if r['split']==split]
        summaries[split]={k:float(np.mean([r[k] for r in rows])) for k in ('zero_fraction','saturated_fraction','above_1m_fraction','above_1m_depth_sum_share','zero_edge_match','shuffled_zero_edge_match','gain')}
        summaries[split]['best_abs_shift_median_px']=float(np.median([np.hypot(r['dx_original_px'],r['dy_original_px']) for r in rows]))
        summaries[split]['boundary_hit_fraction']=float(np.mean([r['search_hits_boundary'] for r in rows]))
    for r in data['rows']:
        folder=RAW/r['dish_id'];assert (sha256(folder/'rgb.png'),sha256(folder/'depth_raw.png'))==hashes[r['dish_id']]
    atomic_json(ROOT/'summary.json',{'status':'completed','objects':len(results),'manual_objects':len(review),'splits':summaries,
        'manual_means':{key:float(np.mean([r[key] for r in review])) for key in ('plate_area_fraction','food_envelope_area_fraction','outside_plate_area_fraction')},
        'roi_quality':{region:{key:float(np.mean([r['regions'][region][key] for r in review])) for key in ('zero_fraction','above_1m_fraction','above_1m_depth_sum_share')}
            for region in ('food_envelope','plate_outside_food_envelope','outside_plate')},'model_updates':0,
        'pixel_registration_verified':False,'intrinsics_verified':False,'raw_source_hashes_unchanged':True,
        'config':{'coarse_size':[160,120],'edge_percentile':90,'tolerance_original_px':4,'translation_search_original_px':24,'manual_indices':list(range(0,120,10))},
        'source_sha256':sha256(Path(__file__))})
    render(data,images,depths,review)
    print(json.dumps(summaries),flush=True)


def render(data,images,depths,review):
    os.environ.setdefault('MPLCONFIGDIR',str(Path('.cache/matplotlib').resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    for page in range(3):
        fig,axes=plt.subplots(4,3,figsize=(15,15))
        for axes_row,record in zip(axes,review[page*4:page*4+4]):
            i=record['index'];rgb=images[i];d=depths[i];valid=(d>0)&(d<65535);z=np.where(valid,d/10000,np.nan)
            axes_row[0].imshow(rgb);axes_row[0].add_patch(Polygon(record['plate_polygon'],fill=False,edgecolor='cyan',linewidth=1.5))
            for poly in record['food_polygons']:axes_row[0].add_patch(Polygon(poly,fill=False,edgecolor='red',linewidth=1.5))
            axes_row[0].set_title(record['dish_id']+' RGB + rough ROIs',fontsize=9)
            axes_row[1].imshow(z,vmin=.2,vmax=.5,cmap='viridis');axes_row[1].set_title('Raw depth: display only 0.2-0.5m',fontsize=9)
            _,redges,dedges=alignment(rgb,d)
            overlay=np.zeros((120,160,3));overlay[redges,0]=1;overlay[dedges,1]=1
            axes_row[2].imshow(overlay);a=record['plate_alignment'];axes_row[2].set_title(f"Edges red RGB / green depth; plate best shift ({a['dx_original_px']},{a['dy_original_px']})",fontsize=8)
            for ax in axes_row:ax.axis('off')
        fig.tight_layout();fig.savefig(ROOT/f'roi-depth-edge-review-page{page+1}.png',dpi=125);plt.close(fig)


if __name__=='__main__':run()
