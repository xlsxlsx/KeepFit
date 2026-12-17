"""Audit shape completion using the exact RGBs, accepted region masks and measured dishes."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import ecustfd_occlusion_completion as experiment
from .common import atomic_json, read_json, sha256

ROOT = experiment.OUTPUT
oc = experiment.oc


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def target_overlap(mask, target):
    ys, xs = np.where(mask)
    box = np.array([xs.min(), ys.min(), xs.max()+1, ys.max()+1])/mask.shape[0]
    cross = np.maximum(0, np.minimum(box[2:],target[2:])-np.maximum(box[:2],target[:2])).prod()
    return cross / (np.prod(box[2:]-box[:2])+np.prod(target[2:]-target[:2])-cross)


def summarize(rows):
    ids = np.array([r['id'] for r in rows])
    by_dish = np.stack([np.mean([r['ape'] for r in rows if r['id']==key], axis=0) for key in sorted(set(ids))])
    return by_dish, {
        'mape':by_dish.mean(0).tolist(), 'images':len(rows), 'dishes':len(by_dish),
        'count_correct':sum(r['count'] for r in rows),'names_correct':sum(r['names'] for r in rows),
        'source_box_recovered_iou50':int(sum(r['overlap']>=.5 for r in rows)),
        'average_source_box_iou_equal_image':float(np.mean([r['overlap'] for r in rows])),
        'within20_ml':int(sum(r['ape'][0]<=20 for r in rows)),
    }


def compare(ref, method):
    assert [r['photo'] for r in ref]==[r['photo'] for r in method]
    old,_=summarize(ref)
    new,report=summarize(method)
    draws=np.random.default_rng(845).integers(len(old),size=(25000,len(old)))
    diff=new-old
    report.update(paired_delta=diff.mean(0).tolist(),
        paired_ci95=np.quantile(diff[draws].mean(1),[.025,.975],axis=0).T.tolist(),
        gained_count=sum(b['count'] and not a['count'] for a,b in zip(ref,method)),
        lost_count=sum(a['count'] and not b['count'] for a,b in zip(ref,method)),
        gained_target_location=int(sum(b['overlap']>=.5>a['overlap'] for a,b in zip(ref,method))),
        lost_target_location=int(sum(a['overlap']>=.5>b['overlap'] for a,b in zip(ref,method))),
        same_amounts=sum(np.array_equal(a['pred'],b['pred']) for a,b in zip(ref,method)),
        mae_increase_volume_photos=int(sum(b['ape'][0]>a['ape'][0]+1.e-8 for a,b in zip(ref,method))),
        mae_decrease_volume_photos=int(sum(b['ape'][0]<a['ape'][0]-1.e-8 for a,b in zip(ref,method))),
        abs_prediction_drift_ml_g_max=np.max([abs(a['pred']-b['pred']) for a,b in zip(ref,method)],axis=0).tolist())
    return report


def run():
    cv2.setNumThreads(1)
    source=oc.crop.source
    _, files, _=source.dataset.package()
    book_bytes=(source.release.AUDIT/'ecustfd-density.xls').read_bytes()
    assert source.release.git_hash(book_bytes)==source.release.author_release(source.release.AUDIT)[1]['density.xls']['sha']
    book=source.release.labels(book_bytes)
    report=read_json(ROOT/'results.json')
    lock=read_json(ROOT/'training-lock.json')
    assert report['lock']==sha256(ROOT/'training-lock.json') and lock['source']==sha256(experiment.__file__)
    assert lock['choice']==min(lock['pixel_mae_food'],key=lock['pixel_mae_food'].get)
    _,first,source_pixels,_=source.load(fold_pool=True)
    repeat,more,_=oc.crop.repeat.extra(first)
    prior=read_rows(oc.OUTPUT/'predictions.csv')
    prior_replay={(r['photo'],r['condition']):r for r in prior}
    initial=read_rows(oc.size.OUTPUT/'per-dish-exclusion-predictions.csv')
    initial_by_photo={r['photo']:r for r in initial}
    results={}
    for phase,base,pixels in [('first',first,source_pixels),('repeat',repeat,more)]:
        path=ROOT/(phase+'-predictions.csv')
        assert sha256(path)==report['phases'][phase]['ledger']
        recorded=read_rows(path)
        _,perturbed,plans=oc.treatments(base,pixels)
        interventions={(p['photo'],p['condition']):p for p in plans}
        proposal=read_json(ROOT/phase/'rgb-proposals.json')['plan']
        rgb_indices={(Path(k).name,v):i for i,(k,v) in enumerate(zip(proposal['names'],proposal['blobs']))}
        assert len(rgb_indices)==len(proposal['blobs'])
        features=ROOT/phase/'crops'/'crop-features.npz'
        assert sha256(features)==read_json(features.with_suffix('.json'))['sha256']
        with np.load(features) as table:
            accepted=defaultdict(list)
            for key in table['keys']:
                i,code=str(key).split(':')
                mask=np.unpackbits(np.frombuffer(bytes.fromhex(code),'u1')).reshape(24,24).astype(bool)
                accepted[int(i)].append(mask)
        stats=defaultdict(list)
        evaluated=set()
        uncertainty=set()
        cache={}
        for r in recorded:
            name,arm,method=r['photo'],r['condition'],r['repair']
            key=(name,arm)
            if key not in cache:
                image=cv2.imdecode(np.frombuffer(perturbed[arm+'/'+name],'u1'),cv2.IMREAD_COLOR)
                rect=experiment.flat_rectangle(image)
                candidates=None
                if rect is not None:
                    _,flipped=experiment.sides(image,rect)
                    candidates=experiment.repairs(image,rect,flipped)
                cache[key]=(image,rect,candidates)
            image,rect,candidates=cache[key]
            assert (r['rectangle_detected']=='True')==(rect is not None)
            apply=rect is not None and method!='untreated' and (method=='always' or float(r['food_probability'])>=lock['gate'])
            assert (r['repair_applied']=='True')==apply
            data=perturbed[arm+'/'+name]
            if apply:
                new=image.copy()
                left,top,right,bottom=rect
                option=experiment.METHODS.index('ellipse' if method=='ellipse' else lock['choice'])
                new[top:bottom,left:right]=candidates[option]
                ok,encoded=cv2.imencode('.png',new,[cv2.IMWRITE_PNG_COMPRESSION,1])
                assert ok
                data=encoded.tobytes()
            index=rgb_indices[(Path(name).name,source.release.git_hash(data))]
            evaluated.add(index)
            target=np.array(interventions[key]['target_box'])/np.tile(image.shape[:2][::-1],2)
            best=max((target_overlap(m,target) for m in accepted[index]),default=0.)
            original_names=[v['food_class'] for v in book[r['id']]]
            _,_,ann=source.release.boxes(files['Annotations/'+Path(name).stem+'.xml'])
            if Counter(original_names)!=Counter(v['name'] for v in ann if v['name'] not in source.release.COINS):
                uncertainty.add(name)
            y=np.array([[i['volume_ml'],i['mass_g']] for i in book[r['id']]]).sum(0)
            np.testing.assert_allclose([float(r['actual_ml']),float(r['actual_g'])],y)
            assert Counter(r['expected'].split('|'))==Counter(original_names)
            pred=np.array([float(r['prediction_ml']),float(r['prediction_g'])])
            count=len(r['guessed'].split('|'))
            assert count==max(len(accepted[index]),1)
            if method=='untreated' and (phase=='first' or arm=='original'):
                if phase=='first':
                    previous=prior_replay[key]
                    old=[float(previous[k]) for k in ('prediction_ml','prediction_g')]
                    assert previous['guessed']==r['guessed']
                else:
                    previous=initial_by_photo[name]
                    old=[float(previous[k]) for k in ('selected_ml','selected_g')]
                    assert previous['selected_labels']==r['guessed']
                np.testing.assert_allclose(pred,old,rtol=0,atol=.1)
            stats[arm,method].append({'id':r['id'],'photo':name,'pred':pred,'angle':r['angle'],
                    'ape':100*abs(pred-y)/y,'overlap':best,'count':count==len(original_names),
                    'names':Counter(r['guessed'].split('|'))==Counter(original_names)})
        assert len(evaluated)==len(rgb_indices)
        evidence={}
        for (arm,method),rows in stats.items():
            base_rows=stats[arm,'untreated']
            values=compare(base_rows,rows)
            historical=report['phases'][phase]['scores'][arm][method]
            np.testing.assert_allclose(values['paired_ci95'],historical['delta_ci95'])
            np.testing.assert_allclose(values['mape'],historical['mape_ml_g'])
            assert (values['count_correct'],values['names_correct'])==(historical['correct_count'],historical['both_names'])
            if arm=='food40' and method=='selected':
                if uncertainty:
                    removed={r['id'] for r in rows if r['photo'] in uncertainty}
                    for field,filter_fn in [('exclude_disputed_photo',lambda r:r['photo'] not in uncertainty),
                                             ('exclude_entire_disputed_dish',lambda r:r['id'] not in removed)]:
                        values[field]=compare([r for r in base_rows if filter_fn(r)],[r for r in rows if filter_fn(r)])
                values['by_angle']={v:compare([r for r in base_rows if r['angle']==v],[r for r in rows if r['angle']==v])
                                    for v in ('top','side')}
            evidence.setdefault(arm,{})[method]=values
        results[phase]={'input_rows':len(recorded),'verified_distinct_rgb':len(evaluated),
            'xml_workbook_name_conflicts':sorted(uncertainty),'arms':evidence}
        score=evidence['food40']['selected']
        print(phase,len(recorded),score['mape'],score['paired_ci95'],score['source_box_recovered_iou50'],
              score['gained_target_location'],score['lost_target_location'],score.get('exclude_disputed_photo',{}).get('mape'),flush=True)
    atomic_json(ROOT/'verification.json',{'source':sha256(__file__),'workbook_blob':source.release.git_hash(book_bytes),
                'metric':'visible-component SAM bounding box vs smaller box in original XML; IoU >= 0.5 independent of name',
                'portions_result':sha256(ROOT/'results.json'),'phases':results})


if __name__=='__main__':
    run()
