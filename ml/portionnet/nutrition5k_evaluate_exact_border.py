"""Score a one-photo border reader using identical RGB bytes as the only prediction cache key."""

import csv
from hashlib import sha256 as digest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from . import nutrition5k_zoom_exact_border as border
from . import nutrition5k_verify_zoom_restore as audit
from .common import atomic_json,read_json,sha256
from .compare_subset import save_csv


restore=border.previous
OUT=restore.OUTPUT


def fingerprint(rgb):
    h=digest()
    h.update(np.asarray(rgb.shape,dtype='<i8').tobytes())
    h.update(np.ascontiguousarray(rgb))
    return h.hexdigest()


def image_from_box(a,box):
    x,y,r,b=box
    return a[y:b,x:r]


def run():
    torch.set_num_threads(2)
    train,held,_,dates=restore.images.cohorts()
    partial=read_json(OUT/'border-results.json')
    old=audit.table(OUT/'border-predictions.csv',partial['ledger'])
    previous={(r['condition'],r['image']):float(r['predicted_kcal']) for r in old}
    known=read_json(restore.zoom.external.OUTPUT/'results.json')
    reference=audit.table(restore.zoom.external.OUTPUT/'single-photo-kcal.csv',known['ledger'])
    unchanged={r['dish']:float(r['predicted_kcal']) for r in reference}
    source_ids=read_json(OUT/'selection.json')['source_rgb']
    paths={p.parent.name:p for p in restore.study.real.ROOT.glob('nutrition5k*/imagery/*/rgb.png') if p.parent.name in set(held)}
    cache={}
    entries=[]
    files={}
    evidence={}
    lock=OUT/'exact-protocol.json'
    atomic_json(lock,{'source':sha256(__file__),'recognition_code':sha256(border.__file__),
        'fallback_code':sha256(restore.__file__),'parent_energy':sha256(restore.model.OUTPUT/'training-lock.json'),
        'note':'Only one decoded input and its pixel values determine the crop. Prediction memoization uses RGB shape and bytes.'})
    with TemporaryDirectory(dir=OUT) as tmp:
        def add(k,tag,a,original):
            # Stage the previously evaluated image by actual shape and pixels to avoid another GPU call.
            if (tag,k) in previous:
                old_box=(0,0,a.shape[1],a.shape[0]) if tag=='jpeg-before' else restore.recognized_box(a)
                old_input=image_from_box(a,old_box)
                cache[fingerprint(old_input)]=previous[tag,k]
            rect=(0,0,a.shape[1],a.shape[0]) if tag=='jpeg-before' else border.recognized_box(a)
            rgb=image_from_box(a,rect)
            h=fingerprint(rgb)
            if h not in cache and h not in files:
                files[h]=Path(tmp)/(h+'.png')
                Image.fromarray(rgb).save(files[h],compress_level=1)
                evidence[h]=sha256(files[h])
            entries.append({'dish':k,'condition':tag,'x':rect[0],'y':rect[1],'right':rect[2],'bottom':rect[3],
                'border_detected':rect!=(0,0,a.shape[1],a.shape[0]),'restored_rgb_sha256':h,
                'matches_source_pixels':np.array_equal(original,rgb)})
        for k in held:
            assert sha256(paths[k])==source_ids[k]
            with Image.open(paths[k]) as im:
                a=np.array(im.convert('RGB'))
            cache[fingerprint(a)]=unchanged[k]
            add(k,'original',a,a)
            for tag,frac,mode in [('pad75',.75,'median'),('pad60',.60,'median'),('edge75',.75,'edge'),
                                  ('unseen68edge',.68,'edge'),('unseen82flat',.82,'median')]:
                add(k,tag,np.asarray(restore.stress.render(a,frac,mode)),a)
            direct,jpeg=restore.lossy(a)
            add(k,'small-file',direct,a)
            add(k,'jpeg-before',jpeg,a)
            add(k,'jpeg-after',jpeg,a)
        phone=restore.model.source.external
        phone_rows=read_json(phone.OUTPUT/'preflight.json')['samples']
        for r in phone_rows:
            k=str(r['dish_id'])
            path=Path(tmp)/('mobile-'+k+'.png')
            restore.model.source.read_rgb(r,path)
            with Image.open(path) as im:
                a=np.array(im.convert('RGB'))
            cache[fingerprint(a)]=unchanged[k]
            add(k,'original-phone',a,a)
        needed=[h for h in files if h not in cache]
        if needed:
            folder=OUT/'exact-features'
            folder.mkdir(exist_ok=True)
            hashes={k:evidence[k] for k in needed}
            with patch.object(restore.study.plate,'OUTPUT',folder),patch.object(restore.model.recipe,'OUTPUT',folder):
                feats=restore.study.plate.extract(needed,files,hashes)
                recipe,flip=restore.model.recipe.image_features(needed,files,hashes)
            feats.update({'recipe':recipe,'mirror-average':(recipe+flip)/2})
            trained=restore.model.source.training_features(train)
            x={k:np.concatenate((v,feats[k])) for k,v in trained.items()}
            measured,bad=restore.study.real.food_records(set(train))
            assert not bad
            y=restore.study.mass.targets(train,measured)
            setup=read_json(restore.model.OUTPUT/'training-lock.json')
            forecasts=restore.model.compare(x,np.arange(len(train)),len(train)+np.arange(len(needed)),y,dates,setup['setup'])
            cache.update(zip(needed,forecasts[tuple(setup['locked'])],strict=True))
    for r in entries:
        r['predicted_kcal']=float(cache[r['restored_rgb_sha256']])
    ledger=OUT/'exact-border-predictions.csv'
    save_csv(ledger,entries)
    truth=audit.photographed_labels({r['dish'] for r in entries})
    summary={}
    for tag in sorted({r['condition'] for r in entries}):
        rows=[r for r in entries if r['condition']==tag and r['dish'] in truth]
        y=np.array([truth[r['dish']] for r in rows])
        p=np.array([r['predicted_kcal'] for r in rows])
        original=np.array([unchanged[r['dish']] for r in rows])
        summary[tag]={'n':len(rows),'matched_original':sum(r['matches_source_pixels'] for r in rows),
            'detected':sum(r['border_detected'] for r in rows),**restore.model.source.score(y,p),
            'paired_drift_kcal':float(abs(p-original).mean())}
    # These renders had no digital border added in this experiment.
    d=audit.Development.load(audit.PREPARED)
    a=d.rgb_cache()
    selected=[(int(i),int(j)) for i in d.val for j in d.view_indices[i]
              if border.recognized_box(a[j])!=(0,0,a[j].shape[1],a[j].shape[0])]
    atomic_json(OUT/'exact-border-results.json',{'protocol':sha256(lock),'ledger':sha256(ledger),'outcomes':summary,
        'native_metafood_views':len(d.val)*d.view_indices.shape[1],'native_metafood_flagged':len(selected),
        'flagged_foods':len({i for i,j in selected}),'newly_inferred_pixel_hashes':len(needed)})
    print(summary,flush=True)


if __name__=='__main__':
    run()
