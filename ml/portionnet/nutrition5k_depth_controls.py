"""2x2 depth aggregation/spatial controls; immutable historical training runner."""
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .common import atomic_json,fingerprint,sha256
from .nutrition5k_pilot import shuffled_depth
from .nutrition5k_pilot_data import OUT,ROOT

RUN=Path('models/portionnet/runs/nutrition5k-depth-controls-v1')
ARMS=('rgb','original','valid_mean','shared_space','valid_shared','shuffled_valid_shared')


def descriptor(raw,valid_mean=False,shared_space=False):
    raw=np.asarray(raw);assert raw.ndim==2 and raw.dtype==np.uint16
    valid=((raw>0)&(raw<65535)).astype(np.float32)
    # Preserve historical float32 operation order for exact reference replay.
    value=(np.where(valid>0,raw,0).astype(np.float32)/10000)/.4
    if shared_space:
        h,w=raw.shape;side=max(h,w);top=(side-h)//2;left=(side-w)//2
        padded=np.zeros((side,side),np.float32);mask=padded.copy()
        padded[top:top+h,left:left+w]=value;mask[top:top+h,left:left+w]=valid
        value,valid=padded,mask
    def pool(x):return np.asarray(Image.fromarray(x).resize((8,8),Image.Resampling.BOX))
    numerator=pool(value);fraction=pool(valid)
    if valid_mean:numerator=np.divide(numerator,fraction,out=np.zeros_like(numerator),where=fraction>0)
    return np.concatenate((numerator.flatten(),fraction.flatten())).astype(np.float32)


def run():
    from .depth_control_trial import trial
    RUN.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8)
    data=json.loads((OUT/'dataset.json').read_text());device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rgb=torch.from_numpy(np.load('models/portionnet/runs/nutrition5k-pilot-v1/rgb-features.npy',allow_pickle=False)).to(device)
    features={name:[] for name in ('original','valid_mean','shared_space','valid_shared')}
    for r in data['rows']:
        with Image.open(ROOT/'imagery'/r['dish_id']/'depth_raw.png') as im:raw=np.asarray(im)
        for arm in features:features[arm].append(descriptor(raw,arm in ('valid_mean','valid_shared'),arm in ('shared_space','valid_shared')))
    arrays={arm:np.stack(v) for arm,v in features.items()}
    # Original preprocessing has to be bitwise identical before any training.
    assert np.array_equal(arrays['original'],np.load(OUT/'depth-descriptors.npy'))
    for arm,values in arrays.items():np.save(RUN/f'{arm}-descriptors.npy',values,allow_pickle=False)
    config={'date':'2026-11-18','data_fingerprint':data['fingerprint'],'seeds':[7,13,2023],'epochs':50,'arms':list(ARMS),
        'feature_sha256':{arm:sha256(RUN/f'{arm}-descriptors.npy') for arm in arrays},
        'rgb_sha256':sha256(Path('models/portionnet/runs/nutrition5k-pilot-v1/rgb-features.npy')),
        'source_sha256':{p.name:sha256(p) for p in [Path(__file__),Path('ml/portionnet/depth_control_trial.py'),Path('ml/portionnet/nutrition5k_pilot.py')]},
        'changes':'2x2: sum(valid*depth)/all pixels versus /valid pixels; stretch versus centered square pad; 128 dims in all cases',
        'no_translation':True,'official_test_evaluations':0,
        'limits':'same 90/30 development pilot, exploratory repeated validation, no new blind test'}
    if (RUN/'config.json').exists():assert json.loads((RUN/'config.json').read_text())==config
    else:atomic_json(RUN/'config.json',config)
    stamp=fingerprint(config);records=[]
    for seed in (7,13,2023):
        for arm in ARMS:
            depth=torch.from_numpy(arrays['original'] if arm=='rgb' else arrays['valid_shared'] if arm=='shuffled_valid_shared' else arrays[arm]).to(device)
            if arm=='shuffled_valid_shared':depth=shuffled_depth(depth,data)
            record=trial(data,rgb,depth,seed,arm,stamp);records.append(record)
            if arm in ('rgb','original'):
                historical='rgb' if arm=='rgb' else 'rgbd'
                old=Path(f'models/portionnet/runs/nutrition5k-pilot-v1/{historical}-seed{seed}/history.json')
                assert json.loads(old.read_text())==json.loads((RUN/f'{arm}-seed{seed}/history.json').read_text()),'Historical trajectory differs'
            atomic_json(RUN/'progress.json',{'completed':len(records),'records':records})
    atomic_json(RUN/'summary.json',{'status':'completed','records':records,'original_descriptor_exact':True,'reference_trajectories_exact':True,'official_test_evaluations':0})


if __name__=='__main__':run()
