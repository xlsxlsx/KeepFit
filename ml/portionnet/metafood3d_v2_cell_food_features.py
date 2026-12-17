"""Align frozen visual patch descriptors with the 16x16 original-view scan target."""

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from . import metafood3d_v2_landmark_pairs as land
from .common import atomic_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED


OUTPUT = land.OUTPUT.parent/'portionnet-cell-food-mixture-v1'


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    ids, slots, receipt = land.signed_rows(data)
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    digest = sha256(land.weights.CHECKPOINT)
    if digest != land.dino.HF_SHA:
        raise ValueError('Encoder checkpoint changed.')
    model = land.dino.load_model(land.weights.CHECKPOINT, land.weights.SOURCE, torch.device('cuda'), torch.bfloat16)
    rng = np.random.default_rng(304)
    proj = torch.as_tensor(rng.standard_normal((land.dino.DIMENSION, 128)).astype('f'), device='cuda')
    raw = data.rgb_cache()
    mu = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    batches = []
    for start in range(0,len(ids),20):
        images = []
        for frame in raw[data.view_indices[ids[start:start+20], slots[start:start+20]]]:
            y,x = np.nonzero(frame.max(-1)>2)
            crop = frame[y.min():y.max()+1,x.min():x.max()+1]
            images.append(np.asarray(Image.fromarray(crop).resize((224,224),Image.Resampling.BILINEAR)))
        pixels = torch.from_numpy(np.stack(images)).to('cuda').permute(0,3,1,2)
        net = model.forward_features(((pixels.float()/255-mu)/sd).bfloat16())
        tokens = F.normalize(net['x_norm_patchtokens'].float()@proj,dim=-1)
        if tokens.shape[1]!=16*16:
            raise ValueError('Patch and registered photo grids disagree.')
        batches.append(tokens.cpu().half().numpy())
    OUTPUT.mkdir(parents=True,exist_ok=True)
    file = OUTPUT/'cell-descriptors.npz'
    np.savez_compressed(file, ids=ids, slots=slots, tokens=np.concatenate(batches))
    atomic_json(OUTPUT/'features.json',{'dataset':data.fingerprint,'sha256':sha256(file),'code':sha256(__file__),
        'encoder':digest,'signed_slots':receipt,'development_images':len(data.val)*20,'historical_test_images':0,
        'grid':'16 by 16 on exact original-photo foreground bounding rectangle; 128 fixed random projections'})


if __name__=='__main__':
    run()
