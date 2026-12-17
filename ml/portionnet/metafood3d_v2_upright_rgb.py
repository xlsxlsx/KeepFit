"""Encode one photograph at its four lossless in-plane quarter turns."""

from pathlib import Path
import sys

import numpy as np
import torch

from . import metafood3d_v2_landmark_pairs as land
from .common import atomic_json,sha256
from .metafood3d_v2_under30 import Development,PREPARED


OUTPUT = land.OUTPUT.parent/'portionnet-single-upright-v1'


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    data=Development.load(PREPARED)
    ids,slots,receipt=land.signed_rows(data)
    frames=data.view_indices[ids,slots]
    raw=data.rgb_cache()
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    digest=sha256(land.weights.CHECKPOINT)
    if digest!=land.dino.HF_SHA:
        raise ValueError('Image encoder checkpoint changed.')
    encoder=land.dino.load_model(land.weights.CHECKPOINT,land.weights.SOURCE,torch.device('cuda'),torch.bfloat16)
    mu=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    bank=[]
    for start in range(0,len(frames),12):
        rgb=np.stack([land.canonical(raw[i])[0] for i in frames[start:start+12]])
        x=torch.as_tensor(rgb,device='cuda').permute(0,3,1,2)
        x=((x.float()/255.-mu)/sd).bfloat16()
        batch=[]
        for turn in range(4):
            state=encoder.forward_features(torch.rot90(x,turn,(-2,-1)))
            batch.append(state['x_norm_clstoken'].float().cpu().numpy())
        bank.append(np.stack(batch,1))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    archive=OUTPUT/'rotated-crops.npz'
    np.savez_compressed(archive,ids=ids,slots=slots,features=np.concatenate(bank).astype(np.float16))
    atomic_json(OUTPUT/'features.json',{'dataset':data.fingerprint,'sha256':sha256(archive),
            'script_sha256':sha256(__file__),'weights_sha256':digest,'training_slots_sha256':receipt,
            'source_images':len(frames),'turns':[0,90,180,270],'historical_test_rows':0})
    print('Four in-plane turns encoded for',len(frames),'original photographs.',flush=True)


if __name__=='__main__':
    run()
