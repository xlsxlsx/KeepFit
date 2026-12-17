"""Validation-only teacher/student diagnostic; no weight updates or model selection."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import ViT_B_16_Weights, ResNet18_Weights

from .common import atomic_json
from .subset_model import SubsetNet
from .subset_experiment import load_arrays


def diagnose(root, raw):
    torch.set_num_threads(8)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data=json.loads((root/'dataset.json').read_text())
    model=SubsetNet(len(data['labels']))
    model.vit.load_state_dict({k:v for k,v in ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict().items() if not k.startswith('heads.')})
    model.resnet.load_state_dict({k:v for k,v in ResNet18_Weights.IMAGENET1K_V1.get_state_dict().items() if not k.startswith('fc.')})
    model.to(device)
    _,features,points=load_arrays(raw,data,model,device,16)
    ids=[i for i,r in enumerate(data['rows']) if r['split']=='val']
    truth=np.asarray([data['rows'][i]['targets'] for i in ids])
    labels=np.asarray([data['rows'][i]['label'] for i in ids])
    records=[]
    for seed in (7,13,2023):
        for arm in ('geometry_no_distill','geometry_distill'):
            checkpoint=torch.load(root/f'{arm}-seed{seed}'/'best.pt',map_location=device,weights_only=False)
            model.load_state_dict(checkpoint['model_without_frozen_backbones'],strict=False)
            model.eval()
            modes={}
            with torch.no_grad():
                for mode in (False,True):
                    predictions,classes=[],[]
                    for start in range(0,len(ids),16):
                        batch=ids[start:start+16]
                        logits,logs,_,_=model.predict_features(features[batch],points[batch] if mode else None,mode)
                        predictions.extend(torch.expm1(logs).cpu().tolist())
                        classes.extend(logits.argmax(1).cpu().tolist())
                    errors=np.abs(np.asarray(predictions)-truth).mean(0)
                    modes['with_real_points' if mode else 'rgb_only']={
                        'volume_mae_ml':float(errors[0]),'energy_mae_kcal':float(errors[1]),
                        'top1':float(np.mean(np.asarray(classes)==labels))}
                _,_,adapter,teacher=model.predict_features(features[ids],points[ids],True)
                alignment={'mse':float(F.mse_loss(adapter,teacher)),
                           'cosine':float(F.cosine_similarity(adapter,teacher).mean()),
                           'adapter_norm':float(adapter.norm(dim=1).mean()),
                           'teacher_norm':float(teacher.norm(dim=1).mean()),
                           'teacher_mean_feature_std':float(teacher.std(dim=0).mean())}
            records.append({'seed':seed,'arm':arm,'validation':modes,'alignment':alignment})
    atomic_json(root/'geometry-diagnostics.json',{'scope':'validation only, existing selected checkpoints, no retraining',
                 'records':records})
    print(json.dumps(records))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('models/portionnet/runs/mfp3d-controlled-long50-v1'))
    p.add_argument('--raw',type=Path,default=Path('data/raw/metafood3d-mfp3d'))
    args=p.parse_args()
    os.environ.setdefault('TORCH_HOME',str(Path('.cache/portionnet-weights').resolve()))
    diagnose(args.root,args.raw)
