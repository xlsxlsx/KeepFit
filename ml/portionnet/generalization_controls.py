"""Single-factor RGB controls for data amount, finite augmentation and head size."""
import hashlib
import math

import numpy as np
import torch
from PIL import ImageEnhance,ImageOps

from .dataset import MergedBatchSampler
from .subset_model import SubsetNet,mlp


class SmallHeadNet(SubsetNet):
    def __init__(self,classes):
        super().__init__(classes)
        self.classifier=mlp([256,64,classes])
        self.volume=mlp([256,64,1],batchnorm=True)
        self.energy=mlp([257,64,1],batchnorm=True)


class NarrowHeadNet(SubsetNet):
    """Only hidden widths change; head depths and BN placements are preserved."""
    def __init__(self,classes,factor):
        if factor not in (.5,.25):raise ValueError('Supported width factors are .5 and .25')
        super().__init__(classes)
        width=lambda n:int(n*factor)
        self.classifier=mlp([256,width(256),width(128),classes])
        self.volume=mlp([256,width(256),width(128),1],batchnorm=True)
        self.energy=mlp([257,width(512),width(256),width(128),1],batchnorm=True)


def head_signature(model):
    result={}
    for name in ('classifier','volume','energy'):
        layers=[]
        for layer in getattr(model,name):
            entry={'type':type(layer).__name__}
            if isinstance(layer,torch.nn.Linear):
                entry.update(in_features=layer.in_features,out_features=layer.out_features,bias=layer.bias is not None)
            elif isinstance(layer,torch.nn.BatchNorm1d):
                entry.update(num_features=layer.num_features,eps=layer.eps,momentum=layer.momentum,
                             affine=layer.affine,track_running_stats=layer.track_running_stats)
            elif isinstance(layer,torch.nn.ReLU):entry['inplace']=layer.inplace
            layers.append(entry)
        result[name]={'layers':layers,'parameters':sum(p.numel() for p in getattr(model,name).parameters())}
    return result


def nested_subsets(data):
    full=[i for i,r in enumerate(data['rows']) if r['split']=='train']
    classes=sorted({data['rows'][i]['class_name'] for i in full})
    ordered={c:sorted([i for i in full if data['rows'][i]['class_name']==c],
                     key=lambda i:hashlib.sha256(('subset42:'+data['rows'][i]['object_id']).encode()).hexdigest()) for c in classes}
    counts={c:1 for c in classes};result={}
    for target in (158,237):
        while sum(counts.values())<target:
            available=[c for c in classes if counts[c]<len(ordered[c])]
            name=max(available,key=lambda c:(len(ordered[c])*target/len(full)-counts[c],c))
            counts[name]+=1
        selected={i for c in classes for i in ordered[c][:counts[c]]}
        result[target]=[i for i in full if i in selected]
    result[len(full)]=full
    assert set(result[158])<=set(result[237])<=set(result[len(full)])
    return result


def budget_batches(selected,full_count,seed):
    """Same 316 sample slots and 20 optimizer updates per epoch at all sizes."""
    if len(selected)==full_count:
        return [[selected[i] for i in batch] for batch in MergedBatchSampler(full_count,16,seed)]
    generator=torch.Generator().manual_seed(seed)
    order=[]
    while len(order)<full_count:
        order.extend(selected[i] for i in torch.randperm(len(selected),generator=generator).tolist())
    order=order[:full_count]
    assert set(selected)<=set(order)
    return [order[i:i+16] for i in range(0,full_count,16)]


def augment_image(image,object_id,view):
    digest=hashlib.sha256(f'augmentation42:{object_id}:{view}'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
    parameters={'brightness':float(rng.uniform(.85,1.15)),'contrast':float(rng.uniform(.85,1.15)),
                'saturation':float(rng.uniform(.9,1.1)),'flip':bool(rng.integers(2))}
    output=image.copy()
    if parameters['flip']:output=ImageOps.mirror(output)
    output=ImageEnhance.Brightness(output).enhance(parameters['brightness'])
    output=ImageEnhance.Contrast(output).enhance(parameters['contrast'])
    output=ImageEnhance.Color(output).enhance(parameters['saturation'])
    return output,parameters


def core_hash(model):
    h=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        if not key.startswith(('vit.','resnet.','classifier.','volume.','energy.')):
            h.update(key.encode()+value.cpu().numpy().tobytes())
    return h.hexdigest()


def active_parameter_count(model):
    return sum(p.numel() for name,p in model.named_parameters() if p.requires_grad and not name.startswith(('points.','geometry.')))
