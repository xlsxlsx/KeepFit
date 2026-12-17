"""Matched teachers with optional source-coordinate scale; never RGB deployment."""
import torch
from torch import nn
from torch.nn import functional as F

from .subset_model import SubsetNet


def fit_log_scaler(native, train_ids):
    if not torch.isfinite(native).all() or (native<=0).any():
        raise ValueError('Scale features must be positive finite native lengths')
    log=native.log()
    mean=log[train_ids].mean(0)
    std=log[train_ids].std(0,unbiased=False).clamp_min(1e-6)
    return mean,std


class ScaleTeacher(SubsetNet):
    def __init__(self, classes):
        super().__init__(classes)
        # Identical parameters in both arms. A zero input maps to exact zero.
        self.scale_encoder=nn.Sequential(nn.Linear(4,64,bias=False),nn.ReLU(),nn.Linear(64,256,bias=False))

    def teacher_features(self, encoded, points, scale):
        rgb=self.rgb(encoded)
        p=self.points(points.transpose(1,2))
        geometry=self.geometry(torch.cat([p.amax(2),p.mean(2)],1))+self.scale_encoder(scale)
        ra,_=self.attention(rgb.unsqueeze(1),geometry.unsqueeze(1),geometry.unsqueeze(1),need_weights=False)
        ga,_=self.attention(geometry.unsqueeze(1),rgb.unsqueeze(1),rgb.unsqueeze(1),need_weights=False)
        fused=self.fusion(torch.cat([self.rgb_norm(rgb+ra.squeeze(1)),self.geo_norm(geometry+ga.squeeze(1))],1))
        volume=F.softplus(self.volume(fused))
        energy=F.softplus(self.energy(torch.cat([fused,volume],1)))
        return self.classifier(fused),torch.cat([volume,energy],1),None,None
