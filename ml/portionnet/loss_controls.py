"""Predeclared independent changes to task weighting and physical-error loss."""
import torch
from torch.nn import functional as F

from .subset_model import objective

ARMS={'baseline':{'classification_weight':1.,'physical_weight':0.},
      'lower_cls':{'classification_weight':.25,'physical_weight':0.},
      'hybrid_reg':{'classification_weight':1.,'physical_weight':.5}}


def controlled_loss(outputs,labels,targets,scales,arm):
    options=ARMS[arm];logits,logs,_,_=outputs
    if scales.shape!=(2,) or not torch.isfinite(scales).all() or (scales<=0).any():
        raise ValueError('Expected positive training-only target scales')
    cls=F.cross_entropy(logits,labels,label_smoothing=.05)
    expected=torch.log1p(targets)
    log_reg=F.l1_loss(logs,expected)+F.huber_loss(logs,expected,delta=.5)
    amounts=torch.expm1(logs)
    physical=F.l1_loss(amounts/scales,targets/scales)+F.huber_loss(amounts/scales,targets/scales,delta=.5)
    loss=objective(outputs,labels,targets,0) if arm=='baseline' else (
        options['classification_weight']*cls+.1*(log_reg+options['physical_weight']*physical))
    return loss,{'classification_ce':cls,'log_regression':log_reg,'normalized_physical_regression':physical}
