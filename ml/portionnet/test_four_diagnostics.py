import unittest

import torch
from torch.nn import functional as F

from .four_diagnostics import error_metrics,bn_diagnostics
from .subset_model import objective


class DiagnosticChecks(unittest.TestCase):
    def test_signed_error_metrics(self):
        rows=[{'volume_ml':12.,'true_volume_ml':10.,'energy_kcal':15.,'true_energy_kcal':20.},
              {'volume_ml':6.,'true_volume_ml':10.,'energy_kcal':25.,'true_energy_kcal':20.}]
        r=error_metrics(rows)
        self.assertEqual(r['volume_ml']['mae'],3)
        self.assertEqual(r['volume_ml']['bias'],-1)
        self.assertEqual(r['energy_kcal']['underprediction_fraction'],.5)

    def test_gradient_component_weights_match_training_objective(self):
        torch.manual_seed(3)
        logits=torch.randn(8,4);logs=torch.rand(8,2)*5;labels=torch.arange(8)%4;targets=torch.rand(8,2)*500
        truth=torch.log1p(targets)
        cls=F.cross_entropy(logits,labels,label_smoothing=.05)
        reg=[F.l1_loss(logs[:,i],truth[:,i])+F.huber_loss(logs[:,i],truth[:,i],delta=.5) for i in range(2)]
        torch.testing.assert_close(cls+.05*reg[0]+.05*reg[1],objective((logits,logs,None,None),labels,targets,0))

    def test_bn_diagnostic_restores_every_parameter_and_buffer(self):
        torch.set_num_threads(4)
        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__();self.bn=torch.nn.BatchNorm1d(4);self.cls=torch.nn.Linear(4,3);self.reg=torch.nn.Linear(4,2)
            def predict_features(self,x):
                x=self.bn(x)
                return self.cls(x),F.softplus(self.reg(x)),None,None
        torch.manual_seed(4);model=Probe().eval();original={k:v.clone() for k,v in model.state_dict().items()}
        data={'rows':[{'object_id':str(i),'split':'train' if i<48 else 'val','label':i%3,'targets':[10.,20.]} for i in range(64)]}
        def restore():model.load_state_dict(original)
        r=bn_diagnostics(model,torch.randn(64,4),data,list(range(48)),restore)
        self.assertEqual(len(r['ema_train_only_order_sensitivity']),3)
        self.assertEqual(len(r['bn_layers']),1)
        for k,v in model.state_dict().items():torch.testing.assert_close(v,original[k],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
