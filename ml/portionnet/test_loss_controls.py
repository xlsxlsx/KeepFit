import unittest

import torch
from torch.nn import functional as F

from .loss_controls import controlled_loss
from .subset_model import objective


class LossControlChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.logits=torch.randn(4,3,requires_grad=True)
        self.logs=torch.rand(4,2,requires_grad=True)
        self.labels=torch.tensor([0,1,2,0]);self.targets=torch.ones(4,2)*100
        self.scales=torch.tensor([200.,220.]);self.outputs=(self.logits,self.logs,None,None)

    def test_baseline_loss_and_gradients_exactly_match_original(self):
        a,_=controlled_loss(self.outputs,self.labels,self.targets,self.scales,'baseline')
        b=objective(self.outputs,self.labels,self.targets,0)
        self.assertTrue(torch.equal(a,b))
        ga=torch.autograd.grad(a,(self.logits,self.logs),retain_graph=True)
        gb=torch.autograd.grad(b,(self.logits,self.logs))
        for x,y in zip(ga,gb):self.assertTrue(torch.equal(x,y))

    def test_lower_cls_changes_only_classification_coefficient(self):
        low,_=controlled_loss(self.outputs,self.labels,self.targets,self.scales,'lower_cls')
        base,_=controlled_loss(self.outputs,self.labels,self.targets,self.scales,'baseline')
        cls=F.cross_entropy(self.logits,self.labels,label_smoothing=.05)
        torch.testing.assert_close(base-low,.75*cls)
        low_grad=torch.autograd.grad(low,self.logits,retain_graph=True)[0]
        base_grad=torch.autograd.grad(base,self.logits)[0]
        torch.testing.assert_close(low_grad,.25*base_grad)

    def test_hybrid_adds_differentiable_physical_term(self):
        hybrid,parts=controlled_loss(self.outputs,self.labels,self.targets,self.scales,'hybrid_reg')
        baseline,_=controlled_loss(self.outputs,self.labels,self.targets,self.scales,'baseline')
        torch.testing.assert_close(hybrid-baseline,.05*parts['normalized_physical_regression'])
        gradient=torch.autograd.grad(parts['normalized_physical_regression'],self.logs)[0]
        self.assertTrue(torch.isfinite(gradient).all());self.assertTrue((gradient<0).all())

    def test_equal_relative_error_large_amount_has_larger_physical_penalty(self):
        values=[]
        for amount in (10.,1000.):
            prediction=torch.full((4,2),amount/2)
            _,parts=controlled_loss((self.logits,torch.log1p(prediction),None,None),self.labels,
                torch.full((4,2),amount),self.scales,'hybrid_reg')
            values.append(float(parts['normalized_physical_regression']))
        self.assertGreater(values[1],values[0]*50)


if __name__=='__main__':unittest.main()
