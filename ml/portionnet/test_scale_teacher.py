"""Protect scale ablation isolation and train-only preprocessing."""
import unittest

import torch

from .scale_teacher import ScaleTeacher,fit_log_scaler


class TeacherScaleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(42)
        cls.model=ScaleTeacher(3).eval()

    def test_constant_zero_is_exactly_zero(self):
        output=self.model.scale_encoder(torch.zeros(4,4))
        self.assertTrue(torch.equal(output,torch.zeros_like(output)))
        self.model.zero_grad(set_to_none=True)
        output.sum().backward()
        self.assertTrue(all(torch.count_nonzero(p.grad)==0 for p in self.model.scale_encoder.parameters()))

    def test_nonzero_scale_changes_predictions_and_receives_gradient(self):
        self.model.zero_grad(set_to_none=True)
        features=torch.randn(4,1280)
        points=torch.randn(4,128,3)
        a=self.model.teacher_features(features,points,torch.zeros(4,4))[1]
        b=self.model.teacher_features(features,points,torch.ones(4,4))[1]
        self.assertGreater(float((a-b).detach().abs().sum()),0)
        b.sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.model.scale_encoder.parameters()))

    def test_scaler_ignores_validation_and_test_distribution(self):
        source=torch.tensor([[.01,.02,.03,.04],[.02,.04,.06,.08],[1.,2.,3.,4.]])
        a=fit_log_scaler(source,[0,1])
        source[-1]*=1e10
        b=fit_log_scaler(source,[0,1])
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
        self.assertTrue(torch.all(a[1]>0))

    def test_global_unit_change_cancels_after_train_standardization(self):
        source=torch.tensor([[.01,.02,.03,.04],[.02,.04,.06,.08],[.04,.08,.12,.16]])
        mean,std=fit_log_scaler(source,[0,1])
        z=(source.log()-mean)/std
        converted=source*1000
        cm,cs=fit_log_scaler(converted,[0,1])
        torch.testing.assert_close(z,(converted.log()-cm)/cs,rtol=1e-5,atol=3e-6)


if __name__=='__main__':unittest.main()
