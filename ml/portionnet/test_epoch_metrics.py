import unittest

import numpy as np
import torch

from .epoch_metrics import summarize,evaluate_epoch


class EpochMetricChecks(unittest.TestCase):
    def test_known_physical_errors_and_unknown_class_exclusion(self):
        logits=torch.tensor([[9.,0.],[0.,9.],[9.,0.]])
        targets=torch.tensor([[10.,20.],[20.,40.],[30.,60.]])
        amounts=targets+torch.tensor([[1.,-2.],[-3.,4.],[5.,-6.]])
        r=summarize(logits,torch.log1p(amounts),amounts,torch.tensor([0,1,-1]),targets)
        self.assertEqual(r['known_class_count'],2)
        self.assertEqual(r['top1_known_classes'],1)
        self.assertEqual(r['volume_mae_ml'],3)
        self.assertEqual(r['energy_mae_kcal'],4)
        self.assertEqual(r['volume_bias_ml'],1)
        self.assertAlmostEqual(r['volume_rmse_ml'],np.sqrt(35/3))

    def test_identical_amounts_have_zero_regression_loss(self):
        targets=torch.tensor([[10.,20.],[20.,40.]])
        r=summarize(torch.zeros(2,2),torch.log1p(targets),targets,torch.tensor([0,1]),targets)
        self.assertEqual(r['regression_log_loss'],0)
        self.assertAlmostEqual(r['classification_ce_smoothed'],np.log(2),places=6)

    def test_evaluation_preserves_bn_and_rng_and_restores_mode(self):
        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__();self.bn=torch.nn.BatchNorm1d(2)
            def predict_features(self,x):
                y=self.bn(x)
                return y,y.abs(),None,None
        model=Probe().train()
        features=torch.ones(17,2)
        rows=[{'split':'train','label':0,'targets':[1.,1.]} for _ in range(17)]
        before={k:v.clone() for k,v in model.state_dict().items()}
        rng=torch.get_rng_state().clone()
        r=evaluate_epoch(model,features,{'rows':rows},'train')
        self.assertEqual(r['count'],17)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for k,v in model.state_dict().items():self.assertTrue(torch.equal(v,before[k]))


if __name__=='__main__':unittest.main()
