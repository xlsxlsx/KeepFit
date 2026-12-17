import unittest

import torch

from .generalization_controls import NarrowHeadNet,head_signature,core_hash,active_parameter_count
from .subset_model import SubsetNet,objective


class WidthOnlyChecks(unittest.TestCase):
    def test_structure_bn_settings_and_core_unchanged(self):
        torch.set_num_threads(4)
        torch.manual_seed(7);original=SubsetNet(92)
        signature=head_signature(original);shared=core_hash(original);count=active_parameter_count(original)
        del original
        for factor in (.5,.25):
            torch.manual_seed(7);model=NarrowHeadNet(92,factor)
            self.assertEqual(core_hash(model),shared)
            self.assertLess(active_parameter_count(model),count)
            count=active_parameter_count(model)
            for name,new in head_signature(model).items():
                old=signature[name]['layers'];layers=new['layers']
                self.assertEqual(len(old),len(layers))
                for i,(a,b) in enumerate(zip(old,layers)):
                    self.assertEqual(a['type'],b['type'])
                    if a['type']=='Linear':
                        self.assertEqual(a['bias'],b['bias'])
                        self.assertEqual(b['in_features'],a['in_features'] if i==0 else int(a['in_features']*factor))
                        self.assertEqual(b['out_features'],a['out_features'] if i==len(old)-1 else int(a['out_features']*factor))
                    elif a['type']=='BatchNorm1d':
                        for k in ('eps','momentum','affine','track_running_stats'):self.assertEqual(a[k],b[k])
                        self.assertEqual(b['num_features'],int(a['num_features']*factor))
                    else:self.assertEqual(a,b)
            model.train();outputs=model.predict_features(torch.randn(4,1280))
            self.assertEqual(outputs[0].shape,(4,92));self.assertEqual(outputs[1].shape,(4,2))
            loss=objective(outputs,torch.tensor([0,1,2,3]),torch.ones(4,2)*100,0)
            loss.backward()
            for head in ('classifier','volume','energy'):
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in getattr(model,head).parameters()))
            del model

    def test_invalid_factors_rejected(self):
        for factor in (0,1,.3):
            with self.assertRaises(ValueError):NarrowHeadNet(92,factor)


if __name__=='__main__':unittest.main()
