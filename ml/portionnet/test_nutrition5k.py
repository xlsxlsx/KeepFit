import unittest
import torch
from .nutrition5k_pilot_data import parse_row,order_key
from .nutrition5k_pilot import PilotHead,shuffled_depth,regression


class NutritionPilotChecks(unittest.TestCase):
    def row(self):return ['dish_1550000000','100','50','2','15','5','ingr_0000000001','fixture','50','100','2','15','5']
    def test_actual_csv_layout_and_order(self):
        row=parse_row(self.row());self.assertEqual(row['targets'],[100,50,2,15,5]);self.assertEqual(row['flags'],[])
    def test_zero_totals_not_silently_repaired(self):
        r=self.row();r[1]='0';parsed=parse_row(r)
        self.assertEqual(parsed['targets'][0],0);self.assertIn('ingredient_total_disagreement',parsed['flags'])
    def test_rejects_wrong_layout_and_nonfinite(self):
        with self.assertRaises(ValueError):parse_row(self.row()+['unexpected'])
        r=self.row();r[1]='nan';self.assertIn('invalid_numeric',parse_row(r)['flags'])
    def test_shuffle_stays_in_split_and_has_no_fixed_points(self):
        x=torch.arange(6,dtype=torch.float32).view(6,1)
        data={'rows':[{'dish_id':str(i),'split':'train' if i<3 else 'val'} for i in range(6)]}
        y=shuffled_depth(x,data);self.assertTrue((y!=x).all())
        self.assertEqual(set(y[:3,0].tolist()),{0,1,2});self.assertEqual(set(y[3:,0].tolist()),{3,4,5})
    def test_same_capacity_and_gradients(self):
        torch.manual_seed(7);a=PilotHead();torch.manual_seed(7);b=PilotHead()
        for k,v in a.state_dict().items():self.assertTrue(torch.equal(v,b.state_dict()[k]))
        rgb=torch.randn(4,1280);depth=torch.rand(4,128);logs=a(rgb,depth)
        self.assertEqual(logs.shape,(4,5));self.assertTrue((logs>=0).all())
        regression(logs,torch.ones_like(logs)).backward()
        self.assertTrue(a.depth[0].weight.grad.abs().sum()>0)
    def test_hash_selection_deterministic(self):self.assertEqual(order_key('2019-01-01'),order_key('2019-01-01'))


if __name__=='__main__':unittest.main()
