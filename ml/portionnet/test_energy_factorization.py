import unittest
import torch
from torch import nn
from torch.nn import functional as F
from .energy_factorization import DensityEnergy,DensityHeadNet,log_physical_volume,gate
from .generalization_controls import SmallHeadNet
from .common import seed_everything


class EnergyFactorizationChecks(unittest.TestCase):
    def test_physical_identity_and_gradients(self):
        layer=DensityEnergy(nn.Linear(2,1)).double()
        with torch.no_grad():layer[0].weight.zero_();layer[0].bias.fill_(torch.log(torch.tensor(2.)).item())
        x=torch.tensor([[0.,torch.log1p(torch.tensor(50.)).item()]],dtype=torch.double,requires_grad=True)
        logs=F.softplus(layer(x))
        torch.testing.assert_close(torch.expm1(logs),torch.expm1(x[:,-1:])*torch.exp(layer[0].bias),rtol=1e-10,atol=1e-10)
        logs.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertGreater(float(x.grad[0,1]),0)
        self.assertGreater(float(layer[0].bias.grad),0)

    def test_stable_extremes_and_underflow_guard(self):
        t=torch.tensor([0.,1e-8,1.,100.,1000.],requires_grad=True)
        logs=F.softplus(log_physical_volume(t)+80)
        self.assertTrue(torch.isfinite(logs).all());logs.sum().backward()
        self.assertTrue(torch.isfinite(t.grad).all())

    def test_capacity_initialization_and_other_outputs_unchanged(self):
        torch.set_num_threads(8);seed_everything(7);a=SmallHeadNet(3).eval()
        seed_everything(7);b=DensityHeadNet(3).eval()
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
        self.assertEqual(list(a.state_dict()),list(b.state_dict()))
        for k,v in a.state_dict().items():self.assertTrue(torch.equal(v,b.state_dict()[k]))
        with torch.no_grad():
            x=torch.randn(4,1280);ap=a.predict_features(x);bp=b.predict_features(x)
        self.assertTrue(torch.equal(ap[0],bp[0]));self.assertTrue(torch.equal(ap[1][:,0],bp[1][:,0]))
        self.assertFalse(torch.equal(ap[1][:,1],bp[1][:,1]))

    def test_gate_enforces_energy_and_volume_conditions(self):
        records=[]
        for seed in (7,13,2023):
            for arm,score,volume,energy in [('direct',1.,100.,100.),('factorized',.9,103.,80.)]:
                records.append({'split_seed':42,'seed':seed,'arm':arm,'validation_score':score,
                    'initialization_sha256':'same','batch_order_sha256':'same',
                    'val':{'volume_mae_ml':volume,'energy_mae_kcal':energy}})
        self.assertFalse(gate(records,42)['passed'])
        for r in records:
            if r['arm']=='factorized':r['val']['volume_mae_ml']=101
        self.assertTrue(gate(records,42)['passed'])


if __name__=='__main__':unittest.main()
