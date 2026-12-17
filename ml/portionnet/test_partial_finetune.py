import unittest
import torch
from .generalization_controls import SmallHeadNet
from .partial_finetune import configure,encode_tail,portable_state,restore_model


class PartialFinetuneChecks(unittest.TestCase):
    def test_tail_gradients_and_bn_statistics(self):
        torch.set_num_threads(8);torch.manual_seed(3)
        model=SmallHeadNet(3);configure(model,True)
        before={k:v.clone() for k,v in model.resnet.layer4.state_dict().items() if 'running_' in k}
        features=encode_tail(model,torch.randn(2,768),torch.randn(2,256,14,14))
        loss=model.predict_features(features)[1].sum();loss.backward()
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.resnet.layer4.parameters()))
        self.assertTrue(all(p.grad is None for p in model.resnet.layer3.parameters()))
        self.assertTrue(all(p.grad is None for p in model.vit.parameters()))
        for k,v in before.items():self.assertTrue(torch.equal(v,model.resnet.layer4.state_dict()[k]))
        self.assertFalse(model.resnet.training)

    def test_portable_checkpoint_contains_tail_and_restore_is_exact(self):
        torch.set_num_threads(8);model=SmallHeadNet(3);configure(model,True)
        state={k:v.clone() for k,v in portable_state(model).items()}
        self.assertTrue(any(k.startswith('resnet.layer4.') for k in state))
        self.assertFalse(any(k.startswith('resnet.layer3.') or k.startswith('vit.') for k in state))
        with torch.no_grad():next(model.resnet.layer4.parameters()).add_(1)
        restore_model(model,state)
        for k,v in state.items():self.assertTrue(torch.equal(v,model.state_dict()[k]))

    def test_frozen_tail_does_not_build_gradient_graph(self):
        torch.set_num_threads(8);model=SmallHeadNet(3);configure(model,False)
        features=encode_tail(model,torch.randn(2,768),torch.randn(2,256,14,14))
        self.assertFalse(features.requires_grad)


if __name__=='__main__':unittest.main()
