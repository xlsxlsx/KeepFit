"""Guard the loss isolation that makes the geometry comparison interpretable."""
import unittest

import torch

from .subset_model import objective


class AblationIsolation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.logits = torch.randn(4, 3, requires_grad=True)
        self.logs = torch.ones(4, 2, requires_grad=True)
        self.adapter = torch.randn(4, 256, requires_grad=True)
        self.teacher = torch.randn(4, 256, requires_grad=True)
        self.labels = torch.tensor([0, 1, 2, 0])
        self.targets = torch.ones(4, 2) * 100

    def loss(self, teacher, weight):
        return objective((self.logits, self.logs, self.adapter, teacher),
                         self.labels, self.targets, weight)

    def test_zero_weight_ignores_teacher(self):
        self.assertTrue(torch.equal(self.loss(self.teacher, 0), self.loss(None, 0)))
        self.assertTrue(torch.equal(self.loss(self.teacher, 0), self.loss(self.teacher.flip(0), 0)))

    def test_distillation_updates_adapter_without_teacher_gradient(self):
        self.loss(self.teacher, 0.5).backward()
        self.assertIsNone(self.teacher.grad)
        self.assertGreater(float(self.adapter.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(self.adapter.grad).all())

    def test_enabled_distillation_uses_pairing(self):
        self.assertGreater(float((self.loss(self.teacher, .5)-self.loss(self.teacher.flip(0), .5)).detach().abs()), 1e-6)


if __name__ == '__main__':
    unittest.main()
