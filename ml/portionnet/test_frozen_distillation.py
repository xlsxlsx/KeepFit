import unittest

import torch

from .frozen_distillation import regression_distillation


class RegressionTeacherChecks(unittest.TestCase):
    def test_identical_predictions_have_zero_loss(self):
        x=torch.tensor([[1.,2.],[3.,4.]])
        self.assertEqual(float(regression_distillation(x,x)),0)

    def test_gradient_moves_student_towards_detached_teacher(self):
        student=torch.tensor([[1.,2.]],requires_grad=True)
        teacher=torch.tensor([[3.,1.]],requires_grad=True)
        before=float(regression_distillation(student,teacher).detach())
        regression_distillation(student,teacher).backward()
        self.assertIsNone(teacher.grad)
        self.assertLess(float(student.grad[0,0]),0)
        self.assertGreater(float(student.grad[0,1]),0)
        after=regression_distillation(student.detach()-.1*student.grad,teacher)
        self.assertLess(float(after),before)

    def test_target_pairing_matters(self):
        x=torch.tensor([[1.,2.],[3.,4.]])
        self.assertGreater(float(regression_distillation(x,x.flip(0))),0)

    def test_wrong_shapes_rejected(self):
        with self.assertRaises(ValueError):regression_distillation(torch.ones(4,2),torch.ones(3,2))
        with self.assertRaises(ValueError):regression_distillation(torch.ones(4,3),torch.ones(4,3))


if __name__=='__main__':unittest.main()
