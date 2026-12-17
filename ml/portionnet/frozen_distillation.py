"""Task-aligned regression distillation from immutable training-only targets."""
from torch.nn import functional as F


def regression_distillation(student_logs,teacher_logs):
    if student_logs.shape!=teacher_logs.shape or student_logs.shape[-1]!=2:
        raise ValueError('Expected paired log1p volume/energy predictions')
    target=teacher_logs.detach()
    return F.l1_loss(student_logs,target)+F.huber_loss(student_logs,target,delta=.5)
