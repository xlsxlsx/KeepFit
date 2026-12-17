"""PortionNet-inspired subset preflight, independently implemented.

Differences: shape-only PointNet (unknown coordinate units); no duplicate global
pool features; detached teacher targets; frozen pretrained RGB backbones.
Outputs regress log1p physical labels, restored with expm1 at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import vit_b_16, resnet18


def mlp(sizes, batchnorm=False, final_relu=False):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2 or final_relu:
            if batchnorm:
                layers.append(nn.BatchNorm1d(b))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class SubsetNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.vit = vit_b_16(weights=None)
        self.vit.heads = nn.Identity()
        self.resnet = resnet18(weights=None)
        self.resnet.fc = nn.Identity()
        for encoder in (self.vit, self.resnet):
            encoder.requires_grad_(False)
        self.rgb = mlp([1280, 512, 256], batchnorm=True, final_relu=True)
        layers = []
        for a, b in zip([3, 64, 128, 256, 512], [64, 128, 256, 512, 1024]):
            layers.extend([nn.Conv1d(a, b, 1), nn.BatchNorm1d(b), nn.ReLU()])
        self.points = nn.Sequential(*layers)
        self.geometry = mlp([2048, 512, 256], batchnorm=True, final_relu=True)
        self.adapter = mlp([256, 512, 256], final_relu=True)
        self.attention = nn.MultiheadAttention(256, 8, batch_first=True)
        self.rgb_norm, self.geo_norm = nn.LayerNorm(256), nn.LayerNorm(256)
        self.fusion = mlp([512, 512, 512, 256], batchnorm=True, final_relu=True)
        self.classifier = mlp([256, 256, 128, classes])
        self.volume = mlp([256, 256, 128, 1], batchnorm=True)
        self.energy = mlp([257, 512, 256, 128, 1], batchnorm=True)

    def train(self, mode=True):
        super().train(mode)
        # Frozen backbone BatchNorm/dropout statistics must remain fixed.
        self.vit.eval()
        self.resnet.eval()
        return self

    def encode(self, images):
        with torch.no_grad():
            return torch.cat([self.vit(images), self.resnet(images)], dim=1)

    def encode_geometry(self, points, extents=None):
        features = self.points(points.transpose(1, 2))
        return self.geometry(torch.cat([features.amax(2), features.mean(2)], 1))

    def predict_features(self, encoded, points=None, multimodal=False, extents=None):
        rgb = self.rgb(encoded)
        adapter = self.adapter(rgb)
        teacher = None
        if points is not None:
            teacher = self.encode_geometry(points, extents)
        geo = teacher if multimodal else adapter
        ra, _ = self.attention(rgb.unsqueeze(1), geo.unsqueeze(1), geo.unsqueeze(1), need_weights=False)
        ga, _ = self.attention(geo.unsqueeze(1), rgb.unsqueeze(1), rgb.unsqueeze(1), need_weights=False)
        fused = self.fusion(torch.cat([self.rgb_norm(rgb + ra.squeeze(1)),
                                       self.geo_norm(geo + ga.squeeze(1))], 1))
        volume = F.softplus(self.volume(fused))
        energy = F.softplus(self.energy(torch.cat([fused, volume], 1)))
        return self.classifier(fused), torch.cat([volume, energy], 1), adapter, teacher

    def forward(self, images):
        logits, logs, _, _ = self.predict_features(self.encode(images))
        return logits, torch.exp(logs) - 1


def feature_distillation(adapter, teacher):
    return (0.7 * F.mse_loss(adapter, teacher) +
            0.2 * (1 - F.cosine_similarity(adapter, teacher).mean()) +
            0.1 * F.kl_div(F.log_softmax(adapter / 4, 1),
                          F.softmax(teacher / 4, 1), reduction='batchmean'))


def objective(outputs, labels, targets, distill_weight=0.5):
    logits, logs, adapter, teacher = outputs
    classification = F.cross_entropy(logits, labels, label_smoothing=0.05)
    expected = torch.log1p(targets)
    regression = F.l1_loss(logs, expected) + F.huber_loss(logs, expected, delta=0.5)
    distillation = logs.new_zeros(())
    if teacher is not None and distill_weight:
        distillation = feature_distillation(adapter, teacher.detach())
    return classification + 0.1 * regression + distill_weight * distillation
