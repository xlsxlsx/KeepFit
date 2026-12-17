"""Predict quantities from RGB with a differentiable volume, mass, and nutrition chain."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .metafood3d_v2_direct_geometry_labels import depth_features


SIZE = 160
SHAPE_FEATURES = 15
DEPTH_SIZE = 28
BOX_TO_ML = 1_000_000.


def readout(in_features, middle, outputs):
    return nn.Sequential(nn.Linear(in_features, middle), nn.LayerNorm(middle), nn.SiLU(),
                         nn.Dropout(.16), nn.Linear(middle, outputs))


class JointFoodModel(nn.Module):
    def __init__(self, setup):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.shape = readout(SHAPE_FEATURES, 64, 48)
        self.spatial = readout(512 + 512 + 48, 224, 128)
        self.semantic = readout(512, 256, 144)
        self.category = nn.Linear(144, len(setup['category_prior']))
        self.sides = nn.Linear(128, 3)
        self.depth_low = nn.Conv2d(128, 24, 1)
        self.depth_high = nn.Conv2d(256, 24, 1)
        self.depth_mix = nn.Sequential(nn.GroupNorm(6, 24), nn.SiLU(),
                                       nn.Conv2d(24, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 1))
        self.fill_and_bulk = readout(128 + 3 + 3, 96, 2)
        self.composition = readout(144, 96, 5)
        self.register_buffer('shape_mean', setup['shape_mean'])
        self.register_buffer('shape_std', setup['shape_std'])
        self.register_buffer('length_offset', setup['length_offset'])
        self.register_buffer('category_prior', setup['category_prior'])
        self.register_buffer('rgb_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('rgb_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.register_buffer('energy_coefficients', torch.tensor([4., 9., 4.]))
        for output in (self.sides, self.fill_and_bulk[-1], self.composition[-1]):
            nn.init.normal_(output.weight, std=.012)
            nn.init.zeros_(output.bias)

    def forward(self, full, crops, outline, *, couple=True):
        rgb = torch.cat((full, crops)).permute(0, 3, 1, 2).float() / 255
        if rgb.shape[-2:] != (SIZE, SIZE):
            rgb = F.interpolate(rgb, (SIZE, SIZE), mode='bilinear', align_corners=False, antialias=True)
        x = ((rgb - self.rgb_mean) / self.rgb_std).contiguous(memory_format=torch.channels_last)
        n = len(full)
        support = (full.amax(-1) > 2).float().unsqueeze(1)
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            enc = self.encoder
            p = enc.maxpool(enc.relu(enc.bn1(enc.conv1(x))))
            low = enc.layer2(enc.layer1(p))
            high = enc.layer3(low)
            final = enc.layer4(high)
            subject = F.adaptive_avg_pool2d(support, final.shape[-2:])
            raw = (final[:n] * subject).sum((-2, -1)) / subject.sum((-2, -1)).clamp_min(.01)
            crop = final[n:].mean((-2, -1))
            fine = self.depth_low(low[:n])
            broad = F.interpolate(self.depth_high(high[:n]), size=fine.shape[-2:], mode='bilinear', align_corners=False)
            surface = self.depth_mix(fine + broad)
        depth = F.interpolate(surface.float(), (DEPTH_SIZE, DEPTH_SIZE), mode='bilinear', align_corners=False)[:, 0]
        mask = F.adaptive_avg_pool2d(support, depth.shape[-2:])[:, 0]
        relief = depth_features(depth, mask)[:, 1:]
        scaled = ((outline - self.shape_mean) / self.shape_std).clamp(-7., 7.)
        context = self.spatial(torch.cat((raw.float(), crop.float(), self.shape(scaled)), dim=-1))
        log_sides = .50 * (outline[:, :1] - self.shape_mean[:1]) + self.length_offset + 1.50 * self.sides(context).tanh()
        side_change = log_sides - self.length_offset - .50 * (outline[:, :1] - self.shape_mean[:1])
        fill, bulk = self.fill_and_bulk(torch.cat((context, side_change, relief), dim=1)).unbind(-1)
        fill_fraction = (.20 + 2. * fill.tanh()).sigmoid()
        semantic = self.semantic(crop.float())
        category = self.category(semantic)
        prior = category.softmax(-1) @ self.category_prior
        bulk_density = (prior[:, 0] + .95 * bulk.tanh()).clamp(-3.5, 2.2).exp()
        volume = (log_sides.sum(-1) + math.log(BOX_TO_ML)).clamp(-5., 11.).exp() * fill_fraction
        grams = volume * bulk_density
        composition = self.composition(semantic)
        shares = (prior[:, 1:5].clamp_min(.001).log() + composition[:, :4]).softmax(dim=1)[:, :3]
        calorie_adjustment = .30 * composition[:, 4].tanh()
        kcal_per_gram = (shares @ self.energy_coefficients) * calorie_adjustment.exp()
        nutrient_mass = grams if couple else grams.detach()
        energy = nutrient_mass * kcal_per_gram
        macros = nutrient_mass[:, None] * shares
        return {'totals': torch.column_stack((volume, grams, energy, macros)), 'log_sides': log_sides,
                'depth': depth, 'logits': category, 'shares': shares, 'kcal_per_gram': kcal_per_gram,
                'margins': calorie_adjustment, 'bulk_density': bulk_density, 'fill_fraction': fill_fraction}
