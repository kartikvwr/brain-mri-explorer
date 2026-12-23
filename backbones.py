"""Optional torchvision encoders for the validation study."""

import torch
from torch import nn
from torchvision import models

from train import BrainNet


class TransferBrainNet(BrainNet):
    """Project four feature maps onto the original decoder's skip widths."""

    def __init__(self, encoder, pretrained=False):
        super().__init__()
        del self.enc1, self.enc2, self.enc3, self.enc4
        builders = {
            "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
            "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
            "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
        }
        if encoder not in builders:
            raise ValueError(f"Unknown encoder: {encoder}")
        builder, weights = builders[encoder]
        net = builder(weights=weights if pretrained else None)
        if encoder == "efficientnet_b0":
            f = net.features
            stages = [f[:3], f[3], f[4:6], f[6:]]
            widths = [24, 40, 112, 1280]
        else:
            stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
            stages = [stem, net.layer2, net.layer3, net.layer4]
            widths = [64, 128, 256, 512] if encoder == "resnet18" else [256, 512, 1024, 2048]
        self.stages = nn.ModuleList(stages)
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(src, dest, 1, bias=False), nn.BatchNorm2d(dest), nn.ReLU())
            for src, dest in zip(widths, [16, 32, 64, 128], strict=True)
        )
        self.attention = nn.Identity()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def encode(self, x):
        # Broadcast the grayscale input to three normalized ImageNet channels.
        x = (x - self.mean) / self.std
        outputs = []
        for stage, project in zip(self.stages, self.projections, strict=True):
            x = stage(x)
            outputs.append(project(x))
        outputs[-1] = self.attention(outputs[-1])
        return outputs
