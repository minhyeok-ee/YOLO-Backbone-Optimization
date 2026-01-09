import torch
import torch.nn as nn
from torchvision.models import (
    resnet50, ResNet50_Weights,
    mobilenet_v3_small, MobileNet_V3_Small_Weights,
    shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
)

class BackboneDetector(nn.Module):
    """
    Output: (N, S, S, 5+C)  (B=1)
    """
    def __init__(self, backbone_name="resnet50", S=7, C=80, pretrained=True):
        super().__init__()
        self.S = S
        self.C = C
        out_ch = 5 + C

        # -------------------------
        # Backbone feature extractor
        # -------------------------
        if backbone_name == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            m = resnet50(weights=weights)
            self.backbone = nn.Sequential(
                m.conv1, m.bn1, m.relu, m.maxpool,
                m.layer1, m.layer2, m.layer3, m.layer4
            )
            feat_ch = 2048

        elif backbone_name == "mobilenetv3_small":
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            m = mobilenet_v3_small(weights=weights)
            self.backbone = m.features
            feat_ch = 576

        elif backbone_name == "shufflenetv2_x1_0":
            weights = ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
            m = shufflenet_v2_x1_0(weights=weights)
            self.backbone = nn.Sequential(
                m.conv1, m.maxpool,
                m.stage2, m.stage3, m.stage4, m.conv5
            )
            feat_ch = 1024

        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")

        # enforce output grid size
        self.pool = nn.AdaptiveAvgPool2d((S, S))

        # -------------------------
        # Common head (same for all)
        # -------------------------
        self.head = nn.Sequential(
            nn.Conv2d(feat_ch, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(512, out_ch, kernel_size=1),
        )

    def forward(self, x):
        x = self.backbone(x)   # (N, feat_ch, H, W)
        x = self.pool(x)       # (N, feat_ch, S, S)
        x = self.head(x)       # (N, 5+C, S, S)
        x = x.permute(0, 2, 3, 1)  # (N, S, S, 5+C)
        return x
