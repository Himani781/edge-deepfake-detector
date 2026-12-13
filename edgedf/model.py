"""Dual-stream lightweight deepfake detector.

RGB stream  : MobileNetV3-Small (ImageNet-pretrained if available), about 1M parameters in the trunk.
Noise stream: fixed SRM high-pass filters (Fridrich & Kodovsky, 2012) followed by a tiny CNN.
              High-pass residuals suppress scene content and expose the generator's fingerprint,
              and they use only plain convolutions, so the whole model exports cleanly to ONNX/TFLite.
The two embeddings are concatenated and classified by a single linear layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def srm_kernels() -> torch.Tensor:
    """Three classic 5x5 SRM residual filters, applied to each of the R, G, B channels (9 maps)."""
    k1 = torch.tensor([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0],
                       [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], dtype=torch.float32) / 4
    k2 = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                       [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], dtype=torch.float32) / 12
    k3 = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0],
                       [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32) / 2
    w = torch.zeros(9, 3, 5, 5)
    for c in range(3):
        for j, k in enumerate((k1, k2, k3)):
            w[c * 3 + j, c] = k
    return w


def _dw_block(cin, cout, stride):
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.Hardswish(),
        nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.Hardswish())


class NoiseStream(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.srm = nn.Conv2d(3, 9, 5, padding=2, bias=False)
        self.srm.weight.data.copy_(srm_kernels())
        self.srm.weight.requires_grad_(False)          # fixed forensic prior
        self.body = nn.Sequential(
            nn.Conv2d(9, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.Hardswish(),
            _dw_block(32, 64, 2), _dw_block(64, 96, 2), _dw_block(96, out_dim, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        r = torch.clamp(self.srm(x), -3, 3)            # truncation, as in SRM / XuNet
        return self.body(r)


class EdgeDeepfakeNet(nn.Module):
    def __init__(self, pretrained: bool = False, noise_dim: int = 128, dropout: float = 0.2,
                 bn_momentum: float = 0.1):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        mb = mobilenet_v3_small(weights=weights)
        self.rgb = nn.Sequential(mb.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())  # 576-d
        self.noise = NoiseStream(noise_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(576 + noise_dim, 1))
        # torchvision's MobileNetV3 uses BatchNorm momentum 0.01 (tuned for 600-epoch ImageNet runs).
        # Forensic datasets are far smaller, so running statistics would lag badly at eval time.
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = bn_momentum

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W), ImageNet-normalised. Returns a logit per image (fake > 0)."""
        return self.head(torch.cat([self.rgb(x), self.noise(x)], 1)).squeeze(1)


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
