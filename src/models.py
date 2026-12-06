"""Neural architectures for SwarmCDA and baselines (including DANN)."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn


class GradientReversalFn(torch.autograd.Function):
    """Gradient Reversal Layer (Ganin et al., JMLR 2016)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return GradientReversalFn.apply(x, alpha)


class ResidualAdapterClassifier(nn.Module):
    """Small residual adapter + linear classifier on top of frozen backbone features.

    Only this part is trained; the ResNet-50 backbone stays frozen.
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        bottleneck_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.bottleneck_dim = bottleneck_dim

        self.proj = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.refine = nn.Sequential(
            nn.Linear(bottleneck_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        self.classifier = nn.Linear(bottleneck_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        return h + 0.25 * self.refine(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode(x)
        logits = self.classifier(feat)
        return logits, feat


class DomainDiscriminator(nn.Module):
    """Adversarial domain discriminator for the DANN baseline."""

    def __init__(self, feat_dim: int = 256, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, feat: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
        return self.net(grad_reverse(feat, alpha))
