"""Domain alignment, MEDM uncertainty-diversity, and continual forgetting losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SourceStatistics:
    """Source statistics kept after source training (no source images are stored)."""

    mean_h: torch.Tensor        # (bottleneck_dim,)
    cov_h: torch.Tensor         # (bottleneck_dim, bottleneck_dim)
    proto_raw_x: torch.Tensor   # (num_active_classes, in_dim)
    proto_probs: torch.Tensor   # (num_active_classes, num_classes)


@torch.no_grad()
def build_source_statistics(
    model: nn.Module,
    src_x: torch.Tensor,
    src_y: torch.Tensor,
    num_classes: int,
    device: torch.device,
) -> SourceStatistics:
    """Compute source second-order feature statistics and class prototypes."""
    model.eval()
    x_dev = src_x.to(device)
    y_dev = src_y.to(device)

    logits_all, feats_all = model(x_dev)
    mean_h = feats_all.mean(dim=0)
    centered = feats_all - mean_h.unsqueeze(0)
    n = max(1, feats_all.shape[0] - 1)
    cov_h = (centered.T @ centered) / float(n)

    proto_xs = []
    proto_ps = []
    probs_all = F.softmax(logits_all, dim=-1)
    for c in range(num_classes):
        mask = y_dev == c
        if mask.any():
            proto_xs.append(x_dev[mask].mean(dim=0))
            proto_ps.append(probs_all[mask].mean(dim=0))

    proto_raw_x = torch.stack(proto_xs, dim=0)
    proto_probs = torch.stack(proto_ps, dim=0).clamp_min(1e-6)
    proto_probs = proto_probs / proto_probs.sum(dim=-1, keepdim=True)

    return SourceStatistics(
        mean_h=mean_h.detach(),
        cov_h=cov_h.detach(),
        proto_raw_x=proto_raw_x.detach(),
        proto_probs=proto_probs.detach(),
    )


def coral_stats_loss(
    target_feats: torch.Tensor,
    src_mean: torch.Tensor,
    src_cov: torch.Tensor,
) -> torch.Tensor:
    """First- and second-order CORAL alignment against stored source statistics."""
    n = target_feats.shape[0]
    if n <= 1:
        return torch.tensor(0.0, device=target_feats.device)

    t_mean = target_feats.mean(dim=0)
    centered = target_feats - t_mean.unsqueeze(0)
    t_cov = (centered.T @ centered) / float(n - 1)

    d = target_feats.shape[1]
    mean_diff = F.mse_loss(t_mean, src_mean)
    cov_diff = torch.sum((t_cov - src_cov) ** 2) / (4.0 * d * d)
    return mean_diff + cov_diff


def medm_losses(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(conditional_entropy, marginal_diversity)` inspired by MEDM (Wu et al., TNNLS 2023)."""
    probs = F.softmax(logits, dim=-1).clamp_min(1e-7)
    cond_entropy = -(probs * torch.log(probs)).sum(dim=-1).mean()
    mean_probs = probs.mean(dim=0).clamp_min(1e-7)
    marginal_diversity = -(mean_probs * torch.log(mean_probs)).sum()
    return cond_entropy, marginal_diversity


def continual_forgetting_loss(
    model: nn.Module,
    prev_state: Dict[str, torch.Tensor],
    src_stats: SourceStatistics,
    distill_weight: float = 1.0,
) -> torch.Tensor:
    """Forgetting term: L2 distance to the previous parameters + KL on the source prototypes."""
    param_drift = torch.tensor(0.0, device=src_stats.proto_raw_x.device)
    total_elems = 0
    for name, param in model.named_parameters():
        if name in prev_state:
            diff = param - prev_state[name]
            param_drift = param_drift + torch.sum(diff * diff)
            total_elems += param.numel()
    if total_elems > 0:
        param_drift = param_drift / float(total_elems)

    proto_logits, _ = model(src_stats.proto_raw_x)
    log_p_curr = F.log_softmax(proto_logits, dim=-1)
    proto_kl = F.kl_div(log_p_curr, src_stats.proto_probs, reduction="batchmean")

    return param_drift + distill_weight * proto_kl
