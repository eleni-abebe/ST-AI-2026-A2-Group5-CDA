"""Label-free fitness functions for PSO hyperparameter evaluation (Property P3)."""

from __future__ import annotations

from typing import Dict, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import SourceStatistics


@torch.no_grad()
def evaluate_label_free_fitness(
    model: nn.Module,
    val_x: torch.Tensor,
    src_stats: SourceStatistics,
    device: torch.device,
    mode: str = "combined",
    alpha_ent: float = 1.0,
    alpha_sep: float = 0.35,
    alpha_drift: float = 0.50,
) -> Tuple[float, Dict[str, float]]:
    """Label-free fitness of a candidate model, computed on unlabeled validation data.

    Modes:
        - "combined": MEDM balance + pseudo-class feature separation - source prototype drift.
        - "entropy_only": negative conditional entropy (for ablation).
        - "medm_only": marginal diversity - conditional entropy (for ablation).
        - "transfer_only": normalized feature separation + normalized class uniformity.
    """
    model.eval()
    x_dev = val_x.to(device)
    logits, feats = model(x_dev)
    probs = F.softmax(logits, dim=-1).clamp_min(1e-7)
    num_classes = probs.shape[1]
    log_k = math.log(max(2, num_classes))

    # 1. Conditional entropy (normalized to [0, 1]) & marginal diversity (normalized to [0, 1])
    cond_ent = -(probs * torch.log(probs)).sum(dim=-1).mean() / log_k
    mean_p = probs.mean(dim=0).clamp_min(1e-7)
    marg_div = -(mean_p * torch.log(mean_p)).sum() / log_k
    medm_score = marg_div - alpha_ent * cond_ent

    # 2. Pseudo-label feature discriminability (between / within scatter ratio, inspired by Transfer Score, Yang et al. ICLR 2024)
    # Hard pseudo-labels y_hat = argmax_c p_ic. Scatter traces Tr(S_B), Tr(S_W) are computed
    # over pseudo-classes with >= 2 members (singleton pseudo-classes are skipped).
    conf, pseudo_y = probs.max(dim=-1)
    unique_cls = torch.unique(pseudo_y)
    global_mean = feats.mean(dim=0)
    between_var = torch.tensor(0.0, device=device)
    within_var = torch.tensor(0.0, device=device)

    for c in unique_cls:
        mask = pseudo_y == c
        cnt = mask.sum()
        if cnt > 1:
            cls_feats = feats[mask]
            cls_mean = cls_feats.mean(dim=0)
            between_var = between_var + float(cnt) * torch.sum((cls_mean - global_mean) ** 2)
            within_var = within_var + torch.sum((cls_feats - cls_mean.unsqueeze(0)) ** 2)

    sep_ratio = between_var / (within_var + 1e-5)  # Tr(S_B) / (Tr(S_W) + eps), eps = 1e-5
    sep_score = torch.tanh(sep_ratio / max(1.0, float(feats.shape[1]) * 0.05))  # squashed to [0, 1)

    # 3. Source prototype retention drift (KL divergence on stored source class prototypes)
    proto_logits, _ = model(src_stats.proto_raw_x)
    proto_kl = F.kl_div(
        F.log_softmax(proto_logits, dim=-1),
        src_stats.proto_probs,
        reduction="batchmean",
    )

    if mode == "combined":
        fitness = float((medm_score + alpha_sep * sep_score - alpha_drift * proto_kl).item())
    elif mode == "entropy_only":
        fitness = float((-cond_ent).item())
    elif mode == "medm_only":
        fitness = float(medm_score.item())
    elif mode == "transfer_only":
        fitness = float((0.5 * marg_div + 0.5 * sep_score).item())
    else:
        raise ValueError(f"Unknown label-free fitness mode: {mode}")

    aux = {
        "cond_ent": float(cond_ent.item()),
        "marg_div": float(marg_div.item()),
        "sep_score": float(sep_score.item()),
        "proto_kl": float(proto_kl.item()),
        "mean_conf": float(conf.mean().item()),
    }
    return fitness, aux
