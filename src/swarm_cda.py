"""Core SwarmCDA adaptation engine and sequential evaluation utilities."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .fitness import evaluate_label_free_fitness
from .losses import (
    SourceStatistics,
    build_source_statistics,
    continual_forgetting_loss,
    coral_stats_loss,
    medm_losses,
)
from .models import ResidualAdapterClassifier
from .pso import PSOConfig, PSOResult, ParticleSwarmOptimizer


@dataclass
class DomainData:
    """Feature-cached domain split (raw backbone features + labels for evaluation only)."""

    name: str
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor


@dataclass
class TrainConfig:
    """Hyperparameters for source training and per-domain adapter fine-tuning."""

    bottleneck_dim: int = 256
    dropout: float = 0.1
    batch_size: int = 128
    source_epochs: int = 25
    source_lr: float = 1e-3
    adapt_lr: float = 5e-4
    short_epochs: int = 6
    final_epochs: int = 12
    weight_decay: float = 1e-4
    fitness_mode: str = "combined"
    # Ablation switches: a disabled term has its PSO-selected weight forced to 0.
    use_coral: bool = True
    use_ent: bool = True
    use_div: bool = True
    use_forget: bool = True


@dataclass
class SequentialRunResult:
    """Full metrics from running a continual adaptation method across a domain stream."""

    method: str
    domain_names: List[str]
    acc_matrix: np.ndarray          # (T_total, T_total) where entry [t, j] = acc on j after step t
    online_acc: float               # mean accuracy on newly arrived target domains
    final_avg_acc: float            # mean accuracy across all domains at end
    bwt: float                      # Backward Transfer (forgetting measure)
    total_adapt_time_sec: float
    mean_adapt_time_sec: float
    selected_weights: List[List[float]] = field(default_factory=list)
    pso_histories: List[Dict[str, object]] = field(default_factory=list)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> float:
    """Compute classification accuracy (%) on `(x, y)`."""
    model.eval()
    correct = 0
    total = x.shape[0]
    for start in range(0, total, batch_size):
        xb = x[start : start + batch_size].to(device)
        yb = y[start : start + batch_size].to(device)
        logits, _ = model(xb)
        preds = logits.argmax(dim=-1)
        correct += int((preds == yb).sum().item())
    return 100.0 * correct / max(1, total)


def train_source_model(
    source_domain: DomainData,
    num_classes: int,
    cfg: TrainConfig,
    device: torch.device,
    seed: int = 42,
) -> Tuple[ResidualAdapterClassifier, SourceStatistics]:
    """Supervised training on the initial labeled source domain `D_0`."""
    set_seed(seed)
    in_dim = source_domain.train_x.shape[1]
    model = ResidualAdapterClassifier(
        in_dim=in_dim,
        num_classes=num_classes,
        bottleneck_dim=cfg.bottleneck_dim,
        dropout=cfg.dropout,
    ).to(device)

    loader = DataLoader(
        TensorDataset(source_domain.train_x, source_domain.train_y),
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.source_lr, weight_decay=cfg.weight_decay)

    best_state = copy.deepcopy(model.state_dict())
    best_val = -1.0

    for _ in range(cfg.source_epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits, _ = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        val_acc = evaluate_accuracy(model, source_domain.val_x, source_domain.val_y, device)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    src_stats = build_source_statistics(
        model, source_domain.train_x, source_domain.train_y, num_classes, device
    )
    return model, src_stats


def adapt_single_domain(
    base_state: Dict[str, torch.Tensor],
    in_dim: int,
    num_classes: int,
    target_train_x: torch.Tensor,
    src_stats: SourceStatistics,
    weights: Sequence[float],
    epochs: int,
    cfg: TrainConfig,
    device: torch.device,
    seed: int = 42,
) -> ResidualAdapterClassifier:
    """Adapt a copy of `base_state` to unlabeled `target_train_x` using weights `w`."""
    set_seed(seed)
    model = ResidualAdapterClassifier(
        in_dim=in_dim,
        num_classes=num_classes,
        bottleneck_dim=cfg.bottleneck_dim,
        dropout=cfg.dropout,
    ).to(device)
    model.load_state_dict(copy.deepcopy(base_state))

    prev_state = {k: v.detach().clone().to(device) for k, v in base_state.items()}
    loader = DataLoader(TensorDataset(target_train_x), batch_size=cfg.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.adapt_lr, weight_decay=cfg.weight_decay)

    lam_coral, lam_ent, lam_div, lam_forget = [float(v) for v in weights]
    if not cfg.use_coral:
        lam_coral = 0.0
    if not cfg.use_ent:
        lam_ent = 0.0
    if not cfg.use_div:
        lam_div = 0.0
    if not cfg.use_forget:
        lam_forget = 0.0

    for _ in range(epochs):
        model.train()
        for (xb,) in loader:
            xb = xb.to(device)
            logits, feats = model(xb)
            l_coral = coral_stats_loss(feats, src_stats.mean_h, src_stats.cov_h)
            l_ent, l_div = medm_losses(logits)
            l_forget = continual_forgetting_loss(model, prev_state, src_stats)
            loss = (
                lam_coral * l_coral
                + lam_ent * l_ent
                - lam_div * l_div
                + lam_forget * l_forget
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

    return model


def compute_sequential_summary(
    method: str,
    domain_names: List[str],
    acc_matrix: np.ndarray,
    adapt_times: List[float],
    selected_weights: Optional[List[List[float]]] = None,
    pso_histories: Optional[List[Dict[str, object]]] = None,
) -> SequentialRunResult:
    """Compute Online Accuracy, Final Avg Accuracy, and Backward Transfer (BWT)."""
    n_total = len(domain_names)
    t_targets = n_total - 1
    online_acc = float(np.mean([acc_matrix[t, t] for t in range(1, n_total)])) if t_targets > 0 else float(acc_matrix[0, 0])
    final_avg_acc = float(np.mean(acc_matrix[-1, :]))
    if t_targets > 0:
        bwt = float(np.mean([acc_matrix[-1, j] - acc_matrix[j, j] for j in range(n_total - 1)]))
    else:
        bwt = 0.0

    return SequentialRunResult(
        method=method,
        domain_names=domain_names,
        acc_matrix=acc_matrix,
        online_acc=online_acc,
        final_avg_acc=final_avg_acc,
        bwt=bwt,
        total_adapt_time_sec=float(np.sum(adapt_times)),
        mean_adapt_time_sec=float(np.mean(adapt_times)) if adapt_times else 0.0,
        selected_weights=selected_weights or [],
        pso_histories=pso_histories or [],
    )


def run_swarm_cda(
    domains: List[DomainData],
    num_classes: int,
    train_cfg: TrainConfig,
    pso_cfg: PSOConfig,
    device: torch.device,
    seed: int = 42,
    method_name: str = "SwarmCDA",
) -> SequentialRunResult:
    """Execute SwarmCDA sequentially across `[D_0, D_1, ..., D_T]`."""
    source = domains[0]
    model, src_stats = train_source_model(source, num_classes, train_cfg, device, seed=seed)

    n_total = len(domains)
    in_dim = source.train_x.shape[1]
    acc_matrix = np.zeros((n_total, n_total), dtype=np.float64)
    for j in range(n_total):
        acc_matrix[0, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    adapt_times: List[float] = []
    selected_weights: List[List[float]] = []
    pso_histories: List[Dict[str, object]] = []

    for t in range(1, n_total):
        target = domains[t]
        base_state = copy.deepcopy(model.state_dict())
        t_start = time.perf_counter()
        oracle_time = [0.0]  # diagnostic-only time, excluded from reported latency

        def fitness_fn(w: np.ndarray) -> Tuple[float, Dict[str, float]]:
            cand = adapt_single_domain(
                base_state=base_state,
                in_dim=in_dim,
                num_classes=num_classes,
                target_train_x=target.train_x,
                src_stats=src_stats,
                weights=w,
                epochs=train_cfg.short_epochs,
                cfg=train_cfg,
                device=device,
                seed=seed + t,
            )
            fit, aux = evaluate_label_free_fitness(
                cand,
                target.val_x,
                src_stats,
                device=device,
                mode=train_cfg.fitness_mode,
            )
            # oracle accuracy uses target labels; it is only logged for the RQ3 analysis
            # and is not part of the fitness, so PSO never sees it
            t_oracle = time.perf_counter()
            aux["oracle_val_acc"] = evaluate_accuracy(cand, target.val_x, target.val_y, device)
            oracle_time[0] += time.perf_counter() - t_oracle
            return fit, aux

        optimizer = ParticleSwarmOptimizer(pso_cfg, seed=seed + 100 * t)
        pso_res: PSOResult = optimizer.optimize(fitness_fn)

        # final update with the best weights found by PSO
        model = adapt_single_domain(
            base_state=base_state,
            in_dim=in_dim,
            num_classes=num_classes,
            target_train_x=target.train_x,
            src_stats=src_stats,
            weights=pso_res.best_position,
            epochs=train_cfg.final_epochs,
            cfg=train_cfg,
            device=device,
            seed=seed + t,
        )
        elapsed = time.perf_counter() - t_start - oracle_time[0]
        adapt_times.append(elapsed)
        selected_weights.append([float(x) for x in pso_res.best_position])
        pso_histories.append(
            {
                "domain": target.name,
                "best_fitness": pso_res.best_fitness,
                "history_best": pso_res.history_best_fitness,
                "history_mean": pso_res.history_mean_fitness,
                "evaluations": pso_res.evaluations,
            }
        )

        for j in range(n_total):
            acc_matrix[t, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    return compute_sequential_summary(
        method=method_name,
        domain_names=[d.name for d in domains],
        acc_matrix=acc_matrix,
        adapt_times=adapt_times,
        selected_weights=selected_weights,
        pso_histories=pso_histories,
    )
