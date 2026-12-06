"""Baseline methods for continual domain adaptation comparison.

Includes:
1. Source-Only (lower bound)
2. Sequential DANN (Ganin et al., 2016; Domain-Adversarial Neural Network with GRL)
3. EcoTTA-style (Song et al., CVPR 2023; entropy minimization + self-distillation toward frozen source)
4. Fixed-Weight CDA (CORAL + MEDM + Forgetting Reg with fixed manual weights)
5. Random Search CDA (uniform random search under exact PSO evaluation budget)
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .fitness import evaluate_label_free_fitness
from .losses import continual_forgetting_loss, medm_losses
from .models import DomainDiscriminator, ResidualAdapterClassifier
from .pso import PSOConfig
from .swarm_cda import (
    DomainData,
    SequentialRunResult,
    TrainConfig,
    adapt_single_domain,
    compute_sequential_summary,
    evaluate_accuracy,
    set_seed,
    train_source_model,
)


def run_source_only(
    domains: List[DomainData],
    num_classes: int,
    train_cfg: TrainConfig,
    device: torch.device,
    seed: int = 42,
) -> SequentialRunResult:
    """Evaluate source-trained model sequentially with zero target adaptation."""
    model, _ = train_source_model(domains[0], num_classes, train_cfg, device, seed=seed)
    n_total = len(domains)
    acc_matrix = np.zeros((n_total, n_total), dtype=np.float64)
    row = [evaluate_accuracy(model, d.test_x, d.test_y, device) for d in domains]
    for t in range(n_total):
        acc_matrix[t, :] = row
    return compute_sequential_summary(
        method="Source-Only",
        domain_names=[d.name for d in domains],
        acc_matrix=acc_matrix,
        adapt_times=[0.0] * (n_total - 1),
    )


def run_fixed_weight_cda(
    domains: List[DomainData],
    num_classes: int,
    train_cfg: TrainConfig,
    device: torch.device,
    seed: int = 42,
    fixed_weights: Tuple[float, float, float, float] = (1.0, 0.5, 0.5, 0.5),
) -> SequentialRunResult:
    """Sequential CDA using manual fixed weights across every incoming domain."""
    model, src_stats = train_source_model(domains[0], num_classes, train_cfg, device, seed=seed)
    n_total = len(domains)
    in_dim = domains[0].train_x.shape[1]
    acc_matrix = np.zeros((n_total, n_total), dtype=np.float64)
    for j in range(n_total):
        acc_matrix[0, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    adapt_times: List[float] = []
    for t in range(1, n_total):
        t0 = time.perf_counter()
        model = adapt_single_domain(
            base_state=copy.deepcopy(model.state_dict()),
            in_dim=in_dim,
            num_classes=num_classes,
            target_train_x=domains[t].train_x,
            src_stats=src_stats,
            weights=fixed_weights,
            epochs=train_cfg.final_epochs,
            cfg=train_cfg,
            device=device,
            seed=seed + t,
        )
        adapt_times.append(time.perf_counter() - t0)
        for j in range(n_total):
            acc_matrix[t, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    return compute_sequential_summary(
        method="Fixed-Weight CDA",
        domain_names=[d.name for d in domains],
        acc_matrix=acc_matrix,
        adapt_times=adapt_times,
        selected_weights=[list(fixed_weights)] * (n_total - 1),
    )


def run_ecotta_style(
    domains: List[DomainData],
    num_classes: int,
    train_cfg: TrainConfig,
    device: torch.device,
    seed: int = 42,
    lambda_distill: float = 0.5,
) -> SequentialRunResult:
    """EcoTTA-inspired (Song et al., 2023) CTTA baseline: entropy minimization + source self-distillation."""
    model, src_stats = train_source_model(domains[0], num_classes, train_cfg, device, seed=seed)
    n_total = len(domains)
    in_dim = domains[0].train_x.shape[1]
    acc_matrix = np.zeros((n_total, n_total), dtype=np.float64)
    for j in range(n_total):
        acc_matrix[0, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    # EcoTTA freezes the source reference logits/weights
    source_anchor_state = {k: v.detach().clone().to(device) for k, v in model.state_dict().items()}
    adapt_times: List[float] = []

    for t in range(1, n_total):
        set_seed(seed + t)
        t0 = time.perf_counter()
        loader = DataLoader(
            TensorDataset(domains[t].train_x),
            batch_size=train_cfg.batch_size,
            shuffle=True,
        )
        opt = torch.optim.AdamW(
            model.parameters(), lr=train_cfg.adapt_lr, weight_decay=train_cfg.weight_decay
        )
        for _ in range(train_cfg.final_epochs):
            model.train()
            for (xb,) in loader:
                xb = xb.to(device)
                logits, _ = model(xb)
                l_ent, _ = medm_losses(logits)
                l_reg = continual_forgetting_loss(
                    model, source_anchor_state, src_stats, distill_weight=1.0
                )
                loss = l_ent + lambda_distill * l_reg
                opt.zero_grad()
                loss.backward()
                opt.step()

        adapt_times.append(time.perf_counter() - t0)
        for j in range(n_total):
            acc_matrix[t, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    return compute_sequential_summary(
        method="EcoTTA-Style",
        domain_names=[d.name for d in domains],
        acc_matrix=acc_matrix,
        adapt_times=adapt_times,
    )


def run_sequential_dann(
    domains: List[DomainData],
    num_classes: int,
    train_cfg: TrainConfig,
    device: torch.device,
    seed: int = 42,
    lambda_adv: float = 0.5,
) -> SequentialRunResult:
    """Sequential Domain-Adversarial Neural Network (DANN, Ganin et al. 2016) baseline with GRL.

    Note: unlike SwarmCDA, this baseline re-uses the labeled raw source data at every step.
    """
    source = domains[0]
    model, _ = train_source_model(source, num_classes, train_cfg, device, seed=seed)
    n_total = len(domains)
    acc_matrix = np.zeros((n_total, n_total), dtype=np.float64)
    for j in range(n_total):
        acc_matrix[0, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    adapt_times: List[float] = []
    for t in range(1, n_total):
        set_seed(seed + t)
        t0 = time.perf_counter()
        disc = DomainDiscriminator(feat_dim=train_cfg.bottleneck_dim).to(device)
        opt = torch.optim.AdamW(
            list(model.parameters()) + list(disc.parameters()),
            lr=train_cfg.adapt_lr,
            weight_decay=train_cfg.weight_decay,
        )

        src_loader = DataLoader(
            TensorDataset(source.train_x, source.train_y),
            batch_size=train_cfg.batch_size,
            shuffle=True,
        )
        tgt_loader = DataLoader(
            TensorDataset(domains[t].train_x),
            batch_size=train_cfg.batch_size,
            shuffle=True,
        )

        for epoch in range(train_cfg.final_epochs):
            model.train()
            disc.train()
            p = float(epoch) / max(1, train_cfg.final_epochs - 1)
            grl_alpha = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0

            for (sx, sy), (tx,) in zip(src_loader, tgt_loader):
                sx, sy, tx = sx.to(device), sy.to(device), tx.to(device)
                s_logits, s_feats = model(sx)
                _, t_feats = model(tx)

                cls_loss = F.cross_entropy(s_logits, sy)
                dom_feats = torch.cat([s_feats, t_feats], dim=0)
                dom_labels = torch.cat(
                    [
                        torch.zeros(s_feats.shape[0], dtype=torch.long, device=device),
                        torch.ones(t_feats.shape[0], dtype=torch.long, device=device),
                    ],
                    dim=0,
                )
                dom_logits = disc(dom_feats, alpha=grl_alpha)
                adv_loss = F.cross_entropy(dom_logits, dom_labels)

                loss = cls_loss + lambda_adv * adv_loss
                opt.zero_grad()
                loss.backward()
                opt.step()

        adapt_times.append(time.perf_counter() - t0)
        for j in range(n_total):
            acc_matrix[t, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    return compute_sequential_summary(
        method="Sequential DANN",
        domain_names=[d.name for d in domains],
        acc_matrix=acc_matrix,
        adapt_times=adapt_times,
    )


def run_random_search_cda(
    domains: List[DomainData],
    num_classes: int,
    train_cfg: TrainConfig,
    pso_cfg: PSOConfig,
    device: torch.device,
    seed: int = 42,
) -> SequentialRunResult:
    """Random Search CDA matching SwarmCDA's exact `P * K` evaluation budget."""
    source = domains[0]
    model, src_stats = train_source_model(source, num_classes, train_cfg, device, seed=seed)
    n_total = len(domains)
    in_dim = source.train_x.shape[1]
    acc_matrix = np.zeros((n_total, n_total), dtype=np.float64)
    for j in range(n_total):
        acc_matrix[0, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    bounds = np.asarray(pso_cfg.bounds, dtype=np.float64)
    budget = pso_cfg.num_particles * pso_cfg.num_iterations
    adapt_times: List[float] = []
    selected_weights: List[List[float]] = []

    for t in range(1, n_total):
        rng = np.random.default_rng(seed + 500 * t)
        base_state = copy.deepcopy(model.state_dict())
        t0 = time.perf_counter()

        best_fit = -np.inf
        best_w = bounds.mean(axis=1)

        for _ in range(budget):
            w = rng.uniform(bounds[:, 0], bounds[:, 1])
            cand = adapt_single_domain(
                base_state=base_state,
                in_dim=in_dim,
                num_classes=num_classes,
                target_train_x=domains[t].train_x,
                src_stats=src_stats,
                weights=w,
                epochs=train_cfg.short_epochs,
                cfg=train_cfg,
                device=device,
                seed=seed + t,
            )
            fit, _ = evaluate_label_free_fitness(
                cand, domains[t].val_x, src_stats, device=device, mode=train_cfg.fitness_mode
            )
            if fit > best_fit:
                best_fit = fit
                best_w = w.copy()

        model = adapt_single_domain(
            base_state=base_state,
            in_dim=in_dim,
            num_classes=num_classes,
            target_train_x=domains[t].train_x,
            src_stats=src_stats,
            weights=best_w,
            epochs=train_cfg.final_epochs,
            cfg=train_cfg,
            device=device,
            seed=seed + t,
        )
        adapt_times.append(time.perf_counter() - t0)
        selected_weights.append([float(x) for x in best_w])
        for j in range(n_total):
            acc_matrix[t, j] = evaluate_accuracy(model, domains[j].test_x, domains[j].test_y, device)

    return compute_sequential_summary(
        method="Random-Search CDA",
        domain_names=[d.name for d in domains],
        acc_matrix=acc_matrix,
        adapt_times=adapt_times,
        selected_weights=selected_weights,
    )
