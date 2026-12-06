"""Particle swarm optimization (PSO) used to search the four loss weights.

Plain NumPy implementation: inertia-weighted PSO with velocity clamping and
bounded positions. No external optimization library is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple
import numpy as np


@dataclass
class PSOConfig:
    """Configuration for Particle Swarm Optimization."""

    num_particles: int = 10
    num_iterations: int = 6
    bounds: Sequence[Tuple[float, float]] = (
        (0.05, 2.5),  # lambda_coral: distribution alignment weight
        (0.05, 2.0),  # lambda_ent: conditional entropy minimization weight
        (0.05, 2.0),  # lambda_div: marginal diversity maximization weight
        (0.05, 2.5),  # lambda_forget: continual forgetting regularization weight
    )
    w_start: float = 0.72
    w_end: float = 0.35
    c1: float = 1.49
    c2: float = 1.49
    v_max_ratio: float = 0.25


@dataclass
class PSOResult:
    """Output container from a PSO search run."""

    best_position: np.ndarray
    best_fitness: float
    history_best_fitness: List[float] = field(default_factory=list)
    history_mean_fitness: List[float] = field(default_factory=list)
    evaluations: List[Dict[str, object]] = field(default_factory=list)


class ParticleSwarmOptimizer:
    """Inertia-weighted PSO (maximizes the fitness)."""

    def __init__(self, config: PSOConfig, seed: int = 42) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(seed)
        self.bounds = np.asarray(config.bounds, dtype=np.float64)
        self.dim = self.bounds.shape[0]
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.span = self.upper - self.lower
        self.v_max = config.v_max_ratio * self.span

    def optimize(
        self,
        fitness_fn: Callable[[np.ndarray], Tuple[float, Dict[str, float]]],
    ) -> PSOResult:
        """Maximize `fitness_fn(w)` over the bounded hyperparameter space.

        Args:
            fitness_fn: Callable taking a 1D numpy vector `w` of shape `(dim,)` and
                returning `(fitness_score, auxiliary_metrics_dict)`.

        Returns:
            PSOResult containing the global best weights and full trace.
        """
        n_p = self.cfg.num_particles
        n_k = self.cfg.num_iterations

        positions = self.rng.uniform(self.lower, self.upper, size=(n_p, self.dim))
        # particle 0 starts from the default weights (same as the fixed-weight baseline)
        positions[0] = np.clip(
            np.array([1.0, 0.5, 0.5, 0.5][: self.dim], dtype=np.float64),
            self.lower,
            self.upper,
        )
        velocities = self.rng.uniform(-self.v_max, self.v_max, size=(n_p, self.dim))

        p_best_pos = positions.copy()
        p_best_fit = np.full(n_p, -np.inf, dtype=np.float64)

        g_best_pos = positions[0].copy()
        g_best_fit = -np.inf

        history_best: List[float] = []
        history_mean: List[float] = []
        evaluations: List[Dict[str, object]] = []

        for k in range(n_k):
            iter_fits = np.empty(n_p, dtype=np.float64)
            for i in range(n_p):
                fit, aux = fitness_fn(positions[i])
                iter_fits[i] = fit
                evaluations.append(
                    {
                        "iteration": k,
                        "particle": i,
                        "weights": positions[i].tolist(),
                        "fitness": float(fit),
                        **{m_k: float(m_v) for m_k, m_v in aux.items()},
                    }
                )
                if fit > p_best_fit[i]:
                    p_best_fit[i] = fit
                    p_best_pos[i] = positions[i].copy()
                if fit > g_best_fit:
                    g_best_fit = float(fit)
                    g_best_pos = positions[i].copy()

            history_best.append(float(g_best_fit))
            history_mean.append(float(np.mean(iter_fits)))

            if k == n_k - 1:
                break

            # Linearly decaying inertia weight
            inertia = self.cfg.w_start - (self.cfg.w_start - self.cfg.w_end) * (
                k / max(1, n_k - 1)
            )
            r1 = self.rng.random(size=(n_p, self.dim))
            r2 = self.rng.random(size=(n_p, self.dim))

            velocities = (
                inertia * velocities
                + self.cfg.c1 * r1 * (p_best_pos - positions)
                + self.cfg.c2 * r2 * (g_best_pos[None, :] - positions)
            )
            velocities = np.clip(velocities, -self.v_max, self.v_max)
            positions = positions + velocities

            # keep particles inside the bounds; a particle that hits a bound bounces back slowly
            below = positions < self.lower
            above = positions > self.upper
            positions = np.clip(positions, self.lower, self.upper)
            velocities[below | above] *= -0.25

        return PSOResult(
            best_position=g_best_pos,
            best_fitness=g_best_fit,
            history_best_fitness=history_best,
            history_mean_fitness=history_mean,
            evaluations=evaluations,
        )
