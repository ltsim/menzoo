"""Continuous ant colony optimization (ACOR) family.

Models a real ant colony foraging in continuous space: every ant deposits a
Gaussian "pheromone" kernel around the solution it found, and new ants are
sampled from the rank-weighted mixture of those kernels. The metaphor is
stigmergic recruitment -- promising sites attract more samples -- while the
per-dimension kernel widths keep the search from collapsing prematurely.
The balance is explicit: rank weights ``w_l`` bias sampling toward the best
archive members (exploitation), and the isolation-aware widths ``sigma_l``
widen the mixture wherever the archive is spread out (exploration).

Operator inventory (all vectorized):

* `acor_sample`
  --
  Gaussian-kernel sampling ``means + sigmas * standard``
  (``@cm.vectorize``).
*``greedy``/``clip``/``uniform``/``bounds``-- inherited elitist
  selection, bound repair, seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Socha, K., & Dorigo, M. (2008). Ant colony optimization for
continuous domains. *European Journal of Operational Research*, 185(3),
1155-1173."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.acor.operators import (
    ContinuousAntColonyOptimizationOperatorMixin,
)

__all__ = [
    "ContinuousAntColonyOptimization",
    "ContinuousAntColonyOptimizationOperatorMixin",
]


@cm.template
class ContinuousAntColonyOptimization(ContinuousAntColonyOptimizationOperatorMixin):
    """Continuous ant colony optimization (ACOR).

    Socha, K., & Dorigo, M. (2008). Ant colony optimization for continuous
    domains. *European Journal of Operational Research*, 185(3), 1155-1173.
    The reference variant: a rank-weighted solution archive is resampled
    through Gaussian kernels whose widths shrink as the archive converges.

    Attributes:
        q: rank-weight sharpness (small ``q`` concentrates on the best).
        zeta: search-width scaling factor.
        n_new: number of fresh ants sampled each epoch."""

    q: cm.Argument[float, (1e-6, 1.0), 1e-4]
    zeta: cm.Argument[float, (0.01, 5.0), 0.85]
    n_new: cm.Argument[int, (1, 50), 5]

    def initialize(self, ctx: Context) -> None:
        """Seed the archive uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one ACOR epoch: rank, build kernels, sample, clay-select.

        Pipeline: sort the archive, compute rank weights and isolation
        widths, sample ``n_new`` ants from the Gaussian mixture, then greedily
        replace the worst archive members with the candidates.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        ranked = x[order]
        ranks = np.arange(1, n + 1, dtype=float)
        q = float(self.q)
        weights = np.exp(-((ranks - 1.0) ** 2) / (2.0 * q * q * n * n))
        weights = weights / (np.sum(weights) + 1e-12)
        sigma = np.zeros((n, ndim))
        for i in range(n):
            diff = np.abs(ranked[i] - ranked)
            sigma[i] = float(self.zeta) * np.sum(diff, axis=0) / max(n - 1, 1)
        sigma = np.maximum(sigma, 1e-12)
        m = min(int(self.n_new), n)
        picks = rng.choice(n, m, p=weights)
        standard = rng.standard_normal((m, ndim))
        cand = self.acor_sample(ranked[picks], sigma[picks], standard)
        low, high = self.bounds(bounds)
        full = np.vstack([cand, x[: max(n - m, 0)]])
        self.greedy(ctx.buff, pop, self.clip(full[:n], low, high), ctx.sense)
