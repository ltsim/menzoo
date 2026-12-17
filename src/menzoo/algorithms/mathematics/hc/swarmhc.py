"""SwarmHillClimbing"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.hc.operators import (
    HillClimbingOperatorMixin,
)

__all__ = ["SwarmHillClimbing"]


@cm.template
class SwarmHillClimbing(HillClimbingOperatorMixin):
    """Swarm-based hill climbing.

    Mealpy's developed variant: every agent climbs from its own position
    with a rank-scaled Gaussian step (lower-ranked agents step further),
    keeping the best neighbour per agent.

    Attributes:
        neighbour_size: neighbours sampled per agent and epoch."""

    neighbour_size: cm.Argument[int, (2, 5000), 10]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one swarm hill-climbing generation.

        Args:
            e: current epoch index (drives the decaying step).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        low, high = self.bounds(bounds)

        ranks = np.arange(1, n + 1) / np.sum(np.arange(1, n + 1))
        step = float(np.mean(high - low) * np.exp(-self.STEP_DECAY * e / ctx.epochs))
        m = int(self.neighbour_size)
        cand = np.empty((n * m, ndim), dtype=float)
        for idx in range(n):
            centre = np.broadcast_to(x[idx], (m, ndim)).copy()
            span = rng.standard_normal((m, ndim)) * step * ranks[idx]
            cand[idx * m : (idx + 1) * m] = self.offset(centre, span)
        cand = self.clip(cand, low, high)
        fits = self.evaluate(ctx.buff, cand)

        best_x = np.empty_like(x)
        for idx in range(n):
            seg = fits[idx * m : (idx + 1) * m]
            b = int(np.argmin(seg)) if ctx.sense == "min" else int(np.argmax(seg))
            best_x[idx] = cand[idx * m + b]
        self.greedy(ctx.buff, pop, best_x, ctx.sense)
