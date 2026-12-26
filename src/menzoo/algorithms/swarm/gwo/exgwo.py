"""ExpandedGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["ExpandedGreyWolfOptimizer"]


@cm.template
class ExpandedGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Expanded grey wolf optimizer.

    Seyyedabbasi, A., & Kiani, F. (2021). I-GWO and Ex-GWO: improved
    algorithms of the Grey Wolf Optimizer. *Engineering with Computers*,
    37(1), 509-532.

    A fourth guide — the pack mean — joins alpha/beta/delta in the
    position update."""

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one expanded grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        idx = order[: min(3, n)]
        if idx.size < 3:
            idx = np.resize(idx, 3)
        leaders = np.vstack([x[idx], np.mean(x, axis=0, keepdims=True)])

        a = self.CONTROL_A_START * (1.0 - e / max(ctx.epochs - 1, 1))
        a_mat, c_mat = self.coefficients(rng, n, 4, bounds.ndim, a)

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
