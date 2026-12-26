"""ImprovedGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["ImprovedGreyWolfOptimizer"]


@cm.template
class ImprovedGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Improved grey wolf optimizer with a bounded control parameter.

    Kaveh, A., & Zakian, P. (2018). Improved GWO algorithm for optimal
    design of truss structures. *Engineering with Computers*, 34.

    The control parameters for the three leaders (alpha, beta, delta)
    decay exponentially from ``a_max`` toward ``a_min`` at different
    rates so alpha exploits faster while delta explores longer.

    Attributes:
        a_min: final control value.
        a_max: initial control value."""

    a_min: cm.Argument[float, (0.0, 2.0), 0.02]
    a_max: cm.Argument[float, (0.0, 3.0), 2.2]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one improved grey-wolf generation.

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
        leaders = x[idx]

        t = e / max(ctx.epochs - 1, 1)
        a_span = self.a_max - self.a_min
        a_alpha = self.a_min + a_span * np.exp(-4.0 * t)
        a_beta = self.a_min + a_span * np.exp(-3.0 * t)
        a_delta = self.a_min + a_span * np.exp(-2.0 * t)
        a_vec = np.array([a_alpha, a_beta, a_delta], dtype=float)[None, :, None]
        r1 = rng.random((n, 3, bounds.ndim))
        r2 = rng.random((n, 3, bounds.ndim))
        a_mat = self.scale(r1, a_vec)
        c_mat = self.sweep(r2)

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
