"""ImprovedGreyWolfOptimizer"""

import cmenpy as cm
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

    The coefficient ``a`` decays from ``a_max`` to ``a_min`` over the
    run instead of the fixed ``2 → 0`` schedule.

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
        leaders = x[order[:3]]

        a = self.a_max - (self.a_max - self.a_min) * e / ctx.epochs
        a_mat, c_mat = self.coefficients(rng, n, 3, bounds.ndim, a)

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
