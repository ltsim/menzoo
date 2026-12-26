"""IncrementalGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["IncrementalGreyWolfOptimizer"]


@cm.template
class IncrementalGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Incremental-model grey wolf optimizer.

    Seyyedabbasi, A., & Kiani, F. (2021). I-GWO and Ex-GWO: improved
    algorithms of the Grey Wolf Optimizer. *Engineering with Computers*,
    37(1), 509-532.

    The ``A`` coefficients are amplified by ``explore_factor`` early in
    the run to widen exploration. Note: simplified adaptive ``A``-scaling
    variant inspired by the incremental model of Seyyedabbasi & Kiani
    (2021).

    Attributes:
        explore_factor: early exploration multiplier."""

    explore_factor: cm.Argument[float, (1.0, 3.0), 1.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one incremental grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / max(ctx.epochs - 1, 1)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        idx = order[: min(3, n)]
        if idx.size < 3:
            idx = np.resize(idx, 3)
        leaders = x[idx]

        a = self.CONTROL_A_START - self.CONTROL_A_START * t
        a_mat, c_mat = self.coefficients(rng, n, 3, bounds.ndim, a)
        a_mat = a_mat * (1.0 + (self.explore_factor - 1.0) * (1.0 - t))

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
