"""ImprovedOppositionBasedLearningGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["ImprovedOppositionBasedLearningGreyWolfOptimizer"]


@cm.template
class ImprovedOppositionBasedLearningGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Improved opposition-based grey wolf optimizer.

    Bansal, J. C., & Singh, S. (2021). A better exploration strategy in
    Grey Wolf Optimizer. *Journal of Ambient Intelligence and Humanized
    Computing*, 12(1), 1099-1118.

    After the hunt step the worst half of the pack is opposed against
    the current population range (dynamic bounds) via ``oppose``."""

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one opposition-enhanced grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        leaders = x[order[:3]]

        a = self.CONTROL_A_START - self.CONTROL_A_START * e / ctx.epochs
        a_mat, c_mat = self.coefficients(rng, n, 3, bounds.ndim, a)

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)

        half = n // 2
        if half > 0:
            worst = order[-half:]
            dyn_low = np.min(x, axis=0)
            dyn_high = np.max(x, axis=0)
            new_x[worst] = self.oppose(x[worst], dyn_low, dyn_high)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
