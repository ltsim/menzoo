"""OppositionBasedLearningGreyWolfOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["OppositionBasedLearningGreyWolfOptimizer"]


@cm.template
class OppositionBasedLearningGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Opposition-based grey wolf optimizer.

    Yu, X., Xu, W., & Li, C. (2021). Opposition-based learning grey wolf
    optimizer for global optimization. *Knowledge-Based Systems*, 226,
    107139.

    With probability ``jumping_rate`` the pack jumps to its opposite
    points, scaled by ``miu_factor`` around the bounds centre.

    Attributes:
        miu_factor: jump scaling around the centre.
        jumping_rate: per-epoch jump probability."""

    miu_factor: cm.Argument[float, (1.0, 3.0), 2.0]
    jumping_rate: cm.Argument[float, (0.0, 1.0), 0.05]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one opposition-jump grey-wolf generation.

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

        a = self.CONTROL_A_START * (1.0 - e / max(ctx.epochs - 1, 1))
        a_mat, c_mat = self.coefficients(rng, n, 3, bounds.ndim, a)

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        if rng.random() < self.jumping_rate:
            centre = (low + high) / 2.0
            opp_x = centre + (centre - cm.cast(pop.X[:n], float)) / self.miu_factor
            self.greedy(ctx.buff, pop, self.clip(opp_x, low, high), ctx.sense)
