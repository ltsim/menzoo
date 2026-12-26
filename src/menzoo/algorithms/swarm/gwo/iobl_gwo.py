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
        idx = order[: min(3, n)]
        if idx.size < 3:
            idx = np.resize(idx, 3)
        leaders = x[idx]

        a = self.CONTROL_A_START * (1.0 - e / max(ctx.epochs - 1, 1))
        a_mat, c_mat = self.coefficients(rng, n, 3, bounds.ndim, a)

        low, high = self.bounds(bounds)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

        half = n // 2
        if half > 0:
            cur_x = cm.cast(pop.X[:n], float)
            cur_f = cm.cast(pop.F[:n], float)
            cur_order = cm.cast(pop.sort[:n])
            worst = cur_order[-half:]
            dyn_low = np.min(cur_x, axis=0)
            dyn_high = np.max(cur_x, axis=0)
            opp_worst = self.clip(
                self.oppose(cur_x[worst], dyn_low, dyn_high), low, high
            )
            s_pop = cm.PopulationSwarm(ctx.buff.snapshot)
            s_pop.compute[np.arange(half)] << opp_worst
            opp_f = cm.cast(s_pop.F[:half], float)
            winners = np.array(
                [
                    self.beats(float(opp_f[i]), float(cur_f[worst[i]]), ctx.sense)
                    for i in range(half)
                ],
                dtype=bool,
            )
            if np.any(winners):
                pop.assign[worst[winners]] << s_pop.access[np.flatnonzero(winners)]  # ty: ignore[invalid-argument-type]
