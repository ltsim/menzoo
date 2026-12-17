"""EnhancedTugOfWarOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.two.operators import (
    TugOfWarOptimizationOperatorMixin,
)

__all__ = ["EnhancedTugOfWarOptimization"]


@cm.template
class EnhancedTugOfWarOptimization(TugOfWarOptimizationOperatorMixin):
    """Enhanced tug of war optimization (mealpy ``EnhancedTWO``).

    Kaveh, A., & Zolghadr, A. (2017). Tug of war optimization: a new
    physics-based metaheuristic. *Iran University of Science and
    Technology* (enhanced variant, as in mealpy ``EnhancedTWO``).

    Combines the tug phase with opposition jumps and $1 / sqrt(t)$
    Levy probes, each stage accepted greedily.

    Attributes:
        weight: Friction weight of each team derived from fitness."""

    weight: cm.Variable[np.ndarray]

    def initialize(self, ctx: Context) -> None:
        """Seed the teams and reset the friction weights.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
        self.weight = np.full(
            pop.size, 1.0 / pop.size + self.FRICTION_FLOOR, dtype=float
        )

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one enhanced tug of war generation.

        In order: compute the friction weights, apply the tug and accept
        it, oppose the worst half and accept it, then give a random half
        a $1 / sqrt(t)$-scaled Levy step and accept it, refreshing the
        stored weights at the end.

        Args:
            e: current epoch index (drives the pull and Levy factors).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        low, high = self.bounds(bounds)
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        order = cm.cast(pop.sort[:n])
        w = self.friction_weights(rng, self.cost(f, ctx.sense), n)
        new_x = self.tug(rng, x, w, e, low, high, x[int(order[0])])
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        half = n // 2
        opp = x.copy()
        if half > 0:
            opp[order[-half:]] = self.oppose(x[order[-half:]], low, high)
        self.greedy(ctx.buff, pop, self.clip(opp, low, high), ctx.sense)
        x = cm.cast(pop.X[:n], float)
        jump = rng.random(n) < self.JUMP_COIN
        if np.any(jump):
            step = self.levy(rng, (int(np.sum(jump)), ndim), 1.0)
            scaled = x.copy()
            scaled[jump] = x[jump] + (1.0 / np.sqrt(e + 1)) * step
            self.greedy(ctx.buff, pop, self.clip(scaled, low, high), ctx.sense)
        self.weight = self.friction_weights(
            rng, self.cost(cm.cast(pop.F[:n], float), ctx.sense), n
        )
