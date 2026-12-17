"""LevyFlightTugOfWarOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.physics.two.operators import (
    TugOfWarOptimizationOperatorMixin,
)

__all__ = ["LevyFlightTugOfWarOptimization"]


@cm.template
class LevyFlightTugOfWarOptimization(TugOfWarOptimizationOperatorMixin):
    """Levy-flight tug of war optimization (mealpy ``LevyTWO``).

    Kaveh, A., & Zolghadr, A. (2017). Tug of war optimization: a new
    physics-based metaheuristic. *Iran University of Science and
    Technology* (Levy variant, as in mealpy ``LevyTWO``).

    As `TugOfWarOptimization` but a random half of the teams
    additionally takes a small Levy step after the tug phase.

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
        """Run one Levy-flight tug of war generation.

        In order: compute the friction weights, apply the tug, add a
        Levy step to a random half of the teams, then clip, greedily
        select and refresh the stored weights.

        Args:
            e: current epoch index (drives the pull factor).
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
        jump = rng.random(n) < self.JUMP_COIN
        if np.any(jump):
            step = self.levy(rng, (int(np.sum(jump)), ndim), 1.0)
            new_x[jump] = new_x[jump] + 0.01 * step
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        self.weight = self.friction_weights(
            rng, self.cost(cm.cast(pop.F[:n], float), ctx.sense), n
        )
