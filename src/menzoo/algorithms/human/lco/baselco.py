"""DevelopedLifeChoiceBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.lco.operators import (
    LifeChoiceBasedOptimizationOperatorMixin,
)

__all__ = ["DevelopedLifeChoiceBasedOptimization"]


@cm.template
class DevelopedLifeChoiceBasedOptimization(LifeChoiceBasedOptimizationOperatorMixin):
    """Developed life choice-based optimization.

    Khatri, A., et al. (2020). *Soft Computing*, 24(12), 9121-9141
    (mealpy DevLCO). Same three branches as
    `LifeChoiceBasedOptimization` with a rebalanced time weight
    and uniform random restarts instead of mirroring.

    Attributes:
        r1: learning coefficient."""

    r1: cm.Argument[float, (1.0, 3.0), 2.35]

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed life-choice generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        prob = rng.random(n)
        low, high = self.bounds(bounds)
        new_x = self.lco_step(
            x, order, rng, e, ctx.epochs, float(self.r1), prob, low, high, bounds.ndim
        )
        fresh = rng.uniform(low, high, (n, bounds.ndim))
        new_x = np.where(
            ((prob >= self.LEARN_THRESHOLD) & (prob <= self.ELITE_THRESHOLD))[:, None],
            fresh,
            new_x,
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
