"""ImprovedLifeChoiceBasedOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.human.lco.operators import (
    LifeChoiceBasedOptimizationOperatorMixin,
)

__all__ = ["ImprovedLifeChoiceBasedOptimization"]


@cm.template
class ImprovedLifeChoiceBasedOptimization(LifeChoiceBasedOptimizationOperatorMixin):
    """Improved life choice-based optimization.

    Khatri, A., et al. (2020). *Soft Computing*, 24(12), 9121-9141. Keeps
    the LCO three-branch flow, drops ``r1``, then adds a Gaussian
    mutation stage on the better half and a guided search on the rest."""

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one improved life-choice generation.

        Pipeline: the shared three-branch choice, then a Gaussian
        mutation of the better half, then a guided search of the rest.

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
            x, order, rng, e, ctx.epochs, None, prob, low, high, bounds.ndim
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
        # extra stages: Gaussian mutation of better half, guided search of rest
        x2 = cm.cast(pop.X[:n], float)
        order2 = cm.cast(pop.sort[:n])
        half = max(1, n // 2)
        top = order2[:half]
        mut = x2[top] + rng.standard_normal((len(top), bounds.ndim)) * x2[top]
        mut_full = x2.copy()
        mut_full[top] = mut
        self.greedy(ctx.buff, pop, self.clip(mut_full, low, high), ctx.sense)
        x3 = cm.cast(pop.X[:n], float)
        order3 = cm.cast(pop.sort[:n])
        top3, rest3 = order3[:half], order3[half:]
        mean_top = np.mean(x3[top3], axis=0)
        # one random weight per child, so the lower half keeps its diversity
        weight = rng.uniform(0.0, 1.0, (len(rest3), 1))
        g_full = x3.copy()
        step = (e + 1) / ctx.epochs  # counted from 1, so never zero
        g_full[rest3] = x3[order3[0]] + weight * mean_top * step
        self.greedy(ctx.buff, pop, self.clip(g_full, low, high), ctx.sense)
