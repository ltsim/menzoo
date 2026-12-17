"""DevelopedAntLionOptimizer"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.alo.operators import (
    AntLionOptimizerOperatorMixin,
)

__all__ = ["DevelopedAntLionOptimizer"]


@cm.template
class DevelopedAntLionOptimizer(AntLionOptimizerOperatorMixin):
    """Elitist ant lion optimizer (developed variant).

    Mirjalili, S. (2015). The ant lion optimizer. *Advances in Engineering
    Software*, 83, 80-98. Development variant with stronger elitism: after
    the standard walk phase, every losing ant is pulled halfway toward the
    elite, with the pull decaying over the run."""

    def initialize(self, ctx: Context) -> None:
        """Seed the ants uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed ALO epoch: standard walk then elite pull.

        Pipeline: roulette-select traps and take the shrinking elite/selected
        walk exactly as
        `AntLionOptimizer`, then add a second
        candidate that pulls every ant halfway toward the elite and greedily
        keep the winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        elite = cm.cast(x[order[0]], float)
        f = cm.cast(pop.F[:n], float)
        span = float(np.max(f) - np.min(f)) + 1e-12
        if str(ctx.sense).lower().startswith("max"):
            prob = (f - np.min(f) + 1e-12) / span
        else:
            prob = (np.max(f) - f + 1e-12) / span
        prob = prob / (np.sum(prob) + 1e-12)
        guide = x[rng.choice(n, n, p=prob)]
        shrink = (1.0 - e / ctx.epochs) * np.ones(n)
        steps = np.cumsum(rng.choice([-1.0, 1.0], (n, ndim)), axis=1)
        cand = self.alo_walk(
            elite[None, :], guide, shrink[:, None], steps / max(ndim, 1)
        )
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)

        pop = cm.PopulationSwarm(ctx.buff)
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        elite = cm.cast(x[order[0]], float)
        pull = self.PULL_FRACTION * (1.0 - e / ctx.epochs) * (elite - x)
        cand = x + pull
        low, high = self.bounds(ctx.bounds)
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)
