"""RandomWalkGreyWolfOptimizer"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.gwo.operators import (
    GreyWolfOptimizerOperatorMixin,
)

__all__ = ["RandomWalkGreyWolfOptimizer"]


@cm.template
class RandomWalkGreyWolfOptimizer(GreyWolfOptimizerOperatorMixin):
    """Random-walk grey wolf optimizer.

    Gupta, S., & Deep, K. (2019). A novel random walk grey wolf
    optimizer. *Swarm and Evolutionary Computation*, 44, 101-112.

    As `GreyWolfOptimizer` but the hunted candidate is perturbed
    by a Gaussian random walk whose step shrinks over the run.

    Attributes:
        WALK_SCALE: span fraction of the per-epoch Gaussian walk."""

    #: Span fraction of the shrinking Gaussian random walk
    #: (Gupta & Deep 2019, Eq. 12).
    WALK_SCALE: cm.Constant[float, 0.05]

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one random-walk grey-wolf generation.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        leaders = x[order[:3]]

        a = self.CONTROL_A_START - self.CONTROL_A_START * t
        r1 = rng.random((n, 3, bounds.ndim))
        r2 = rng.random((n, 3, bounds.ndim))
        a_mat = self.scale(r1, a)
        c_mat = self.sweep(r2)

        low, high = self.bounds(bounds)
        span = high - low
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        new_x = new_x + (
            rng.standard_normal((n, bounds.ndim)) * self.WALK_SCALE * span * (1.0 - t)
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
