"""ImprovedSeaLionOptimizationAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.slo.operators import (
    SeaLionOptimizationAlgorithmOperatorMixin,
)

__all__ = ["ImprovedSeaLionOptimizationAlgorithm"]


@cm.template
class ImprovedSeaLionOptimizationAlgorithm(SeaLionOptimizationAlgorithmOperatorMixin):
    """Improved sea lion optimization algorithm.

    Masadeh, R., et al. (2019). Sea Lion Optimization algorithm.
    *International Journal of Advanced Computer Science and Applications*,
    10(5).

    Differs from
    `ModifiedSeaLionOptimizationAlgorithm` by exposing
    the tracking coefficients ``c1``/``c2`` as tunable arguments while
    keeping the Levy-scaled whisker step.

    Attributes:
        c1: first tracking coefficient.
        c2: second tracking coefficient."""

    c1: cm.Argument[float, (0.0, 5.0), 1.2]
    c2: cm.Argument[float, (0.0, 5.0), 1.2]

    def initialize(self, ctx: Context) -> None:
        """Seed the pride uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one improved sea-lion generation.

        As`evolve`but with the
        tunable tracking coefficients ``c1``/``c2``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        low, high = self.bounds(bounds)
        levy = rng.standard_normal((n, ndim))
        new_x = self.whisker(
            x,
            best,
            float(self.c1),
            float(self.c2),
            rng.random((n, ndim)),
            rng.random((n, ndim)),
            levy,
            True,
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
