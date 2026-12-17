"""ModifiedSeaLionOptimizationAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.slo.operators import (
    SeaLionOptimizationAlgorithmOperatorMixin,
)

__all__ = ["ModifiedSeaLionOptimizationAlgorithm"]


@cm.template
class ModifiedSeaLionOptimizationAlgorithm(SeaLionOptimizationAlgorithmOperatorMixin):
    """Modified sea lion optimization algorithm.

    Masadeh, R., et al. (2019). Sea Lion Optimization algorithm.
    *International Journal of Advanced Computer Science and Applications*,
    10(5).

    Differs from
    `SeaLionOptimizationAlgorithm` by enabling the
    Levy-scaled whisker step in`whisker`(``use_levy=True``)."""

    def initialize(self, ctx: Context) -> None:
        """Seed the pride uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one modified sea-lion generation.

        As`evolve` but with the
        Levy-scaled whisker step enabled.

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
            1.0,
            1.0,
            rng.random((n, ndim)),
            rng.random((n, ndim)),
            levy,
            True,
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
