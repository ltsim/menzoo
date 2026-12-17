"""DevelopedQueuingSearchAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.human.qsa.operators import (
    QueuingSearchAlgorithmOperatorMixin,
)

__all__ = ["DevelopedQueuingSearchAlgorithm"]


@cm.template
class DevelopedQueuingSearchAlgorithm(QueuingSearchAlgorithmOperatorMixin):
    """Developed queuing search algorithm.

    Zhang, J., et al. (2018). *Applied Mathematical Modelling*, 63,
    464-490 (mealpy DevQSA). Business-3 crosses over toward the global
    best instead of peers."""

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed queuing-search epoch.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        low, high = self.bounds(ctx.bounds)
        self.run_epoch(
            pop,
            ctx.rng,
            e,
            ctx.epochs,
            ctx.bounds.ndim,
            low,
            high,
            ctx.sense,
            ctx.buff,
            False,
            False,
            False,
        )
