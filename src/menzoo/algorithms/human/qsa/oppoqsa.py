"""OppositionBasedQueuingSearchAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.human.qsa.operators import (
    QueuingSearchAlgorithmOperatorMixin,
)

__all__ = ["OppositionBasedQueuingSearchAlgorithm"]


@cm.template
class OppositionBasedQueuingSearchAlgorithm(QueuingSearchAlgorithmOperatorMixin):
    """Opposition-based queuing search algorithm.

    Zheng, X., & Nguyen, H. (2022). A novel artificial intelligent model
    for predicting water treatment efficiency of various biochar systems
    based on artificial neural network and queuing search algorithm.
    *Chemosphere*, 287, 132251.

    Adds an opposition-based learning stage after the three businesses."""

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one opposition-enhanced queuing-search epoch.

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
            True,
        )
