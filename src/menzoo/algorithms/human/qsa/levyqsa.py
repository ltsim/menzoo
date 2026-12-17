"""LevyFlightQueuingSearchAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.human.qsa.operators import (
    QueuingSearchAlgorithmOperatorMixin,
)

__all__ = ["LevyFlightQueuingSearchAlgorithm"]


@cm.template
class LevyFlightQueuingSearchAlgorithm(QueuingSearchAlgorithmOperatorMixin):
    """Levy-flight queuing search algorithm.

    Abderazek, H., et al. (2021). A comparative analysis of the queuing
    search algorithm, the sine-cosine algorithm, the ant lion algorithm
    to determine the optimal weight design problem of a spur gear drive
    system. *Materials Testing*, 63(5), 442-447.

    Business-2 uses Levy-flight jumps instead of exponential peer steps."""

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Levy-flight queuing-search epoch.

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
            True,
            False,
        )
