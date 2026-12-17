"""ImprovedQueuingSearchAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.human.qsa.operators import (
    QueuingSearchAlgorithmOperatorMixin,
)

__all__ = ["ImprovedQueuingSearchAlgorithm"]


@cm.template
class ImprovedQueuingSearchAlgorithm(QueuingSearchAlgorithmOperatorMixin):
    """Novel queuing search variant (nQSV).

    Nguyen, B. M., Hoang, B., Nguyen, T., & Nguyen, G. (2021). nQSV-Net:
    a novel queuing search variant for global space search and workload
    modeling. *Journal of Ambient Intelligence and Humanized Computing*,
    12(1), 27-46.

    Combines Levy-flight business-2 with the opposition stage."""

    def initialize(self, ctx: Context) -> None:
        """Seed the agents uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one nQSV queuing-search epoch.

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
            True,
        )
