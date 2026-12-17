"""Random search (RS) family.

The uniform random-search baseline: every epoch draws ``pop_size`` fresh
points uniformly inside the bounds and scores them. It is the reference
baseline no method should lose to.

Operator inventory (all vectorized):

*`uniform`
  — seed the population uniformly in the bounds (``@staticmethod``,
  inherited from [`OperatorMixin`][menzoo.operators.OperatorMixin]).

**Reference.** Solis, F. J., & Wets, R. J.-B. (1981). Minimization by
random search techniques. *Mathematics of Operations Research*, 6(1),
19-30."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.mathematics.rs.operators import (
    RandomSearchOperatorMixin,
)

__all__ = [
    "RandomSearch",
    "RandomSearchOperatorMixin",
]


@cm.template
class RandomSearch(RandomSearchOperatorMixin):
    """Uniform random search.

    Solis, F. J., & Wets, R. J.-B. (1981). Minimization by random search
    techniques. *Mathematics of Operations Research*, 6(1), 19-30.

    Samples the whole population uniformly over the box every epoch."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Draw a fresh uniform population for this epoch.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)
