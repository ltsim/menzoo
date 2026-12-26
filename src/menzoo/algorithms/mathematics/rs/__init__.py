"""Random search (RS) family.

The uniform random-search baseline: every epoch draws ``pop_size`` fresh
points uniformly inside the bounds and scores them. It is the reference
baseline no method should lose to.

Operator inventory:

* `uniform`
  — seed the population uniformly in the bounds (``@staticmethod``,
  inherited from [`OperatorMixin`][menzoo.operators.OperatorMixin];
  orchestration helper, not a ``@cm.vectorize`` kernel).

**References.**
Brooks, S. H. (1958). A discussion of random methods for seeking maxima.
*Operations Research*, 6(2), 244-251.
Rastrigin, L. A. (1963). The convergence of the random search method in
the extremal control of a many parameter system. *Automation and Remote
Control*, 24, 1337-1342.
Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter
optimization. *Journal of Machine Learning Research*, 13, 281-305."""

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
    """Pure uniform random search (PRS).

    Brooks, S. H. (1958). A discussion of random methods for seeking
    maxima. *Operations Research*, 6(2), 244-251.
    Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter
    optimization. *Journal of Machine Learning Research*, 13, 281-305.

    Samples the whole population i.i.d. uniformly over the box every
    epoch. ``ctx.buff`` holds only the current epoch's batch; global
    incumbent tracking is handled by ``cmenpy``'s ``TargetFunction``.
    (Corresponds to the global-uniform special case of Solis & Wets
    1981 Conceptual Algorithm 1, not the adaptive local Solis-Wets
    search.)"""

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
