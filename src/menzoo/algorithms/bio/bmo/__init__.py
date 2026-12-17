"""Barnacles mating optimizer (BMO).

Implements the barnacles mating optimizer of Sulaiman et al. (2020). Each
generation every barnacle is paired through two independent permutations;
pairs whose permutation distance is within the penis length ``pl`` mate by
a Hardy-Weinberg blend, while the rest reproduce by sperm-cast (a random
scale of one parent). The whole population is replaced each epoch.

Model/metaphor
    Sessile barnacles cannot choose a distant mate: only neighbours within
    the penis length reproduce sexually, and isolated individuals cast
    sperm into the water.

Balance
``pl`` interpolates between local blending (exploitation) and
    sperm-cast scaling (exploration); the permutation pairing keeps the
    gene mixing uniform across the colony.

Operator inventory (family-specific):

* `mate`
  — Hardy-Weinberg
  blend or sperm-cast scale (``@cm.vectorize``).
*``clip``/``bounds``— inherited bound repair and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Sulaiman, M. H., Mustaffa, Z., Saari, M. M., & Daniyal, H. (2020).
    Barnacles mating optimizer. *Engineering Applications of Artificial
    Intelligence*, 87, 103330."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.bmo.operators import (
    BarnaclesMatingOptimizerOperatorMixin,
)

__all__ = [
    "BarnaclesMatingOptimizer",
    "BarnaclesMatingOptimizerOperatorMixin",
]


@cm.template
class BarnaclesMatingOptimizer(BarnaclesMatingOptimizerOperatorMixin):
    """Barnacles mating optimizer.

        Sulaiman, M. H., Mustaffa, Z., Saari, M. M., & Daniyal, H. (2020).
        Barnacles mating optimizer. *Engineering Applications of Artificial
        Intelligence*, 87, 103330.

        The reference variant: two independent permutations pair the colony,
    ``|k1 - k2| <= pl`` selects sexual mating, and the whole population is
        replaced by the offspring.

        Attributes:
            pl: penis length (maximum mating distance in permutation rank)."""

    pl: cm.Argument[int, (1, 7), 5]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one barnacle generation: pair, mate, replace the colony.

        Args:
            e: current epoch index (BMO is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        k1 = cm.cast(rng.permutation(n))
        k2 = cm.cast(rng.permutation(n))
        mate_mask = np.abs(k1 - k2) <= int(self.pl)
        p_vec = cm.cast(rng.uniform(0.0, 1.0, n), dtype=float)
        cand = self.mate(x[k1], x[k2], p_vec[:, None], mate_mask[:, None])
        low, high = self.bounds(bounds)
        pop.compute << self.clip(cand, low, high)
