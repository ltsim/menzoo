"""Sea lion optimization (SLO) family.

Implements the sea lion optimization of Masadeh et al. (2019). Sea lions
track prey with their whiskers: each sea lion is pulled toward the leading
sea lion by two tracking terms whose strengths are ``c1`` and ``c2``,
which is the balance between following the leader and exploring around it.
The mealpy enhancements add an optional Levy-scaled whisker step (the
modified variant) and expose the tracking coefficients (the improved
variant).

Operator inventory:

* `whisker`
  — whisker
  tracking step, optionally Levy-scaled (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Masadeh, R., et al. (2019). Sea Lion Optimization algorithm.
*International Journal of Advanced Computer Science and Applications*,
10(5)."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.slo.improvedslo import (
    ImprovedSeaLionOptimizationAlgorithm,
)
from menzoo.algorithms.swarm.slo.modifiedslo import (
    ModifiedSeaLionOptimizationAlgorithm,
)
from menzoo.algorithms.swarm.slo.operators import (
    SeaLionOptimizationAlgorithmOperatorMixin,
)

__all__ = [
    "ImprovedSeaLionOptimizationAlgorithm",
    "ModifiedSeaLionOptimizationAlgorithm",
    "SeaLionOptimizationAlgorithm",
    "SeaLionOptimizationAlgorithmOperatorMixin",
]


@cm.template
class SeaLionOptimizationAlgorithm(SeaLionOptimizationAlgorithmOperatorMixin):
    """Sea lion optimization algorithm.

    Masadeh, R., et al. (2019). Sea Lion Optimization algorithm.
    *International Journal of Advanced Computer Science and Applications*,
    10(5).

    The reference variant: whisker tracking of the leading sea lion with
    unit coefficients and no Levy scaling (`whisker`)."""

    def initialize(self, ctx: Context) -> None:
        """Seed the pride uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one sea-lion generation.

        Samples the whisker draws and a Levy field, then tracks the best
        through`whisker`with unit coefficients and no Levy scaling;
        candidates are clipped and selected with ``greedy``.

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
            False,
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
