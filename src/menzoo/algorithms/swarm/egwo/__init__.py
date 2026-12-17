"""Enhanced grey wolf optimizer (EGWO) family.

Implements the enhanced grey wolf optimizer of Sallam et al. (2023). EGWO
keeps the grey-wolf hunt core (three leaders steering the pack) but
combines it with a nonlinear control-parameter decay $a = 2 (1 - t^2)$
and a Cauchy mutation of the alpha wolf that widens early exploration.
Because the hunt math is exactly the grey-wolf update, this module reuses
`GreyWolfOptimizerOperatorMixin` and adds no new kernel.

Operator inventory (all inherited):

*``hunt``/``scale``/``sweep``— the grey-wolf position update and
``A``/``C`` coefficient maps from
  `GreyWolfOptimizerOperatorMixin`.
*``uniform``/``bounds``/``clip``/``greedy``— global operators from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Sallam, K. M., et al. (2023). Enhanced grey wolf optimizer."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.egwo.operators import (
    EnhancedGreyWolfOptimizerOperatorMixin,
)

__all__ = [
    "EnhancedGreyWolfOptimizer",
    "EnhancedGreyWolfOptimizerOperatorMixin",
]


@cm.template
class EnhancedGreyWolfOptimizer(EnhancedGreyWolfOptimizerOperatorMixin):
    """Enhanced grey wolf optimizer.

    Sallam, K. M., et al. (2023). Enhanced grey wolf optimizer.

    Differs from
    `GreyWolfOptimizer` by replacing the linear control decay with
    $a = 2 (1 - t^2)$ and Cauchy-mutating the alpha wolf before it leads
    the hunt (reusing`hunt`)."""

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one enhanced grey-wolf generation.

        Cauchy-mutates and clips the alpha wolf, builds the leader set,
        draws the ``A``/``C`` coefficients through ``scale``/``sweep``,
        hunts through`hunt`, then clips and selects with ``greedy``.

        Args:
            e: current epoch index (drives the nonlinear decay).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        low, high = self.bounds(bounds)
        span = high - low
        alpha = x[order[0]] + rng.standard_cauchy(ndim) * self.MUTATION_SCALE * span * (
            1.0 - t
        )
        alpha = np.clip(alpha, low, high)
        leaders = np.vstack([alpha, x[order[1:3]]])
        a = self.CONTROL_A_START * (1.0 - t * t)
        r1 = rng.random((n, 3, ndim))
        r2 = rng.random((n, 3, ndim))
        a_mat = self.scale(r1, a)
        c_mat = self.sweep(r2)
        new_x = self.hunt(x, leaders, a_mat, c_mat)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
