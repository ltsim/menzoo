"""Sine cosine algorithm (SCA) family.

Implements the sine cosine algorithm of Mirjalili (2016) and a
developed variant. Each candidate moves towards the best solution along
a sine or cosine wave, chosen per element, with the amplitude ``r1``
decaying from ``2`` to ``0`` over the run and random frequency ``r2``
and weight ``r3``. The reference variant re-draws out-of-bounds
components uniformly; the developed variant drops that amend and mixes
the sine/cosine candidates directly.

Operator inventory (all vectorized):

* `sca_move`
  — the sine/cosine
  step of Eqs. 3.1-3.3 (``@cm.reduce``).
*``greedy``/``clip``— inherited elitist selection and bound repair
  from [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.sca.basesca import (
    DevelopedSineCosineAlgorithm,
)
from menzoo.algorithms.mathematics.sca.operators import (
    SineCosineAlgorithmOperatorMixin,
)

__all__ = [
    "DevelopedSineCosineAlgorithm",
    "SineCosineAlgorithm",
    "SineCosineAlgorithmOperatorMixin",
]


@cm.template
class SineCosineAlgorithm(SineCosineAlgorithmOperatorMixin):
    """Sine cosine algorithm.

    Mirjalili, S. (2016). SCA: a sine cosine algorithm for solving
    optimization problems. *Knowledge-Based Systems*, 96, 120-133.

    Out-of-bounds components are re-drawn uniformly (mealpy amend)."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one sine cosine generation with uniform out-of-bounds amend.

        Args:
            e: current epoch index (drives the amplitude ``r1``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[order[0]], dtype=float)
        low, high = self.bounds(bounds)

        r1 = self.AMPLITUDE * (1.0 - e / ctx.epochs) * np.ones(n)
        r2 = 2 * np.pi * rng.random((n, ndim))
        r3 = 2 * rng.random((n, ndim))
        pick = rng.random((n, ndim))
        new_x = self.sca_move(
            x, gbest, np.broadcast_to(r1[:, None], (n, ndim)), r2, r3, pick
        )
        # amend: re-draw out-of-bounds components uniformly
        rand = rng.uniform(low, high, (n, ndim))
        new_x = np.where((new_x < low) | (new_x > high), rand, new_x)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
