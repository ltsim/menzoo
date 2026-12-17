"""DevelopedSineCosineAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.mathematics.sca.operators import (
    SineCosineAlgorithmOperatorMixin,
)

__all__ = ["DevelopedSineCosineAlgorithm"]


@cm.template
class DevelopedSineCosineAlgorithm(SineCosineAlgorithmOperatorMixin):
    """Developed sine cosine algorithm (mealpy ``DevSCA``).

    Vectorized variant of
    `SineCosineAlgorithm` that drops the
    per-dimension loop and mixes the sine/cosine candidates per element."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed sine cosine generation (no amend).

        Args:
            e: current epoch index (drives the amplitude ``r1``).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gbest = np.asarray(x[order[0]], dtype=float)

        r1 = self.AMPLITUDE * (1.0 - e / ctx.epochs) * np.ones(n)
        r2 = 2 * np.pi * rng.random((n, ndim))
        r3 = 2 * rng.random((n, ndim))
        pick = rng.random((n, ndim))
        new_x = self.sca_move(
            x, gbest, np.broadcast_to(r1[:, None], (n, ndim)), r2, r3, pick
        )

        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
