"""DevelopedMothFlameOptimization"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.mfo.operators import (
    MothFlameOptimizationOperatorMixin,
)

__all__ = ["DevelopedMothFlameOptimization"]


@cm.template
class DevelopedMothFlameOptimization(MothFlameOptimizationOperatorMixin):
    """Developed moth-flame optimization with an adaptive spiral.

    Mirjalili, S. (2015), with the spiral tightness decayed linearly from
    ``b_max`` to ``b_min`` over the run (see
    `MothFlameOptimization`).

    Differs from
    `MothFlameOptimization` by the time-varying ``b``
    and the wider spiral-parameter range, which shifts the flight from
    broad exploration to tight exploitation.

    Attributes:
        b_max: initial spiral tightness.
        b_min: final spiral tightness."""

    b_max: cm.Argument[float, (0.1, 3.0), 2.0]
    b_min: cm.Argument[float, (0.1, 3.0), 0.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the moths uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed moth-flame generation.

        Pipeline: select the shrinking flame list, decay the spiral
        tightness, draw the spiral parameters, apply
        `spiral`
          , clip and keep
        the elitist winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        n_flames = int(max(1, round(n - e * (n - 1) / ctx.epochs)))
        flames = x[order[:n_flames]]
        assign = np.minimum(np.arange(n), n_flames - 1)
        b = float(self.b_max) - (float(self.b_max) - float(self.b_min)) * e / ctx.epochs
        t = rng.uniform(-2.0, 1.0, (n, bounds.ndim))
        low, high = self.bounds(bounds)
        new_x = self.spiral(x, flames[assign], b, t)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
