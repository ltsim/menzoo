"""ImprovedNakedMoleRatAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.nmra.operators import (
    NakedMoleRatAlgorithmOperatorMixin,
)

__all__ = ["ImprovedNakedMoleRatAlgorithm"]


@cm.template
class ImprovedNakedMoleRatAlgorithm(NakedMoleRatAlgorithmOperatorMixin):
    """Improved naked mole-rat algorithm.

    Salgotra, R., & Singh, U. (2019), with a linearly decayed mating range
    and opposition of the worse half of the colony (see
    `NakedMoleRatAlgorithm`).

    Differs from
    `NakedMoleRatAlgorithm` by decaying the mating
    factor from ``mating_max`` to ``mating_min`` and by replacing the
    worse half of the candidates with their opposites.

    Attributes:
        mating_max: initial mating-factor scale.
        mating_min: final mating-factor scale.
        IMPROVED_MATING_SCALE: factor multiplying the decayed mating range."""

    mating_max: cm.Argument[float, (0.0, 1.0), 0.9]
    mating_min: cm.Argument[float, (0.0, 1.0), 0.1]

    #: Factor ``2.0`` multiplying the decayed mating range (Salgotra &
    #: Singh 2019, improved mating-factor equation).
    IMPROVED_MATING_SCALE: cm.Constant[float, 2.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one improved naked mole-rat generation.

        Pipeline: decay the mating range, draw the mating factors and
        random mates, apply
        `mating`
          , oppose the
        worse half, clip and keep the elitist winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        t = e / ctx.epochs
        mf = (
            float(self.mating_max)
            - (float(self.mating_max) - float(self.mating_min)) * t
        )
        lam = np.clip(rng.random(n) * mf * self.IMPROVED_MATING_SCALE, 0.0, 1.0)
        mate = x[rng.integers(0, n, n)]
        low, high = self.bounds(bounds)
        new_x = self.mating(x, best, lam, mate)
        new_x[order[n // 2 :]] = self.oppose(x[order[n // 2 :]], low, high)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
