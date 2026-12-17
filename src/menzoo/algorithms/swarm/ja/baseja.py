"""DevelopedJayaAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.ja.operators import JayaAlgorithmOperatorMixin

__all__ = ["DevelopedJayaAlgorithm"]


@cm.template
class DevelopedJayaAlgorithm(JayaAlgorithmOperatorMixin):
    """Developed Jaya (DevJA) with an elitist chaotic perturbation.

    Rao, R. V., & Saroj, A. (2017). A self-adaptive multi-population based
    Jaya algorithm for engineering optimization. *Swarm and Evolutionary
    Computation*, 37, 1-26.

    Differs from
    `JayaAlgorithm` by replacing the first row with a
    Gaussian perturbation of the best solution, which injects an elitist
    mutation around the current best.

    Attributes:
        chaotic_factor: standard deviation
            of the elitist Gaussian perturbation."""

    chaotic_factor: cm.Argument[float, (0.0, 1.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one developed-Jaya generation.

        Pipeline: draw the two weight matrices, apply
        `jaya`
          , overwrite the first row
        with a Gaussian perturbation of the best, clip and keep the
        elitist winners.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = np.asarray(x[order[0]], dtype=float)
        worst = np.asarray(x[order[-1]], dtype=float)
        low, high = self.bounds(bounds)
        new_x = self.jaya(
            x,
            best,
            worst,
            rng.random((n, bounds.ndim)),
            rng.random((n, bounds.ndim)),
        )
        new_x[0] = best + rng.standard_normal(bounds.ndim) * float(self.chaotic_factor)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
