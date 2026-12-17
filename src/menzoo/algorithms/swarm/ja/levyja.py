"""LevyFlightJayaAlgorithm"""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.ja.operators import JayaAlgorithmOperatorMixin

__all__ = ["LevyFlightJayaAlgorithm"]


@cm.template
class LevyFlightJayaAlgorithm(JayaAlgorithmOperatorMixin):
    """Levy-flight Jaya.

    Rao, R. V. (2016), with a Mantegna Levy perturbation superposed on the
    Jaya move (see
    [`JayaAlgorithm`][menzoo.algorithms.swarm.ja.JayaAlgorithm]).

    Differs from
    [`JayaAlgorithm`][menzoo.algorithms.swarm.ja.JayaAlgorithm] by adding
    ``levy_weight``-scaled Mantegna Levy steps, giving occasional long
    jumps that strengthen exploration.

    Attributes:
        levy_beta: Mantegna Levy stability exponent.
        levy_weight: scale of the Levy perturbation."""

    levy_beta: cm.Argument[float, (0.5, 2.0), 1.5]
    levy_weight: cm.Argument[float, (0.0, 1.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Levy-flight Jaya generation.

        Pipeline: draw the two weight matrices, apply
        `jaya`
          , add the scaled Levy
        steps, clip and keep the elitist winners.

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
        new_x = new_x + self.levy(rng, (n, bounds.ndim), float(self.levy_beta)) * float(
            self.levy_weight
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
