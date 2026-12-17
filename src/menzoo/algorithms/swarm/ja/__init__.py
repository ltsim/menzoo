"""Jaya algorithm (JA) family.

Implements the parameter-less Jaya algorithm of Rao (2016) and two
augmentations. Jaya is notable for having no algorithm-specific control
parameters: every candidate moves toward the best solution and away from
the worst one, with the two random weights drawn per gene. The developed
variant adds an elitist chaotic perturbation of the best row, and the
Levy-flight variant superposes Mantegna heavy-tailed steps.

Model: population-based, memoryless apart from the current best/worst.

Metaphor: the name "Jaya" (Sanskrit for victory) stands for the strategy
of simultaneously imitating the best and avoiding the worst.

Balance: the pull toward the best is exploitation; the push away from the
worst plus the random gene weights and (in the variants) the chaotic/Levy
perturbations provide exploration.

Operator inventory:

* `jaya`
  — the toward-best/away-from-worst
  move (``@cm.vectorize``; every gene depends only on the anchors and its
  two random weights).
*``uniform``/``clip``/``greedy``/``levy``— inherited seeding,
  bound repair, elitist selection and Mantegna Levy steps from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Rao, R. V. (2016). Jaya: A simple and new optimization
algorithm for solving constrained and unconstrained optimization
problems. *International Journal of Industrial Engineering
Computations*, 7(1), 19-34."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.ja.baseja import DevelopedJayaAlgorithm
from menzoo.algorithms.swarm.ja.levyja import LevyFlightJayaAlgorithm
from menzoo.algorithms.swarm.ja.operators import JayaAlgorithmOperatorMixin

__all__ = [
    "DevelopedJayaAlgorithm",
    "JayaAlgorithm",
    "JayaAlgorithmOperatorMixin",
    "LevyFlightJayaAlgorithm",
]


@cm.template
class JayaAlgorithm(JayaAlgorithmOperatorMixin):
    """Jaya algorithm.

    Rao, R. V. (2016). Jaya: A simple and new optimization algorithm for
    solving constrained and unconstrained optimization problems.
    *International Journal of Industrial Engineering Computations*, 7(1),
    19-34.

    The reference variant: the parameter-less
    `jaya`
      move with two uniform random
    weights per gene."""

    def initialize(self, ctx: Context) -> None:
        """Seed the population uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one Jaya generation.

        Pipeline: draw the two random weight matrices, apply
        `jaya`
          , clip to the box and keep
        the elitist winners.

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
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
