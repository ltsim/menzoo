"""Moth search algorithm (MSA) family.

Implements the moth search algorithm of Feng & An (2018). The population
splits, per moth with probability ``n_close``, into *near-best* moths that
perform Levy-flight phototaxis (long jumps toward the light source, the
best solution) and *far* moths that fly straight toward the source. The
golden-ratio factor ``golden`` scales both moves.

Model: population-based flier with the global best as light source.

Metaphor: moths are attracted to light; those close to it hover and make
small Levy excursions, those far away fly straight toward it.

Balance: the Levy phototaxis supplies heavy-tailed exploration while the
straight flight and the shrinking distance to the best exploit.

Operator inventory:

* `phototaxis`
  — Levy phototaxis
  versus straight flight (``@cm.precompile(parallel=True)``; rows are
  independent, but the per-moth mode branch rules out an elementwise
  ufunc).
*``uniform``/``clip``/``greedy``/``levy``— inherited seeding,
  bound repair, elitist selection and Mantegna Levy steps from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Feng, Q., & An, J. (2018). Moth search algorithm: a
bio-inspired metaheuristic algorithm for global optimization problems.
*Memetic Computing*, 10(2), 151-164."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.msa.operators import (
    MothSearchAlgorithmOperatorMixin,
)

__all__ = [
    "MothSearchAlgorithm",
    "MothSearchAlgorithmOperatorMixin",
]


@cm.template
class MothSearchAlgorithm(MothSearchAlgorithmOperatorMixin):
    """Moth search algorithm.

    Feng, Q., & An, J. (2018). Moth search algorithm: a bio-inspired
    metaheuristic algorithm for global optimization problems. *Memetic
    Computing*, 10(2), 151-164.

    The reference variant: the ``n_close`` probability selects Levy
    phototaxis for near-best moths, the rest fly straight, and ``golden``
    scales both moves through
    `phototaxis`
      .

    Attributes:
        golden: golden-ratio move factor.
        n_close: probability that a moth is a near-best Levy flier."""

    golden: cm.Argument[float, (0.5, 1.0), 0.618]
    n_close: cm.Argument[float, (0.0, 1.0), 0.5]

    def initialize(self, ctx: Context) -> None:
        """Seed the moths uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one moth search generation.

        Pipeline: draw the phototaxis mode and the Levy steps, apply
        `phototaxis`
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
        best = np.asarray(x[order[0]], dtype=float)
        mode = (rng.random(n) < float(self.n_close)).astype(float)
        lv = self.levy(rng, (n, bounds.ndim))
        low, high = self.bounds(bounds)
        new_x = self.phototaxis(x, best, np.asarray(lv), float(self.golden), mode)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
