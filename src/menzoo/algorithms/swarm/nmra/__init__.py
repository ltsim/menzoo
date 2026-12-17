"""Naked mole-rat algorithm (NMRA) family.

Implements the naked mole-rat algorithm of Salgotra & Singh (2019) and an
improved variant. A colony has a single breeding rat (the best solution)
and workers. At each step a worker either mates, blending its position
with the breeder through the per-rat factor ``lambda``, adding a small
random contribution from a randomly chosen mate, or works/rests. The
improved variant decays the mating range over the run and opposes the
worse half of the colony.

Model: population-based colony with the breeding rat as shared memory.

Metaphor: naked mole-rats are eusocial; the breeding rat is the focus of
the colony and the workers either mate with it or maintain the burrow.

Balance: the random mate term and the wide ``lambda`` range explore; the
pull toward the breeder and, in the improved variant, the shrinking range
plus opposition exploit.

Operator inventory:

* `mating`
  — the mating blend
  toward the breeder plus the random-mate contribution
  (``@cm.precompile(parallel=True)``; rows are independent, but the
  per-rat ``lambda`` weight rules out an elementwise ufunc).
*``uniform``/``clip``/``greedy``/``oppose``— inherited seeding,
  bound repair, elitist selection and opposition from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Salgotra, R., & Singh, U. (2019). The naked mole-rat algorithm.
*Neural Computing and Applications*, 31(12), 8837-8857."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.nmra.improvednmra import (
    ImprovedNakedMoleRatAlgorithm,
)
from menzoo.algorithms.swarm.nmra.operators import (
    NakedMoleRatAlgorithmOperatorMixin,
)

__all__ = [
    "ImprovedNakedMoleRatAlgorithm",
    "NakedMoleRatAlgorithm",
    "NakedMoleRatAlgorithmOperatorMixin",
]


@cm.template
class NakedMoleRatAlgorithm(NakedMoleRatAlgorithmOperatorMixin):
    """Naked mole-rat algorithm.

    Salgotra, R., & Singh, U. (2019). The naked mole-rat algorithm.
    *Neural Computing and Applications*, 31(12), 8837-8857.

    The reference variant: the mating factor is
    ``min(1, 10 * mating_factor * U(0, 1))`` and each worker mates with a
    uniformly chosen mate through
    `mating`
      .

    Attributes:
        mating_factor: scale of the random mating factor."""

    mating_factor: cm.Argument[float, (0.0, 1.0), 0.1]

    def initialize(self, ctx: Context) -> None:
        """Seed the colony uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one naked mole-rat generation.

        Pipeline: draw the mating factors and random mates, apply
        `mating`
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
        best = cm.cast(x[order[0]], float)
        lam = rng.random(n) * float(self.mating_factor) * self.MATING_SCALE
        lam = np.clip(lam, 0.0, 1.0)
        mate = x[rng.integers(0, n, n)]
        low, high = self.bounds(bounds)
        new_x = self.mating(x, best, lam, mate)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
