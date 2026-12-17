"""Honey badger algorithm (HBA) family.

Implements the honey badger algorithm of Hashim et al. (2022). Each badger
alternates between a *digging* phase, where it sniffs out prey and digs
with a strength set by the per-agent intensity, and a *honey* phase, where
it follows the best badger found so far. The prey *smell intensity*
decreases with the squared distance to the best solution, and the density
factor $alpha = c_factor * exp(-t)$ decays over the run so the search
moves from wide dig-and-sniff exploration to close honey-guide
exploitation.

Model: population-based forager, no velocity state.

Metaphor: honey badgers dig around a discovered prey, relying on their
sense of smell (intensity) and on a guide bird that leads them to honey
(the global best).

Balance: exploration comes from the digging branch driven by the
intensity-scaled pull plus a random walk; exploitation comes from the
honey branch, which is a scaled move straight to the best. The decaying
density factor tightens both over time.

Operator inventory:

* `dig`
  — digging versus honey
  update (``@cm.precompile(parallel=True)``; each badger row is
  independent but the two phases branch per row).
*``uniform``/``clip``/``greedy``— inherited seeding, bound repair
  and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Hashim, F. A., Houssein, E. H., Hussain, K., Mabrouk, M. S., &
Al-Atabany, W. (2022). Honey Badger Algorithm: New metaheuristic
algorithm for solving optimization problems. *Mathematics*, 10(3), 308."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.hba.operators import (
    HoneyBadgerAlgorithmOperatorMixin,
)

__all__ = [
    "HoneyBadgerAlgorithm",
    "HoneyBadgerAlgorithmOperatorMixin",
]


@cm.template
class HoneyBadgerAlgorithm(HoneyBadgerAlgorithmOperatorMixin):
    """Honey badger algorithm.

    Hashim, F. A., et al. (2022). Honey Badger Algorithm: New
    metaheuristic algorithm for solving optimization problems.
    *Mathematics*, 10(3), 308.

    The reference variant: each badger digs or follows the honey guide
    through `dig`
      , guided by the
    distance-normalized intensity and the exponentially decaying density
    factor.

    Attributes:
        beta: digging-ability coefficient (digging pull strength).
        c_factor: initial density factor `alpha`
            decayed by `exp(-t)`."""

    beta: cm.Argument[float, (0.5, 10.0), 6.0]
    c_factor: cm.Argument[float, (0.5, 5.0), 2.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the badgers uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one honey badger generation.

        Pipeline: draw intensity and random matrices, evaluate the
        density factor, apply `dig`
          ,
        clip to the box and keep the elitist winners.

        Args:
            e: current epoch index (drives the density decay).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = np.asarray(x[order[0]], dtype=float)
        t = e / ctx.epochs
        alpha = float(self.c_factor) * float(np.exp(-t))
        dist = np.sqrt(np.sum((best - x) ** 2, axis=1)) + 1e-12
        intensity = (
            rng.random(n)
            * self.INTENSITY_SCALE
            * np.pi
            / (self.INTENSITY_SCALE * np.pi * dist**2 + 1e-12)
        )
        intensity = intensity / (np.max(intensity) + 1e-12)
        r1 = rng.random((n, bounds.ndim)) * 2.0 - 1.0
        r2 = rng.random((n, bounds.ndim)) * 2.0 - 1.0
        mode = rng.random(n)
        low, high = self.bounds(bounds)
        new_x = self.dig(x, best, intensity, alpha, float(self.beta), r1, r2, mode)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
