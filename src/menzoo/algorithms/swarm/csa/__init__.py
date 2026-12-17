"""Cuckoo Search Algorithm (CSA) family.

Implements the cuckoo search of Yang & Deb (2009). The brood-parasite
metaphor: each cuckoo lays one egg in a random host nest; the best nests
carry over to the next generation, and the worst ``p_a`` fraction of hosts
abandon their nests and build new ones at fresh random positions. A cuckoo
takes a Levy-flight step biased by the best nest found so far, so the
balance swings from heavy-tailed exploration to a shrinking exploitation
scale $1 / sqrt(t + 1)$.

Operator inventory (all vectorized):

* `csa_levy`
  — the Levy-flight
  cuckoo step around the best nest (``@cm.precompile``, parallel).
*``levy``/``greedy``/``clip``/``bounds``/``uniform``— inherited
  Mantegna step sampling, elitist selection, bound repair, box expansion
  and seeding from [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Yang, X.-S., & Deb, S. (2009). Cuckoo search via Levy
flights. In *2009 World Congress on Nature & Biologically Inspired
Computing (NaBIC)*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.csa.operators import (
    CuckooSearchAlgorithmOperatorMixin,
)

__all__ = [
    "CuckooSearchAlgorithm",
    "CuckooSearchAlgorithmOperatorMixin",
]


@cm.template
class CuckooSearchAlgorithm(CuckooSearchAlgorithmOperatorMixin):
    """Cuckoo Search Algorithm.

    Yang, X.-S., & Deb, S. (2009). Cuckoo search via Levy flights. In
    *2009 World Congress on Nature & Biologically Inspired Computing
    (NaBIC)* (pp. 210-214). IEEE.

    The reference variant: each cuckoo performs a Levy flight
    (`csa_levy`) biased by the best nest, then the worst ``p_a``
    fraction of nests is abandoned and rebuilt uniformly at random.

    Attributes:
        p_a: fraction of worst nests abandoned per epoch."""

    p_a: cm.Argument[float, (0.0, 1.0), 0.3]

    def initialize(self, ctx: Context) -> None:
        """Seed the nests uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one cuckoo generation: Levy flight then nest abandonment.

        Args:
            e: current epoch index (drives the step scale).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        gbest = x[int(cm.best_index(f, ctx.sense))]

        steps = self.levy(rng, (n, ndim), beta=self.LEVY_BETA)
        sign = np.sign(rng.random(n) - 0.5)
        scale = 1.0 / np.sqrt(e + 1.0)
        low, high = self.bounds(bounds)
        new_x = self.csa_levy(x, gbest, steps, sign, float(scale))
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)

        # Abandon the worst n_cut nests and rebuild them randomly.
        n_cut = int(float(self.p_a) * n)
        if n_cut > 0:
            order = cm.cast(pop.sort[:n])
            worst = order[-n_cut:]
            fresh = rng.uniform(low, high, (n_cut, ndim))
            full = cm.cast(pop.X[:n], float).copy()
            full[worst] = fresh
            self.greedy(ctx.buff, pop, self.clip(full, low, high), ctx.sense)
