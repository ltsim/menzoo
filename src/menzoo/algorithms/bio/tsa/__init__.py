"""Tunicate swarm algorithm (TSA).

Implements the tunicate swarm algorithm of Kaur et al. (2020). Each
generation every tunicate performs a jet-propulsion move toward or away
from the best tunicate, with the social force ``M`` built from three
random coefficients ``c1``,``c2``,``c3``; neighbours are then averaged
pairwise. The whole population is replaced each epoch.

Model/metaphor
    Tunicates propel themselves in jets and use social interaction
    (follow the leader) with passive drift to find food.

Balance
    The random social force mixes attraction and repulsion around the
    best; the pairwise averaging smooths the swarm (exploitation).

Operator inventory (family-specific):

* `swarm`
  — jet-propulsion move
  toward/away from the best tunicate (``@cm.vectorize``).
*``clip``/``bounds``— inherited bound repair and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Kaur, S., Awasthi, L. K., Sangal, A. L., & Dhiman, G. (2020).
    Tunicate swarm algorithm. *Engineering Applications of Artificial
    Intelligence*, 90, 103541."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.bio.tsa.operators import (
    TunicateSwarmAlgorithmOperatorMixin,
)

__all__ = [
    "TunicateSwarmAlgorithm",
    "TunicateSwarmAlgorithmOperatorMixin",
]


@cm.template
class TunicateSwarmAlgorithm(TunicateSwarmAlgorithmOperatorMixin):
    """Tunicate swarm algorithm.

    Kaur, S., Awasthi, L. K., Sangal, A. L., & Dhiman, G. (2020). Tunicate
    swarm algorithm. *Engineering Applications of Artificial
    Intelligence*, 90, 103541.

    The reference variant follows the MATLAB code:``M`` is sampled from a
    uniform draw fixed with ``np.fix``, and neighbours are averaged
    pairwise after the jet propulsion."""

    def initialize(self, ctx: Context) -> None:
        """Seed the tunicates uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one tunicate generation (propel, then average neighbours).

        Pipeline: sample ``c1``/``c2``/``c3`` and the social force, propel
        toward/away from the best, average each tunicate with the previous
        one, clip and replace the population.

        Args:
            e: current epoch index (TSA is epoch-independent).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        gb = cm.cast(x[order[0]], dtype=float)

        c1 = rng.random((n, ndim))
        c2 = rng.random((n, ndim))
        c3 = rng.random((n, ndim))
        m = float(
            np.trunc(
                self.SOCIAL_FORCE_MIN
                + rng.random() * (self.SOCIAL_FORCE_MAX - self.SOCIAL_FORCE_MIN)
            )
        )
        avec = (c2 + c3 - 2.0 * c1) / m
        cand = self.swarm(gb, x, c2, avec, c3 >= self.APPROACH_THRESHOLD)
        prev = cm.cast(x, dtype=float)
        for i in range(1, n):
            cand[i] = (cand[i] + prev[i - 1]) / 2.0
        low, high = self.bounds(bounds)
        pop.compute << self.clip(cand, low, high)
