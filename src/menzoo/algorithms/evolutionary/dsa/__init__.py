"""Differential search algorithm (DSA) family.

The superorganism (the population) forages by migrating toward a stopover
site sampled between itself and a randomly shuffled copy of itself. Only a
random subset of organisms and dimensions takes part, gated by two uniform
probabilities, and the step length ``Scale`` is redrawn every epoch from a
gamma-distributed magnitude with a random sign. Each stopover candidate
replaces its counterpart greedily, so the superorganism never regresses.

Balance
    Exploration comes from the shuffled donor and the occasional large
``Scale`` draws (heavy-tailed migration distance); exploitation comes
    from the greedy per-row replacement, which keeps every improving
    stopover and discards the rest.

Operator inventory (all vectorized):

* `stopover`
  — stopover
  site sampling (``@cm.vectorize``).
*``clip``/``bounds``/``greedy``— inherited bound repair, bound
  expansion and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference
    Civicioglu, P. (2012). Transforming geocentric cartesian coordinates
    to geodetic coordinates by using differential search algorithm.
    *Computers & Geosciences*, 46, 229-247.

!!! note
   No mealpy source exists for this algorithm; the implementation follows
   the literature directly."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.evolutionary.dsa.operators import (
    DifferentialSearchAlgorithmOperatorMixin,
)

__all__ = [
    "DifferentialSearchAlgorithm",
    "DifferentialSearchAlgorithmOperatorMixin",
]


@cm.template
class DifferentialSearchAlgorithm(DifferentialSearchAlgorithmOperatorMixin):
    """Differential search algorithm (DSA).

        Civicioglu, P. (2012). Transforming geocentric cartesian coordinates
        to geodetic coordinates by using differential search algorithm.
        *Computers & Geosciences*, 46, 229-247.

        The reference variant. Every epoch builds a donor by shuffling the
        superorganism, draws the Brownian-like ``Scale``, opens the
    ``p1``/``p2`` gate (a quarter of the rows are always forced open),
        forms the stopover site with`stopover`, and keeps the greedy
        winners.

        Simplifications versus the paper: the scale sampler uses
    ``Gamma(2*u1) * (u2 - u3)`` clipped to $[-4, 4]$ with ``u ~ U(0,1)``
        instead of the paper's ``randg`` chain, and gating uses fixed
        probabilities rather than the paper's stochastic strategy switch.

        Attributes:
            p1: first uniform gating probability.
            p2: second uniform gating probability.
            SCALE_SHAPE_FACTOR: multiplier of the uniform draw in the
                ``Scale`` gamma shape (Civicioglu 2012).
            SCALE_CLIP: symmetric clip of the ``Scale`` magnitude
                (Civicioglu 2012).
            FORCED_DIVERSITY_DIVISOR: the ``n // FORCED_DIVERSITY_DIVISOR``
                rows always migrate (Civicioglu 2012)."""

    #: Multiplier of the uniform draw in the ``Scale`` gamma shape
    #: (Civicioglu 2012).
    SCALE_SHAPE_FACTOR: cm.Constant[float, 2.0]
    #: Symmetric clip of the drawn ``Scale`` magnitude (Civicioglu 2012).
    SCALE_CLIP: cm.Constant[float, 4.0]
    #: Divisor selecting the rows whose gate is always forced open
    #: (Civicioglu 2012).
    FORCED_DIVERSITY_DIVISOR: cm.Constant[int, 4]

    p1: cm.Argument[float, (0.0, 1.0), 0.3]
    p2: cm.Argument[float, (0.0, 1.0), 0.3]

    def initialize(self, ctx: Context) -> None:
        """Seed the superorganism uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one DSA migration: donate, gate, migrate, repair, select.

                Pipeline in order: shuffle the population into a donor; draw the
        ``Scale`` magnitude and the ``p1``/``p2`` gate (forcing a quarter
                of the rows open); build the stopover site with
                `stopover`
                  ; clip it
                into the bounds; keep the greedy winners.

                Args:
                    e: current epoch index.
                    ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)

        donor = x[rng.permutation(n)]
        u1, u2, u3 = rng.random(), rng.random(), rng.random()
        scale = float(
            np.clip(
                rng.gamma(self.SCALE_SHAPE_FACTOR * u1 + 1e-12, 1.0) * (u2 - u3),
                -self.SCALE_CLIP,
                self.SCALE_CLIP,
            )
        )
        r = rng.random()
        if r < rng.random():
            gate = np.asarray(rng.random((n, ndim)) < float(self.p1))
        else:
            gate = np.asarray(rng.random((n, ndim)) < float(self.p2))
        gate[rng.integers(0, n, max(1, n // self.FORCED_DIVERSITY_DIVISOR)), :] = True

        low, high = self.bounds(bounds)
        trial = self.clip(self.stopover(x, donor, scale, gate), low, high)
        self.greedy(ctx.buff, pop, trial, ctx.sense)
