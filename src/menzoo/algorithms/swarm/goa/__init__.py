"""Grasshopper Optimization Algorithm (GOA) family.

Implements the grasshopper optimisation algorithm of Saremi et al. (2017).
The grasshopper metaphor: each grasshopper sums the social repulsion and
attraction forces from the whole swarm, scaled by a comfort coefficient
``c`` that decays from ``c_max`` to ``c_min`` over the run and applied
around the global best. Large ``c`` early gives wide exploration; small
``c`` late gives tight exploitation.

Operator inventory (all vectorized):

* `goa_social`
  —
  accumulation of pairwise social forces
  (``@cm.precompile``, parallel).
* `goa_sforce`
  — the
``f``-minus-exponential social-force curve (``@cm.vectorize``).
*``greedy``/``clip``/``bounds``/``uniform``— inherited elitist
  selection, bound repair, box expansion and seeding from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Saremi, S., Mirjalili, S., & Lewis, A. (2017). Grasshopper
optimisation algorithm: theory and application. *Advances in Engineering
Software*, 105, 30-47."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.goa.operators import (
    GrasshopperOptimisationAlgorithmOperatorMixin,
)

__all__ = [
    "GrasshopperOptimisationAlgorithm",
    "GrasshopperOptimisationAlgorithmOperatorMixin",
]


@cm.template
class GrasshopperOptimisationAlgorithm(GrasshopperOptimisationAlgorithmOperatorMixin):
    """Grasshopper Optimization Algorithm.

    Saremi, S., Mirjalili, S., & Lewis, A. (2017). Grasshopper optimisation
    algorithm: theory and application. *Advances in Engineering Software*,
    105, 30-47.

    The reference variant: each grasshopper sums social forces from the
    whole swarm (`goa_social`,`goa_sforce`), scaled by the
    comfort coefficient ``c`` decaying from ``c_max`` to ``c_min``, around
    the global best.

    Attributes:
        c_min: final comfort coefficient.
        c_max: initial comfort coefficient."""

    c_min: cm.Argument[float, (0.00001, 0.2), 0.00004]
    c_max: cm.Argument[float, (0.2, 5.0), 2.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the swarm uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one grasshopper generation.

        Args:
            e: current epoch index (drives the comfort coefficient).
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        f = cm.cast(pop.F[:n], float)
        gbest = x[int(cm.best_index(f, ctx.sense))]
        low, high = self.bounds(bounds)

        c = float(self.c_max) - e * (
            (float(self.c_max) - float(self.c_min)) / ctx.epochs
        )
        diff = x[:, None, :] - x[None, :, :]
        dist = np.sqrt(np.sum(diff**2, axis=2))
        unit = (diff / (dist[:, :, None] + 1e-12)).reshape(n * n, ndim)
        xj_mod = self.DISTANCE_MODULUS + np.remainder(dist, self.DISTANCE_MODULUS)
        sforce = self.goa_sforce(xj_mod)
        social = self.goa_social(np.ones((n, n)), unit, sforce)
        ran = (c / self.RANGE_DIVISOR) * (high - low)
        total = ran[None, :] * social
        new_x = c * rng.standard_normal((n, ndim)) * total + gbest[None, :]
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
