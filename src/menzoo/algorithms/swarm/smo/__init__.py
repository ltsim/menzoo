"""Starling murmuration / spider monkey optimization (SMO) family.

Implements the starling murmuration optimizer of Zamani et al. (2024), the
algorithm behind this collection's spider monkey entry. A murmuration
dives toward the best bird or whirls around the flock centre: for each
coordinate a uniform draw below the perturbation rate sends the bird to
the leader, otherwise it follows the centre. The ``max_groups`` argument
partitions the flock in the original formulation. The balance is a
per-coordinate mix of leader attraction and flock cohesion.

Operator inventory:

* `murmurate`
  — dive toward
  the best or whirl around the centre (``@cm.vectorize``).
*``uniform``/``bounds``/``clip``/``greedy``— inherited seeding,
  bound expansion, bound repair and elitist selection from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Zamani, H., et al. (2024). Starling murmuration optimizer: A
novel bio-inspired algorithm for global and engineering optimization.
*Computer Methods in Applied Mechanics and Engineering*, 417, 116454."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.smo.operators import (
    SpiderMonkeyOptimizationOperatorMixin,
)

__all__ = [
    "SpiderMonkeyOptimization",
    "SpiderMonkeyOptimizationOperatorMixin",
]


@cm.template
class SpiderMonkeyOptimization(SpiderMonkeyOptimizationOperatorMixin):
    """Starling murmuration optimizer (spider monkey entry).

    Zamani, H., et al. (2024). Starling murmuration optimizer: A novel
    bio-inspired algorithm for global and engineering optimization.
    *Computer Methods in Applied Mechanics and Engineering*, 417, 116454.

    The reference variant: each coordinate dives to the best bird or
    whirls around the flock centre through`murmurate`.

    Attributes:
        max_groups: number of subgroups in the murmuration.
        perturbation_rate: dive-vs-whirl selector ``pr``."""

    max_groups: cm.Argument[int, (1, 20), 5]
    perturbation_rate: cm.Argument[float, (0.0, 1.0), 0.7]

    def initialize(self, ctx: Context) -> None:
        """Seed the flock uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one murmuration generation.

        Computes the best bird and the flock centre, samples the step and
        selector fields, then moves the flock through`murmurate`;
        candidates are clipped and selected with ``greedy``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        centre = np.mean(x, axis=0)
        low, high = self.bounds(bounds)
        new_x = self.murmurate(
            x,
            best,
            centre,
            rng.random((n, ndim)),
            float(self.perturbation_rate),
            rng.random((n, ndim)),
        )
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
