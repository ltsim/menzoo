"""Bald eagle search (BES) family.

Models the hunting dive of the bald eagle: it first selects a search space
around the best point, then spirals over the prey, then swoops down along a
curved path. The metaphor is the eagle's three-phase hunt; the balance comes
from the population mean and best solutions anchoring the spiral and swoop
radii, so the flock contracts as the run proceeds.

Operator inventory (all vectorized):

* `bes_spiral`
  -- the spiral-search phase
  around the best and mean (``@cm.vectorize``).
* `bes_swoop`
  -- the swoop phase diving
  toward the best and mean (``@cm.vectorize``).
*``greedy``/``clip``/``uniform``/``bounds``-- inherited elitist
  selection, bound repair, seeding and bound expansion from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Alsattar, H. A., et al. (2020). Bald eagle search: a new
effective metaheuristic for global optimization. *Neural Computing and
Applications*."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.bes.operators import (
    BaldEagleSearchOperatorMixin,
)

__all__ = [
    "BaldEagleSearch",
    "BaldEagleSearchOperatorMixin",
]


@cm.template
class BaldEagleSearch(BaldEagleSearchOperatorMixin):
    """Bald eagle search (BES).

    Alsattar, H. A., et al. (2020). Bald eagle search: a new effective
    metaheuristic for global optimization. *Neural Computing and
    Applications*. Select-space, spiral-search and swoop phases.

    Attributes:
        spiral_a: spiral-search angle scaling ``a``.
        r_mult: spiral-search radius scaling ``r``.
        alpha: reserved select-space coefficient (kept for the API).
        c1: swoop attraction weight toward the mean.
        c2: swoop attraction weight toward the best."""

    spiral_a: cm.Argument[float, (0.1, 20.0), 10.0]
    r_mult: cm.Argument[float, (0.1, 5.0), 1.5]
    alpha: cm.Argument[float, (0.1, 5.0), 2.0]
    c1: cm.Argument[float, (0.1, 5.0), 1.0]
    c2: cm.Argument[float, (0.1, 5.0), 2.0]

    def initialize(self, ctx: Context) -> None:
        """Seed the eagles uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one BES epoch: spiral search then swoop.

        Pipeline: perform the spiral-search move around the best and mean and
        greedily accept it, then re-read the improved best/mean and perform
        the swoop move, again greedily accepted.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        mean = np.mean(x, axis=0)
        low, high = self.bounds(bounds)

        theta = rng.uniform(0.0, 2.0 * np.pi, n)
        rad = rng.uniform(0.0, 1.0, n)
        cand = self.bes_spiral(
            x,
            best[None, :],
            mean[None, :],
            theta[:, None],
            rad[:, None],
            float(self.spiral_a),
            float(self.r_mult),
        )
        self.greedy(ctx.buff, pop, self.clip(cand, low, high), ctx.sense)
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = cm.cast(x[order[0]], float)
        mean = np.mean(x, axis=0)
        r1 = rng.uniform(0.0, 1.0, n)
        r2 = rng.uniform(0.0, 1.0, n)
        cand2 = self.bes_swoop(
            x,
            best[None, :],
            mean[None, :],
            float(self.c1),
            float(self.c2),
            r1[:, None],
            r2[:, None],
        )
        self.greedy(ctx.buff, pop, self.clip(cand2, low, high), ctx.sense)
