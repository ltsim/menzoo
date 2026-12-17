"""Hybrid whale-grey wolf optimization (WOG) family.

Implements the WOG hybrid of Xu et al. (2022). Each row of the population
follows either the whale bubble-net update or the grey-wolf hunt, chosen by
a per-row random draw, so the hybrid combines the WOA spiral/encircling
search with the GWO three-leader search before a common greedy
replacement. The per-row choice is the balance between the two search
metaphors.

Operator inventory (all inherited):

* `bubble_net` — whale bubble-net update.
* `hunt`
  /``scale``/``sweep``— grey-wolf
  hunt and coefficient maps.
*``uniform``/``bounds``/``clip``/``greedy``— global operators from
  [`OperatorMixin`][menzoo.operators.OperatorMixin].

Reference: Xu, Y., et al. (2022). Whale-GWO hybrid (WOG)."""

import cmenpy as cm
import numpy as np
from cmenpy.context import Context

from menzoo.algorithms.swarm.wog.operators import (
    HybridWhaleGreyWolfOptimizationOperatorMixin,
)

__all__ = [
    "HybridWhaleGreyWolfOptimization",
    "HybridWhaleGreyWolfOptimizationOperatorMixin",
]


@cm.template
class HybridWhaleGreyWolfOptimization(HybridWhaleGreyWolfOptimizationOperatorMixin):
    """Hybrid whale-grey wolf optimization (WOG).

    Xu, Y., et al. (2022). Whale-GWO hybrid (WOG).

    Each row randomly follows the whale bubble-net update
    (`bubble_net`) or the grey-wolf hunt (`hunt`); the chosen
    candidates are clipped and selected together with ``greedy``."""

    def initialize(self, ctx: Context) -> None:
        """Seed the pack uniformly inside the bounds.

        Args:
            ctx: run context (bounds and RNG come from here)."""
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one whale-grey wolf hybrid generation.

        Builds both candidate blocks — the grey-wolf hunt through ``hunt``
        with ``scale``/``sweep`` coefficients and the whale bubble-net
        through`bubble_net`— selects one per row at random, then
        clips and keeps winners with ``greedy``.

        Args:
            e: current epoch index.
            ctx: run context."""
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n, ndim = pop.size, bounds.ndim
        t = e / ctx.epochs
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        leaders = x[order[:3]]
        alpha = leaders[0]
        a = self.CONTROL_A_START - self.CONTROL_A_START * t
        r1 = rng.random((n, 3, ndim))
        r2 = rng.random((n, 3, ndim))
        a_mat = self.scale(r1, a)
        c_mat = self.sweep(r2)
        gwo_x = self.hunt(x, leaders, a_mat, c_mat)
        a_w = self.ENCIRCLE_SCALE * a * rng.random(n) - a
        c_w = self.ENCIRCLE_SCALE * rng.random(n)
        prob = rng.random(n)
        spiral = rng.uniform(-self.SPIRAL_B, self.SPIRAL_B, n)
        rand_idx = rng.integers(0, n, n)
        woa_x = self.bubble_net(x, alpha, x[rand_idx], a_w, c_w, prob, spiral)
        pick = (rng.random(n) < self.HYBRID_COIN)[:, None]
        new_x = np.where(pick, woa_x, gwo_x)
        low, high = self.bounds(bounds)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
