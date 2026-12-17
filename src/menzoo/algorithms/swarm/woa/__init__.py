"""Whale optimization algorithm (WOA) family.

Implements the whale optimization algorithm of Mirjalili & Lewis (2016)
and its hybrid-improved variant. Each whale either encircles the best
solution found (shrinking circle, or a random companion when ``|A| >= 1``)
or attacks along a logarithmic spiral, chosen per whale with probability
``p``. The single control parameter ``a`` decays from 2 to 0, shifting the
search from exploration to exploitation.

Operator inventory (all vectorized):

* `bubble_net`
  — encircling and
  spiral attack (``@cm.precompile``).
*``greedy``/``clip``/``oppose``— inherited elitist selection,
  bound repair and opposition from
  [`OperatorMixin`][menzoo.operators.OperatorMixin]."""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.woa.hi_woa import (
    HybridImprovedWhaleOptimizationAlgorithm,
)
from menzoo.algorithms.swarm.woa.operators import (
    WhaleOptimizationOperatorMixin,
)

__all__ = [
    "HybridImprovedWhaleOptimizationAlgorithm",
    "WhaleOptimizationAlgorithm",
    "WhaleOptimizationOperatorMixin",
]


@cm.template
class WhaleOptimizationAlgorithm(WhaleOptimizationOperatorMixin):
    """Whale optimization algorithm.

    Mirjalili, S., & Lewis, A. (2016). The whale optimization algorithm.
    *Advances in Engineering Software*, 95, 51-67."""

    def initialize(self, ctx: Context) -> None:
        """Seed the pod uniformly inside the bounds.

        Args:
            ctx: Run context (bounds and RNG come from here).
        """
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one bubble-net generation: encircle or spiral, clip, elitist select.

        Args:
            e: Current epoch index.
            ctx: Run context.
        """
        pop = cm.PopulationSwarm(ctx.buff)
        rng, bounds = ctx.rng, ctx.bounds
        n = pop.size
        x = cm.cast(pop.X[:n], float)
        order = cm.cast(pop.sort[:n])
        best = x[order[0]]
        a = self.CONTROL_A_MAX - self.CONTROL_A_MAX * e / ctx.epochs
        a_w = self.ENCIRCLE_SCALE * a * rng.random(n) - a
        c_w = self.ENCIRCLE_SCALE * rng.random(n)
        prob = rng.random(n)
        spiral = rng.uniform(-self.SPIRAL_B, self.SPIRAL_B, n)
        rand_idx = rng.integers(0, n, n)
        low, high = self.bounds(bounds)
        new_x = self.bubble_net(x, best, x[rand_idx], a_w, c_w, prob, spiral)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
