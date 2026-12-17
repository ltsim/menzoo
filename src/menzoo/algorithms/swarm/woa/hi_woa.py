"""HybridImprovedWhaleOptimizationAlgorithm"""

import cmenpy as cm
from cmenpy.context import Context

from menzoo.algorithms.swarm.woa.operators import (
    WhaleOptimizationOperatorMixin,
)

__all__ = ["HybridImprovedWhaleOptimizationAlgorithm"]


@cm.template
class HybridImprovedWhaleOptimizationAlgorithm(WhaleOptimizationOperatorMixin):
    """Hybrid improved whale optimization algorithm.

    Mirjalili & Lewis (2016) with opposition-based retry: the worst
    ``feedback_max`` whales are opposed when they stagnate, sharpening
    the bubble-net search.

    Attributes:
        feedback_max: number of worst whales opposed per epoch."""

    feedback_max: cm.Argument[int, (1, 50), 10]

    def initialize(self, ctx: Context) -> None:
        """Seed the pod uniformly inside the bounds.

        Args:
            ctx: Run context (bounds and RNG come from here).
        """
        pop = cm.PopulationSwarm(ctx.buff)
        self.uniform(pop, ctx)

    def evolve(self, e: int, ctx: Context) -> None:
        """Run one bubble-net generation with opposition retry on stagnating whales.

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
        nf = min(int(self.feedback_max), n)
        worst = order[-nf:]
        new_x[worst] = self.oppose(x[worst], low, high)
        self.greedy(ctx.buff, pop, self.clip(new_x, low, high), ctx.sense)
